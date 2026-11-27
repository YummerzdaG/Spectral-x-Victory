//! The recording chain, measured (`VICTORY_RECORD_CHAIN=1` or `calls`; diagnostics builds only; off by default).
//!
//! A frame can come no sooner than the title has recorded it, and the title records on six threads at once, so
//! what counts is not the sum of our list calls but the longest run of lists that stand end to start. Nothing said
//! which lists those are, on which threads, or where our once-a-frame passes sit among them. This says it.
//!
//! **The stamps.** The processor's tick counter is read at the end of every list call that records state, a draw
//! or a dispatch (`crate::list::with_state`), where a thread moves to another list, and around `Close`. A thread's
//! calls on one list in a row are one segment: the list, its first call's start, its last call's end, the calls,
//! the draws and dispatches, the waits inside them. Each thread writes its own ring of segments (plain stores into
//! memory only it writes); a thread of ours ("victory-chain") reads the rings. `=calls` reads the counter at each
//! call's start as well, which gives every list the time spent inside our calls. A `Reset` begins no segment, and
//! a `Close` ends one on whatever thread it comes: each list counts its closes and resets, and a thread goes on
//! with its segment only while that count stands. The entry points that record without touching draw state
//! (barriers, copies, clears, resolves, waits for memory values) carry no stamp: a list's span runs from its first
//! state, draw or dispatch call to its `Close`.
//!
//! **A frame** is what the title submitted between two of its present calls (`crate::queue`): a list's segments are
//! those of its address that ended before that submission and were given to no earlier one. The frame's start is
//! the first call of its earliest list, which may lie before the present before it. A present with fewer than
//! [`WORLD`] recorded lists is only counted.
//!
//! **The chain** ([`run_from_end`]): from the list that closes last, back to the list that closed latest among
//! those closed before it began, and so on. Its lists stand end to start; between two of them is a gap, in which
//! nothing of ours ran on that path. Beside it [`heaviest_run`] (the end-to-start run with the most time in lists)
//! and how much of the span had no list or exactly one list open ([`open_counts`]).
//!
//! **Ours on it:** the heap pass (`crate::draw::State::heap_buffers`, once a frame) is marked with its length, its
//! texture half, its thread and its list; the waits for the view heap's lock and for pipelines go to the segment
//! of the call they happened in. The view-heap pass and the settles are the submit worker's and are not here.
//!
//! **After the recording**, so that one run says whether the recording, our submitting thread or the card sets the
//! frame: when the title called present; when the thread that shows frames reached that present in its queue's
//! line, which is when every list the title submitted for the frame had been prepared and handed to the card
//! (`crate::queue`); when the frame was shown; when the last fence the title signalled for the frame was set, which
//! is when the card had run it and its results had landed (`crate::fence::pace`). A frame's numbers go to the
//! lines once four later frames have been presented.
//!
//! **The lines**, a mean per world frame every five seconds, all beginning "recording chain": the frame; the
//! threads; the run that ends the recording and the lists on it; ours; the longest lists; after the recording. Every
//! `VICTORY_RECORD_CHAIN_FRAME` seconds (60; 0: never) one frame whole, a row a list. Lists are named by queue kind
//! and first pipeline (the title sets no marks on its lists), `#2` and on where several share them in a frame.
//!
//! **Cost when on:** the stamps (a test here prints them: about 10 ns a call, 20 with `=calls`; some 41,000 calls a
//! frame over the six recording threads in play), and each submitted list's first pipeline name read on the
//! thread that submits. The frames are put together and the lines written on the thread of ours.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use crate::object::This;

const OFF: u8 = 1;
const SPANS: u8 = 2;
const CALLS: u8 = 3;

/// 0: not read yet; then [`OFF`], [`SPANS`] or [`CALLS`].
static MODE: AtomicU8 = AtomicU8::new(0);

#[inline]
fn mode() -> u8 {
    match MODE.load(Relaxed) {
        0 => read_mode(),
        mode => mode,
    }
}

#[cold]
fn read_mode() -> u8 {
    let mode = match std::env::var("VICTORY_RECORD_CHAIN").as_deref() {
        Ok("1") => SPANS,
        Ok("calls") => CALLS,
        _ => OFF,
    };
    MODE.store(mode, Relaxed);
    if mode != OFF {
        tracing::info!(
            "the recording chain is measured (VICTORY_RECORD_CHAIN=1; =calls: the time inside our list calls too): a stamp \
             at the end of every list call{}; its lines begin \"recording chain\"",
            if mode == CALLS { " and one at its start" } else { "" }
        );
    }
    mode
}

/// The processor's tick counter (elsewhere: nanoseconds of the usual clock).
#[inline]
fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    #[allow(unused_unsafe)]
    // SAFETY: reads a counter; every x86-64 processor has the instruction.
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        static BASE: OnceLock<Instant> = OnceLock::new();
        BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }
}

fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// Segments a thread's ring holds: far more than the reader leaves unread between two presents.
const RING: usize = 1 << 14;

/// A thread's calls on one list in a row, as that thread writes them.
#[derive(Default)]
struct Segment {
    /// The title list (0: none; a segment a reset began is zeroed so).
    list: AtomicUsize,
    first: AtomicU64,
    last: AtomicU64,
    /// Ticks inside our calls (`=calls`).
    inside: AtomicU64,
    calls: AtomicU32,
    /// Draws and dispatches.
    work: AtomicU32,
    /// Nanoseconds waited inside the calls: for the view heap's lock, for pipelines.
    waited: [AtomicU64; 2],
}

/// One thread's ring. `head` counts the segments begun: the open one is `segments[head % RING]`, written only by
/// its thread; those before it no longer change.
struct Log {
    thread: u32,
    head: AtomicU32,
    segments: Box<[Segment]>,
}

/// Every thread that made a stamped call, for the reader.
static LOGS: Mutex<Vec<&'static Log>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Cell<Option<&'static Log>> = const { Cell::new(None) };
    /// The list of this thread's open segment (0: none), and that list's count of closes and resets when the
    /// segment began. A thread goes on with its open segment only while the count stands: a list may be recorded
    /// on one thread, closed and reset on another and recorded on the first again, which must not take its old
    /// segment up.
    static OPEN: Cell<usize> = const { Cell::new(0) };
    static SEEN: Cell<u32> = const { Cell::new(0) };
    /// Draws and dispatches counted, and nanoseconds waited, since the last stamped call's end.
    static WORK: Cell<u32> = const { Cell::new(0) };
    static WAITED: Cell<[u64; 2]> = const { Cell::new([0; 2]) };
}

fn mine() -> &'static Log {
    MINE.with(|mine| match mine.get() {
        Some(log) => log,
        None => {
            // A thread's ring lives as long as the process (the reader holds it).
            let log: &'static Log = Box::leak(Box::new(Log {
                thread: thread_id(),
                head: AtomicU32::new(0),
                segments: (0..RING).map(|_| Segment::default()).collect(),
            }));
            LOGS.lock().unwrap_or_else(|e| e.into_inner()).push(log);
            mine.set(Some(log));
            log
        }
    })
}

/// A call on `list` begins on this thread (`closes`: the list's closes and resets so far): what [`leave`] is
/// given.
#[inline]
pub(crate) fn enter(list: usize, closes: u32) -> u64 {
    match mode() {
        OFF => 0,
        mode => enter_as(mode, list, closes),
    }
}

#[inline]
fn enter_as(mode: u8, list: usize, closes: u32) -> u64 {
    if OPEN.with(Cell::get) != list || SEEN.with(Cell::get) != closes {
        begin(list, closes);
    }
    if mode == CALLS { ticks() } else { 0 }
}

/// This thread moves to `list`, or to a new recording of it: a new segment, open from now.
fn begin(list: usize, closes: u32) {
    let log = mine();
    let head = log.head.load(Relaxed).wrapping_add(1);
    let segment = &log.segments[head as usize % RING];
    let now = ticks();
    segment.list.store(list, Relaxed);
    segment.first.store(now, Relaxed);
    segment.last.store(now, Relaxed);
    segment.inside.store(0, Relaxed);
    segment.calls.store(0, Relaxed);
    segment.work.store(0, Relaxed);
    segment.waited[0].store(0, Relaxed);
    segment.waited[1].store(0, Relaxed);
    // The reader takes a segment as begun only from here.
    log.head.store(head, Release);
    OPEN.with(|open| open.set(list));
    SEEN.with(|seen| seen.set(closes));
}

/// The list call [`enter`] began has returned.
#[inline]
pub(crate) fn leave(list: usize, entered: u64) {
    if mode() != OFF {
        leave_as(list, entered);
    }
}

#[inline]
fn leave_as(list: usize, entered: u64) {
    // (A call that ended its own segment, a reset, leaves nothing.)
    if OPEN.with(Cell::get) != list {
        return;
    }
    let log = mine();
    let segment = &log.segments[log.head.load(Relaxed) as usize % RING];
    let now = ticks();
    segment.last.store(now, Relaxed);
    segment.calls.store(segment.calls.load(Relaxed) + 1, Relaxed);
    if entered != 0 {
        segment.inside.store(segment.inside.load(Relaxed) + now.wrapping_sub(entered), Relaxed);
    }
    let work = WORK.with(|w| w.replace(0));
    if work != 0 {
        segment.work.store(segment.work.load(Relaxed) + work, Relaxed);
    }
    let waited = WAITED.with(|w| w.replace([0; 2]));
    if waited != [0; 2] {
        for (kept, more) in segment.waited.iter().zip(waited) {
            kept.store(kept.load(Relaxed) + more, Relaxed);
        }
    }
}

/// `list` was reset on this thread. A reset is no part of a recording: the segment it began is dropped.
#[inline]
pub(crate) fn reset_called(list: usize) {
    if mode() != OFF {
        forget_reset(list);
    }
}

fn forget_reset(list: usize) {
    if OPEN.with(Cell::get) != list {
        return;
    }
    let log = mine();
    let segment = &log.segments[log.head.load(Relaxed) as usize % RING];
    if segment.calls.load(Relaxed) <= 1 {
        segment.list.store(0, Relaxed);
    }
    OPEN.with(|open| open.set(0));
}

/// A draw or a dispatch was recorded on this thread (counted into the call's segment when the call returns).
#[inline]
pub(crate) fn work() {
    if mode() != OFF {
        WORK.with(|w| w.set(w.get() + 1));
    }
}

/// The view heap's lock ([`waited`]'s kinds).
pub(crate) const HEAP_LOCK: usize = 0;
/// Pipelines being made.
pub(crate) const PIPELINES: usize = 1;

/// This thread stood waiting inside a list call.
#[inline]
pub(crate) fn waited(kind: usize, nanoseconds: u64) {
    if mode() != OFF {
        WAITED.with(|w| {
            let mut all = w.get();
            all[kind] += nanoseconds;
            w.set(all);
        });
    }
}

/// What the hooks hand the reader's thread.
enum Event {
    /// The title submitted lists to a queue of `kind`: each list, its first pipeline's name, its parts.
    Submitted { at: u64, kind: u32, lists: Vec<(usize, Option<String>, u32)> },
    /// The title called present for frame `frame` (the queue's count of presents).
    Presented { at: u64, frame: u64 },
    /// The thread that shows frames reached `frame`'s present in its queue's line (all the frame's lists have been
    /// handed to the card by then), and then has shown it.
    Shows { at: u64, frame: u64 },
    Shown { at: u64, frame: u64 },
    /// A fence the title signalled while it submitted `frame` was set, `after_ns` after that call.
    FenceSet { at: u64, frame: u64, after_ns: u64 },
    /// The heap pass ran inside a call on `list`.
    HeapPass(Pass),
}

/// One run of the heap pass (`crate::draw::State::heap_buffers`).
#[derive(Clone, Copy)]
struct Pass {
    thread: u32,
    list: usize,
    end: u64,
    whole_ns: u64,
    textures_ns: u64,
}

static EVENTS: OnceLock<mpsc::Sender<Event>> = OnceLock::new();

fn send(event: Event) {
    let events = EVENTS.get_or_init(|| {
        let (to, from) = mpsc::channel();
        let _ = std::thread::Builder::new().name("victory-chain".into()).spawn(move || {
            let mut reader = Reader::new();
            for event in from {
                reader.take(event);
            }
        });
        to
    });
    let _ = events.send(event);
}

/// The title submits `lists` to a queue of `kind` (called before their host sides are taken).
pub(crate) fn submitted(kind: u32, lists: &[This]) {
    if mode() == OFF {
        return;
    }
    let at = ticks();
    let lists = lists
        .iter()
        .filter(|list| !list.is_null())
        .map(|&list| {
            let (name, parts) = crate::list::chain_name(list);
            (list as usize, name, parts)
        })
        .collect();
    send(Event::Submitted { at, kind, lists });
}

/// The title calls present for frame `frame`.
pub(crate) fn presented(frame: u64) {
    if mode() != OFF {
        send(Event::Presented { at: ticks(), frame });
    }
}

/// The thread that shows frames is at `frame`'s present, in its queue's line: every list the title submitted for
/// the frame has been prepared and handed to the card.
pub(crate) fn shows(frame: u64) {
    if mode() != OFF {
        send(Event::Shows { at: ticks(), frame });
    }
}

/// `frame` has been shown.
pub(crate) fn shown(frame: u64) {
    if mode() != OFF {
        send(Event::Shown { at: ticks(), frame });
    }
}

/// A fence the title signalled while it submitted `frame` has just been set, `after` its Signal call: the card
/// has run what stood before that signal, and its results have landed.
pub(crate) fn fence_set(frame: u64, after: Duration) {
    if mode() != OFF {
        send(Event::FenceSet { at: ticks(), frame, after_ns: after.as_nanos() as u64 });
    }
}

/// The heap pass has just run on this thread: its whole length and that of its texture half.
pub(crate) fn heap_pass(whole: Duration, textures: Duration) {
    if mode() != OFF {
        send(Event::HeapPass(Pass {
            thread: thread_id(),
            list: OPEN.with(Cell::get),
            end: ticks(),
            whole_ns: whole.as_nanos() as u64,
            textures_ns: textures.as_nanos() as u64,
        }));
    }
}

/// A segment as the reader holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Seg {
    thread: u32,
    list: usize,
    first: u64,
    last: u64,
    inside: u64,
    calls: u32,
    work: u32,
    waited: [u64; 2],
    /// The ring it was read from while it was still that thread's open segment ([`CLOSED`] otherwise): such a
    /// one is read again next time unless a frame took it.
    from: u32,
}

const CLOSED: u32 = u32::MAX;

/// One submission of the title's: when, the queue's kind, and each list with its name and parts.
struct Submission {
    at: u64,
    kind: u32,
    lists: Vec<(usize, u32, u32)>,
}

/// A submitted list as its frame sees it: its segments together.
#[derive(Clone, Debug, PartialEq)]
struct Listed {
    list: usize,
    kind: u32,
    name: u32,
    parts: u32,
    first: u64,
    last: u64,
    /// The thread of its first call.
    thread: u32,
    segments: u32,
    calls: u64,
    work: u64,
    inside: u64,
    waited: [u64; 2],
}

/// The lists of a frame: each submitted list with the segments of its address that ended before its submission
/// (taken out of `open`). Also the segments taken, and how many submitted lists had none.
fn lists_of(open: &mut Vec<Seg>, submissions: &[Submission]) -> (Vec<Listed>, Vec<Seg>, u32) {
    let mut by_list: HashMap<usize, Vec<usize>> = HashMap::new();
    for (at, segment) in open.iter().enumerate() {
        by_list.entry(segment.list).or_default().push(at);
    }
    let mut taken = vec![false; open.len()];
    let (mut lists, mut used, mut unseen) = (Vec::new(), Vec::new(), 0);
    for submission in submissions {
        for &(list, name, parts) in &submission.lists {
            let mut found: Option<Listed> = None;
            for &at in by_list.get(&list).map_or(&[][..], Vec::as_slice) {
                let segment = open[at];
                if taken[at] || segment.last > submission.at {
                    continue;
                }
                taken[at] = true;
                used.push(segment);
                let listed = found.get_or_insert(Listed {
                    list,
                    kind: submission.kind,
                    name,
                    parts,
                    first: segment.first,
                    last: segment.last,
                    thread: segment.thread,
                    segments: 0,
                    calls: 0,
                    work: 0,
                    inside: 0,
                    waited: [0; 2],
                });
                if segment.first < listed.first {
                    (listed.first, listed.thread) = (segment.first, segment.thread);
                }
                listed.last = listed.last.max(segment.last);
                listed.segments += 1;
                listed.calls += u64::from(segment.calls);
                listed.work += u64::from(segment.work);
                listed.inside += segment.inside;
                listed.waited[0] += segment.waited[0];
                listed.waited[1] += segment.waited[1];
            }
            match found {
                Some(listed) => lists.push(listed),
                None => unseen += 1,
            }
        }
    }
    let mut at = 0;
    open.retain(|_| {
        at += 1;
        !taken[at - 1]
    });
    (lists, used, unseen)
}

/// The run of lists that ends the recording, the last list first: from the list that closes last, back to the
/// list that closed latest among those closed before it began, until none closed before it began. `spans` are
/// the lists' first call and close.
fn run_from_end(spans: &[(u64, u64)]) -> Vec<usize> {
    // (Of lists closing together, the one that began first.)
    let Some(mut at) = (0..spans.len()).max_by_key(|&i| (spans[i].1, std::cmp::Reverse(spans[i].0))) else {
        return Vec::new();
    };
    let mut run = vec![at];
    loop {
        let began = spans[at].0;
        let before = (0..spans.len())
            .filter(|&i| spans[i].1 <= began && !run.contains(&i))
            .max_by_key(|&i| (spans[i].1, std::cmp::Reverse(spans[i].0)));
        match before {
            Some(i) => {
                run.push(i);
                at = i;
            }
            None => return run,
        }
    }
}

/// The end-to-start run of lists with the most time in lists: that time and the run, the last list first.
fn heaviest_run(spans: &[(u64, u64)]) -> (u64, Vec<usize>) {
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by_key(|&i| spans[i].1);
    // By place in the order: the most time of a run ending with that list and the place before it on that run;
    // and the best of those up to that place, with where it is.
    let mut best: Vec<(u64, Option<usize>)> = Vec::with_capacity(order.len());
    let mut lead: Vec<(u64, usize)> = Vec::with_capacity(order.len());
    for (place, &i) in order.iter().enumerate() {
        let (first, last) = spans[i];
        // The lists closed before this one began are the order's start.
        let closed = order[..place].partition_point(|&j| spans[j].1 <= first);
        let (before, from) = match closed {
            0 => (0, None),
            n => (lead[n - 1].0, Some(lead[n - 1].1)),
        };
        best.push((before + (last - first), from));
        let here = (best[place].0, place);
        lead.push(match lead.last() {
            Some(&led) if led.0 >= here.0 => led,
            _ => here,
        });
    }
    let Some(&(most, mut place)) = lead.last() else {
        return (0, Vec::new());
    };
    let mut run = vec![order[place]];
    while let Some(before) = best[place].1 {
        run.push(order[before]);
        place = before;
    }
    (most, run)
}

/// Of the span from `start` to `end`: the ticks with no list open, and with exactly one.
fn open_counts(spans: &[(u64, u64)], start: u64, end: u64) -> (u64, u64) {
    // (At one tick a close sorts before an open.)
    let mut edges: Vec<(u64, i32)> = spans.iter().flat_map(|&(first, last)| [(first, 1), (last, -1)]).collect();
    edges.sort_unstable();
    let (mut none, mut one, mut open, mut at) = (0, 0, 0, start);
    for (tick, change) in edges {
        let tick = tick.clamp(start, end);
        match open {
            0 => none += tick - at,
            1 => one += tick - at,
            _ => {}
        }
        at = tick;
        open += change;
    }
    (none + (end - at), one)
}

/// The fewest recorded lists of a world frame (menus, loading screens and presents with nothing new have fewer).
const WORLD: usize = 16;

/// By thread, of one frame: its lists, the ticks in them and inside our calls, its calls.
fn by_thread(used: &[Seg]) -> Vec<(u32, u64, u64, u64, u64)> {
    let mut threads: Vec<(u32, Vec<usize>, u64, u64, u64)> = Vec::new();
    for segment in used {
        let at = match threads.iter().position(|t| t.0 == segment.thread) {
            Some(at) => at,
            None => {
                threads.push((segment.thread, Vec::new(), 0, 0, 0));
                threads.len() - 1
            }
        };
        let thread = &mut threads[at];
        if !thread.1.contains(&segment.list) {
            thread.1.push(segment.list);
        }
        thread.2 += segment.last - segment.first;
        thread.3 += segment.inside;
        thread.4 += u64::from(segment.calls);
    }
    threads.into_iter().map(|t| (t.0, t.1.len() as u64, t.2, t.3, t.4)).collect()
}

/// A list's sums over a window's frames, by name: frames it was in, ticks from first call to close, ticks from
/// the frame's start to its first call, calls, draws and dispatches, ticks inside our calls; frames it was on
/// the run that ends the recording and its ticks there.
#[derive(Default, Clone, Copy)]
struct Named {
    frames: u64,
    span: u64,
    first: u64,
    calls: u64,
    work: u64,
    inside: u64,
    run_frames: u64,
    run_span: u64,
}

/// What the lines print, summed over the world frames since the last ones.
#[derive(Default)]
struct Window {
    frames: u64,
    others: u64,
    lists: u64,
    threads: u64,
    calls: u64,
    work: u64,
    span: u64,
    none: u64,
    one: u64,
    first_submission: i64,
    last_submission: i64,
    present: i64,
    /// From the present before to the frame's first call (negative: the first call came before it).
    after_present: i64,
    after_present_frames: u64,
    unseen: u64,
    run_lists: u64,
    run_in_lists: u64,
    run_gaps: u64,
    run_largest_gap: u64,
    heaviest: u64,
    heaviest_lists: u64,
    /// Thread: frames, lists, ticks in lists, ticks inside calls, calls.
    by_thread: HashMap<u32, [u64; 5]>,
    /// (Name, its number among the frame's lists of that name).
    by_name: HashMap<(u32, u32), Named>,
    pass_frames: u64,
    pass_whole_ns: u64,
    pass_textures_ns: u64,
    pass_began: i64,
    pass_on_run: u64,
    pass_lists: HashMap<(u32, u32), u64>,
    pass_threads: HashMap<u32, u64>,
    waited: [u64; 2],
    waited_on_run: [u64; 2],
    /// What came after the recording, of the frames whose shows are in ([`After`]): the frames; ticks from the
    /// first call to the title's present call, from that call to the hand-over, from the hand-over to shown.
    after_frames: u64,
    call: i64,
    to_card: i64,
    showing: i64,
    /// Of those with a fence: the frames, ticks from the hand-over and from the title's call to the last fence
    /// set, the fences, and the nanoseconds from each fence's Signal to its being set.
    fence_frames: u64,
    card: i64,
    after_call: i64,
    fences: u64,
    lat_ns: u64,
    /// Ticks from a world frame's first call to the next one's.
    period: u64,
    periods: u64,
}

/// What came after one frame's recording, kept until the frames after it have had time to be shown and their
/// fences set.
#[derive(Default, Clone, Copy)]
struct After {
    frame: u64,
    world: bool,
    /// The frame's first call, and how long after the world frame before it that was (0: none before).
    start: u64,
    period: u64,
    /// The title's present call; the thread that shows at that present in its line; shown.
    call: u64,
    shows: u64,
    shown: u64,
    /// The last of its fences to be set, how many were, and their nanoseconds from Signal to set.
    fence: u64,
    fences: u64,
    lat_ns: u64,
}

/// Frames kept back ([`After`]) before their numbers go to the window.
const KEPT: usize = 4;

/// The thread of ours that puts frames together and writes the lines.
struct Reader {
    /// A reading of the tick counter and the clock's moment then: the counter's rate is taken over the time since.
    base: (u64, Instant),
    /// By ring ([`LOGS`]' order): the segments read so far, and the head last seen.
    taken: Vec<u32>,
    heads: Vec<u32>,
    /// Segments read and given to no frame yet.
    open: Vec<Seg>,
    submissions: Vec<Submission>,
    passes: Vec<Pass>,
    names: Vec<String>,
    ids: HashMap<String, u32>,
    previous_present: Option<u64>,
    /// The last frames, oldest first, and the first call of the last world frame.
    after: std::collections::VecDeque<After>,
    previous_start: Option<u64>,
    window: Window,
    window_began: Instant,
    /// When one frame is next written whole (never, with `VICTORY_RECORD_CHAIN_FRAME=0`).
    whole_frame: Option<(Instant, Duration)>,
    lost: u64,
    never_submitted: u64,
}

impl Reader {
    fn new() -> Self {
        let every = std::env::var("VICTORY_RECORD_CHAIN_FRAME").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(60);
        let now = Instant::now();
        Reader {
            base: (ticks(), now),
            taken: Vec::new(),
            heads: Vec::new(),
            open: Vec::new(),
            submissions: Vec::new(),
            passes: Vec::new(),
            names: Vec::new(),
            ids: HashMap::new(),
            previous_present: None,
            after: std::collections::VecDeque::new(),
            previous_start: None,
            window: Window::default(),
            window_began: now,
            whole_frame: (every > 0).then(|| (now + Duration::from_secs(every), Duration::from_secs(every))),
            lost: 0,
            never_submitted: 0,
        }
    }

    fn name(&mut self, kind: u32, pipeline: Option<String>) -> u32 {
        let name = format!("k{kind} {}", pipeline.as_deref().unwrap_or("no pipeline"));
        if let Some(&id) = self.ids.get(&name) {
            return id;
        }
        let id = self.names.len() as u32;
        self.names.push(name.clone());
        self.ids.insert(name, id);
        id
    }

    fn take(&mut self, event: Event) {
        match event {
            Event::Submitted { at, kind, lists } => {
                let lists = lists.into_iter().map(|(list, name, parts)| (list, self.name(kind, name), parts)).collect();
                self.submissions.push(Submission { at, kind, lists });
            }
            Event::HeapPass(pass) => self.passes.push(pass),
            Event::Presented { at, frame } => {
                self.frame(at, frame);
                if self.window_began.elapsed() >= Duration::from_secs(5) {
                    self.lines();
                }
            }
            Event::Shows { at, frame } => self.after_of(frame, |after| after.shows = at),
            Event::Shown { at, frame } => self.after_of(frame, |after| after.shown = at),
            Event::FenceSet { at, frame, after_ns } => self.after_of(frame, |after| {
                after.fence = after.fence.max(at);
                after.fences += 1;
                after.lat_ns += after_ns;
            }),
        }
    }

    /// Something that came after `frame`'s recording is noted, if the frame is still kept.
    fn after_of(&mut self, frame: u64, note: impl FnOnce(&mut After)) {
        if let Some(after) = self.after.iter_mut().find(|after| after.frame == frame) {
            note(after);
        }
    }

    /// A frame the title has just presented joins those kept; the oldest beyond [`KEPT`] goes to the window.
    fn keep(&mut self, after: After) {
        self.after.push_back(after);
        while self.after.len() > KEPT {
            let Some(old) = self.after.pop_front() else { break };
            // (A frame that was never shown, or no world frame, is not counted.)
            if !old.world || old.shows == 0 {
                continue;
            }
            let w = &mut self.window;
            w.after_frames += 1;
            w.call += old.call as i64 - old.start as i64;
            w.to_card += old.shows as i64 - old.call as i64;
            if old.shown != 0 {
                w.showing += old.shown as i64 - old.shows as i64;
            }
            if old.fences > 0 {
                w.fence_frames += 1;
                w.card += old.fence as i64 - old.shows as i64;
                w.after_call += old.fence as i64 - old.call as i64;
                w.fences += old.fences;
                w.lat_ns += old.lat_ns;
            }
            if old.period != 0 {
                w.period += old.period;
                w.periods += 1;
            }
        }
    }

    /// Ticks of a millisecond, over the time since [`Reader::base`].
    fn rate(&self) -> f64 {
        let passed = self.base.1.elapsed().as_secs_f64() * 1000.0;
        if passed < 1.0 { 1.0 } else { (ticks().wrapping_sub(self.base.0) as f64 / passed).max(1.0) }
    }

    /// The segments the threads have written since the last look go to `open`; each thread's open one too, marked
    /// with its ring.
    fn read_rings(&mut self) {
        let logs = LOGS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        self.taken.resize(logs.len(), 0);
        self.heads.resize(logs.len(), 0);
        for (ring, log) in logs.iter().enumerate() {
            let head = log.head.load(Acquire);
            self.heads[ring] = head;
            let mut taken = self.taken[ring];
            if head.wrapping_sub(taken) as usize >= RING {
                // The thread wrote over what was not read: the oldest half of the ring is given up.
                let skipped = head.wrapping_sub(taken) - (RING / 2) as u32;
                self.lost += u64::from(skipped);
                taken = taken.wrapping_add(skipped);
            }
            let copy = |index: u32, from: u32| {
                let s = &log.segments[index as usize % RING];
                Seg {
                    thread: log.thread,
                    list: s.list.load(Relaxed),
                    first: s.first.load(Relaxed),
                    last: s.last.load(Relaxed),
                    inside: s.inside.load(Relaxed),
                    calls: s.calls.load(Relaxed),
                    work: s.work.load(Relaxed),
                    waited: [s.waited[0].load(Relaxed), s.waited[1].load(Relaxed)],
                    from,
                }
            };
            if head == taken {
                continue;
            }
            // Those before the head no longer change.
            let mut index = taken.wrapping_add(1);
            while index != head {
                let segment = copy(index, CLOSED);
                if segment.list != 0 {
                    self.open.push(segment);
                }
                index = index.wrapping_add(1);
            }
            self.taken[ring] = head.wrapping_sub(1);
            let segment = copy(head, ring as u32);
            if segment.list != 0 {
                self.open.push(segment);
            }
        }
    }

    /// The title called present at `present` for frame `number`: the frame is put together and added to the
    /// window.
    fn frame(&mut self, present: u64, number: u64) {
        self.read_rings();
        let rate = self.rate();
        for line in self.put_together(present, number, rate) {
            tracing::info!("{line}");
        }
    }

    /// The frame `number` that the present at `present` ends, from the segments in `open` and the submissions
    /// since the present before, added to the window (`rate`: ticks of a millisecond). What comes back is that
    /// frame whole, when one is due.
    fn put_together(&mut self, present: u64, number: u64, rate: f64) -> Vec<String> {
        let submissions = std::mem::take(&mut self.submissions);
        let (lists, used, unseen) = lists_of(&mut self.open, &submissions);
        // A thread's open segment that a frame took is done with; one that none took is read again.
        for segment in &used {
            if segment.from != CLOSED {
                self.taken[segment.from as usize] = self.heads[segment.from as usize];
            }
        }
        self.open.retain(|segment| segment.from == CLOSED);
        // Calls on a list that was never submitted are let go after twenty seconds.
        let old = present.saturating_sub((rate * 20_000.0) as u64);
        let before = self.open.len();
        self.open.retain(|segment| segment.last >= old);
        self.never_submitted += (before - self.open.len()) as u64;
        self.passes.retain(|pass| pass.end >= old);
        let previous = self.previous_present.replace(present);
        if lists.len() < WORLD {
            self.window.others += 1;
            self.keep(After { frame: number, call: present, ..After::default() });
            return Vec::new();
        }
        let spans: Vec<(u64, u64)> = lists.iter().map(|l| (l.first, l.last)).collect();
        let start = spans.iter().map(|s| s.0).min().unwrap_or(0);
        let end = spans.iter().map(|s| s.1).max().unwrap_or(0);
        let period = self.previous_start.replace(start).map_or(0, |before| start.saturating_sub(before));
        self.keep(After { frame: number, world: true, start, period, call: present, ..After::default() });
        let run = run_from_end(&spans);
        let (heaviest, heaviest_lists) = heaviest_run(&spans);
        let (none, one) = open_counts(&spans, start, end);
        // A list's number among the frame's lists of its name, by first call.
        let mut order: Vec<usize> = (0..lists.len()).collect();
        order.sort_by_key(|&i| lists[i].first);
        let mut seen: HashMap<u32, u32> = HashMap::new();
        let mut number = vec![0; lists.len()];
        for &i in &order {
            let n = seen.entry(lists[i].name).or_insert(0);
            *n += 1;
            number[i] = *n;
        }
        let threads = by_thread(&used);
        let w = &mut self.window;
        w.frames += 1;
        w.lists += lists.len() as u64;
        w.threads += threads.len() as u64;
        w.calls += lists.iter().map(|l| l.calls).sum::<u64>();
        w.work += lists.iter().map(|l| l.work).sum::<u64>();
        w.span += end - start;
        w.none += none;
        w.one += one;
        let since = |tick: u64| tick as i64 - start as i64;
        if let (Some(first), Some(last)) = (submissions.first(), submissions.last()) {
            w.first_submission += since(first.at);
            w.last_submission += since(last.at);
        }
        w.present += since(present);
        if let Some(previous) = previous {
            w.after_present += start as i64 - previous as i64;
            w.after_present_frames += 1;
        }
        w.unseen += u64::from(unseen);
        w.run_lists += run.len() as u64;
        w.run_in_lists += run.iter().map(|&i| spans[i].1 - spans[i].0).sum::<u64>();
        // (A list on the run began at or after the close of the one before it.)
        let gaps: Vec<u64> = run.windows(2).map(|pair| spans[pair[0]].0 - spans[pair[1]].1).collect();
        w.run_gaps += gaps.iter().sum::<u64>();
        w.run_largest_gap += gaps.iter().copied().max().unwrap_or(0);
        w.heaviest += heaviest;
        w.heaviest_lists += heaviest_lists.len() as u64;
        for (thread, in_lists, covered, inside, calls) in threads {
            let sums = w.by_thread.entry(thread).or_default();
            for (sum, more) in sums.iter_mut().zip([1, in_lists, covered, inside, calls]) {
                *sum += more;
            }
        }
        for (i, listed) in lists.iter().enumerate() {
            let named = w.by_name.entry((listed.name, number[i])).or_default();
            named.frames += 1;
            named.span += listed.last - listed.first;
            named.first += listed.first - start;
            named.calls += listed.calls;
            named.work += listed.work;
            named.inside += listed.inside;
            if run.contains(&i) {
                named.run_frames += 1;
                named.run_span += listed.last - listed.first;
            }
            for kind in 0..2 {
                w.waited[kind] += listed.waited[kind];
                if run.contains(&i) {
                    w.waited_on_run[kind] += listed.waited[kind];
                }
            }
        }
        // The heap pass: the run of it that ended inside a list of this frame.
        let mut ran = false;
        self.passes.retain(|pass| {
            let Some(i) = lists.iter().position(|l| l.list == pass.list && l.first <= pass.end && pass.end <= l.last) else {
                return true;
            };
            if !ran {
                ran = true;
                w.pass_frames += 1;
                w.pass_began += since(pass.end) - (pass.whole_ns as f64 * rate / 1e6) as i64;
                if run.contains(&i) {
                    w.pass_on_run += 1;
                }
                *w.pass_lists.entry((lists[i].name, number[i])).or_default() += 1;
                *w.pass_threads.entry(pass.thread).or_default() += 1;
            }
            w.pass_whole_ns += pass.whole_ns;
            w.pass_textures_ns += pass.textures_ns;
            false
        });
        match self.whole_frame {
            Some((due, every)) if Instant::now() >= due => {
                self.whole_frame = Some((Instant::now() + every, every));
                self.whole(&lists, &number, &run, start, rate)
            }
            _ => Vec::new(),
        }
    }

    fn shown(&self, name: (u32, u32)) -> String {
        let text = self.names.get(name.0 as usize).map_or("?", String::as_str);
        if name.1 > 1 { format!("{text}#{}", name.1) } else { text.to_string() }
    }

    /// One frame whole: a row a list, in the order of their first calls.
    fn whole(&self, lists: &[Listed], number: &[u32], run: &[usize], start: u64, rate: f64) -> Vec<String> {
        let ms = |ticks: u64| ticks as f64 / rate;
        let mut text = vec![format!(
            "recording chain, one frame whole ({} lists; ms from the frame's first call; * = on the run that ends the recording): \
             list: thread | first - close | calls, draws and dispatches | ms in our calls | ms waiting for the view heap's lock, for \
             pipelines | segments, parts | name",
            lists.len()
        )];
        let mut order: Vec<usize> = (0..lists.len()).collect();
        order.sort_by_key(|&i| lists[i].first);
        for (row, &i) in order.iter().enumerate() {
            let l = &lists[i];
            text.push(format!(
                "recording chain, row {row}{}: {} | {:.2} - {:.2} | {}, {} | {:.2} | {:.2}, {:.2} | {}, {} | {}",
                if run.contains(&i) { " *" } else { "" },
                l.thread,
                ms(l.first - start),
                ms(l.last - start),
                l.calls,
                l.work,
                ms(l.inside),
                l.waited[0] as f64 / 1e6,
                l.waited[1] as f64 / 1e6,
                l.segments,
                l.parts,
                self.shown((l.name, number[i]))
            ));
        }
        text
    }

    /// The lines of the window are written, and a new window begins.
    fn lines(&mut self) {
        let seconds = self.window_began.elapsed().as_secs_f64();
        self.window_began = Instant::now();
        let rate = self.rate();
        for line in self.lines_text(seconds, rate) {
            tracing::info!("{line}");
        }
    }

    /// The window's lines (`seconds` it took; `rate`: ticks of a millisecond); the window is emptied.
    fn lines_text(&mut self, seconds: f64, rate: f64) -> Vec<String> {
        let w = std::mem::take(&mut self.window);
        if w.frames == 0 {
            return Vec::new();
        }
        let mut text = Vec::new();
        let frames = w.frames as f64;
        // Ticks summed over the frames, as milliseconds a frame.
        let ms = |ticks: u64| ticks as f64 / rate / frames;
        let signed = |ticks: i64| ticks as f64 / rate / frames;
        let a_frame = |count: u64| count as f64 / frames;
        let calls = MODE.load(Relaxed) == CALLS;
        text.push(format!(
            "recording chain per frame (VICTORY_RECORD_CHAIN={}; {} world frames and {} other presents in {seconds:.1} s): {:.1} lists \
             on {:.1} threads, {:.0} calls, {:.0} draws and dispatches; first call to last close {:.2} ms, of it {:.2} ms with no \
             list open and {:.2} ms with one; first submission at {:.2} ms, last at {:.2}, present at {:.2}; the frame's first \
             call came {:.2} ms after the present before it; {:.2} lists a frame submitted with no call seen; since the start {} \
             segments lost (must be 0), {} let go as never submitted",
            if calls { "calls" } else { "1" },
            w.frames,
            w.others,
            a_frame(w.lists),
            a_frame(w.threads),
            a_frame(w.calls),
            a_frame(w.work),
            ms(w.span),
            ms(w.none),
            ms(w.one),
            signed(w.first_submission),
            signed(w.last_submission),
            signed(w.present),
            w.after_present as f64 / rate / (w.after_present_frames.max(1) as f64),
            a_frame(w.unseen),
            self.lost,
            self.never_submitted
        ));
        let mut threads: Vec<(u32, [u64; 5])> = w.by_thread.iter().map(|(&t, &s)| (t, s)).collect();
        threads.sort_by_key(|t| std::cmp::Reverse(t.1[2]));
        let threads: Vec<String> = threads
            .iter()
            .take(8)
            .map(|(thread, s)| {
                format!(
                    "thread {thread}: {:.1} lists {:.2} ms in lists ({} in our calls) {:.2} idle, {:.0} calls, in {:.0} % of frames",
                    a_frame(s[1]),
                    ms(s[2]),
                    if calls { format!("{:.2}", ms(s[3])) } else { "-".to_string() },
                    // Of the frames it recorded in: the span less its lists.
                    ((w.span as f64 / frames) * (s[0] as f64 / frames) - s[2] as f64 / frames).max(0.0) / rate,
                    a_frame(s[4]),
                    s[0] as f64 * 100.0 / frames
                )
            })
            .collect();
        text.push(format!("recording chain, threads per frame (busiest first): {}", threads.join("; ")));
        let mut names: Vec<((u32, u32), Named)> = w.by_name.iter().map(|(&k, &v)| (k, v)).collect();
        names.sort_by_key(|n| std::cmp::Reverse(n.1.run_span));
        let on_run: Vec<String> = names
            .iter()
            .filter(|n| n.1.run_frames > 0)
            .take(8)
            .map(|(name, n)| format!("{}: {:.2} ms, {:.0} %", self.shown(*name), ms(n.run_span), n.run_frames as f64 * 100.0 / frames))
            .collect();
        text.push(format!(
            "recording chain, the run that ends the recording per frame: {:.1} lists, {:.2} ms in lists + {:.2} ms in gaps (the \
             largest {:.2}) of the {:.2}; the heaviest run end to start {:.2} ms in {:.1} lists; by list, ms a frame on the run and \
             the share of frames on it: {}",
            a_frame(w.run_lists),
            ms(w.run_in_lists),
            ms(w.run_gaps),
            ms(w.run_largest_gap),
            ms(w.span),
            ms(w.heaviest),
            a_frame(w.heaviest_lists),
            on_run.join("; ")
        ));
        let most = |counts: &HashMap<(u32, u32), u64>| counts.iter().max_by_key(|c| *c.1).map(|(&k, &n)| (k, n));
        let pass = match (w.pass_frames, most(&w.pass_lists), w.pass_threads.iter().max_by_key(|t| *t.1)) {
            (0, ..) | (_, None, _) | (_, _, None) => "the heap pass was seen in no list call".to_string(),
            (passes, Some((list, in_list)), Some((thread, on_thread))) => format!(
                "the heap pass ran in {:.0} % of frames: buffer half {:.2} ms from {:.2} ms after the first call, texture half \
                 {:.2} ms; in list {} ({:.0} % of them), on thread {thread} ({:.0} %), its list on the run in {:.0} %",
                passes as f64 * 100.0 / frames,
                (w.pass_whole_ns.saturating_sub(w.pass_textures_ns)) as f64 / 1e6 / passes as f64,
                w.pass_began as f64 / rate / passes as f64,
                w.pass_textures_ns as f64 / 1e6 / passes as f64,
                self.shown(list),
                in_list as f64 * 100.0 / passes as f64,
                *on_thread as f64 * 100.0 / passes as f64,
                w.pass_on_run as f64 * 100.0 / passes as f64
            ),
        };
        text.push(format!(
            "recording chain, ours per frame: {pass}; waits inside list calls: the view heap's lock {:.2} ms ({:.2} on the run's \
             lists), pipelines {:.2} ms ({:.2})",
            w.waited[HEAP_LOCK] as f64 / 1e6 / frames,
            w.waited_on_run[HEAP_LOCK] as f64 / 1e6 / frames,
            w.waited[PIPELINES] as f64 / 1e6 / frames,
            w.waited_on_run[PIPELINES] as f64 / 1e6 / frames
        ));
        names.sort_by_key(|n| std::cmp::Reverse(n.1.span));
        let longest: Vec<String> = names
            .iter()
            .take(6)
            .map(|(name, n)| {
                let seen = n.frames.max(1) as f64;
                format!(
                    "{}: {:.2} ms from {:.2} ms, {:.0} calls, {:.0} draws and dispatches, {} ms in our calls, in {:.0} % of frames",
                    self.shown(*name),
                    n.span as f64 / rate / seen,
                    n.first as f64 / rate / seen,
                    n.calls as f64 / seen,
                    n.work as f64 / seen,
                    if calls { format!("{:.2}", n.inside as f64 / rate / seen) } else { "-".to_string() },
                    n.frames as f64 * 100.0 / frames
                )
            })
            .collect();
        text.push(format!("recording chain, the longest lists (a mean over the frames each is in): {}", longest.join("; ")));
        if w.after_frames > 0 {
            let shown = w.after_frames as f64;
            let fenced = w.fence_frames.max(1) as f64;
            text.push(format!(
                "recording chain, after the recording per frame ({} frames with their shows in): a frame every {:.2} ms; the title's \
                 present call at {:.2} ms after the first call; the thread that shows reaches that present (every list of the frame \
                 handed to the card) {:.2} ms after the call and has shown it {:.2} ms later; the frame's last fence is set {:.2} ms \
                 after that hand-over, {:.2} ms after the title's call ({:.1} fences a frame, each set {:.2} ms after its Signal)",
                w.after_frames,
                w.period as f64 / rate / w.periods.max(1) as f64,
                w.call as f64 / rate / shown,
                w.to_card as f64 / rate / shown,
                w.showing as f64 / rate / shown,
                w.card as f64 / rate / fenced,
                w.after_call as f64 / rate / fenced,
                w.fences as f64 / fenced,
                w.lat_ns as f64 / 1e6 / w.fences.max(1) as f64
            ));
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(thread: u32, list: usize, first: u64, last: u64) -> Seg {
        Seg { thread, list, first, last, inside: 0, calls: 1, work: 0, waited: [0; 2], from: CLOSED }
    }

    /// The run that ends the recording goes back from the list that closes last through the lists that closed
    /// before each began; a list that overlaps the one after it is beside the run, not on it.
    #[test]
    fn the_run_goes_back_from_the_last_close() {
        // Thread A: 0-10, 10-30. Thread B: 5-28 (overlaps the second), then 31-50 (after both).
        let spans = [(0, 10), (10, 30), (5, 28), (31, 50)];
        assert_eq!(run_from_end(&spans), vec![3, 1, 0]);
        // Gaps on it: 31 - 30 and 10 - 10.
        let run = run_from_end(&spans);
        let gaps: Vec<u64> = run.windows(2).map(|p| spans[p[0]].0 - spans[p[1]].1).collect();
        assert_eq!(gaps, vec![1, 0]);
        // A lone list is its own run; none is none.
        assert_eq!(run_from_end(&[(4, 9)]), vec![0]);
        assert!(run_from_end(&[]).is_empty());
        // Two lists closing together: the one that began first ends the run.
        assert_eq!(run_from_end(&[(6, 20), (2, 20)]), vec![1]);
    }

    /// The heaviest run is the one with the most time in lists, which need not be the one that ends last.
    #[test]
    fn the_heaviest_run_has_the_most_time_in_lists() {
        // 0-40 alone is 40 ticks; 0-10, 10-30, 31-50 are 49; 45-52 ends last but has only 7 behind 0-40 = 47.
        let spans = [(0, 40), (0, 10), (10, 30), (31, 50), (45, 52)];
        let (most, run) = heaviest_run(&spans);
        assert_eq!(most, 49);
        assert_eq!(run, vec![3, 2, 1]);
        assert_eq!(run_from_end(&spans), vec![4, 0]);
        assert_eq!(heaviest_run(&[]), (0, Vec::new()));
        assert_eq!(heaviest_run(&[(3, 8)]), (5, vec![0]));
    }

    /// How serial a span is: the ticks with no list open and with exactly one.
    #[test]
    fn the_span_is_told_by_how_many_lists_are_open() {
        // 0-10 one; 10-12 none; 12-20 one; 20-30 two; 30-35 one.
        let spans = [(0, 10), (12, 30), (20, 35)];
        assert_eq!(open_counts(&spans, 0, 35), (2, 10 + 8 + 5));
        // A close and an open at one tick leave no moment with none open.
        assert_eq!(open_counts(&[(0, 10), (10, 20)], 0, 20), (0, 20));
    }

    /// A frame's lists are the lists submitted, each with the segments of its address that ended before that
    /// submission; later segments of the same address wait for the next submission, and a submitted list with no
    /// segment is counted.
    #[test]
    fn a_frame_takes_the_segments_that_ended_before_each_submission() {
        let mut open = vec![
            segment(1, 0xa0, 100, 200),
            segment(2, 0xa0, 250, 300), // the same list went on on another thread
            segment(1, 0xb0, 210, 400),
            segment(1, 0xa0, 900, 950), // recorded again after its submission: the next frame's
            segment(3, 0xc0, 120, 130), // never submitted here
        ];
        let submissions = [
            Submission { at: 500, kind: 0, lists: vec![(0xa0, 7, 1), (0xd0, 8, 1)] },
            Submission { at: 600, kind: 2, lists: vec![(0xb0, 9, 2)] },
        ];
        let (lists, used, unseen) = lists_of(&mut open, &submissions);
        assert_eq!(unseen, 1, "0xd0 has no segment");
        assert_eq!(used.len(), 3);
        assert_eq!(lists.len(), 2);
        let a = &lists[0];
        assert_eq!((a.list, a.kind, a.name, a.first, a.last, a.thread, a.segments, a.calls), (0xa0, 0, 7, 100, 300, 1, 2, 2));
        let b = &lists[1];
        assert_eq!((b.list, b.kind, b.name, b.parts, b.first, b.last), (0xb0, 2, 9, 2, 210, 400));
        // What is left waits: the later recording of 0xa0 and the list never submitted.
        assert_eq!(open, vec![segment(1, 0xa0, 900, 950), segment(3, 0xc0, 120, 130)]);
        // By thread: thread 1 recorded two lists (100 + 190 ticks), thread 2 one (50).
        let mut threads = by_thread(&used);
        threads.sort();
        assert_eq!(threads, vec![(1, 2, 290, 0, 2), (2, 1, 50, 0, 1)]);
    }

    /// The stamps as a thread writes them: calls on one list in a row are one segment, a reset begins none, a close
    /// ends one, draws and waits go to the call they came in.
    #[test]
    fn a_threads_calls_become_segments() {
        // (Whatever this thread stamped before is not this test's.)
        OPEN.with(|open| open.set(0));
        let base = mine().head.load(Relaxed);
        let read = || {
            let log = mine();
            let head = log.head.load(Relaxed);
            (base + 1..=head)
                .map(|i| {
                    let s = &log.segments[i as usize % RING];
                    (s.list.load(Relaxed), s.calls.load(Relaxed), s.work.load(Relaxed), s.waited[HEAP_LOCK].load(Relaxed), s.inside.load(Relaxed))
                })
                .collect::<Vec<_>>()
        };
        let call = |mode: u8, list: usize, closes: u32| {
            let entered = enter_as(mode, list, closes);
            leave_as(list, entered);
        };
        // A reset (the list has counted one after it), then three calls with a draw and a wait in the second.
        call(SPANS, 0x10, 0);
        forget_reset(0x10);
        call(SPANS, 0x10, 1);
        WORK.with(|w| w.set(1));
        WAITED.with(|w| w.set([700, 0]));
        call(SPANS, 0x10, 1);
        call(SPANS, 0x10, 1);
        // Another list, timed inside its calls too; then the first list again, closed meanwhile: a new segment.
        call(CALLS, 0x20, 0);
        call(CALLS, 0x20, 0);
        call(SPANS, 0x10, 2);
        let segments = read();
        assert_eq!(segments.len(), 4);
        assert_eq!(segments[0].0, 0, "the reset's segment is dropped");
        assert_eq!((segments[1].0, segments[1].1, segments[1].2, segments[1].3), (0x10, 3, 1, 700));
        assert_eq!((segments[2].0, segments[2].1), (0x20, 2));
        assert!(segments[2].4 > 0, "=calls counts the ticks inside the calls");
        assert_eq!((segments[3].0, segments[3].1, segments[3].4), (0x10, 1, 0));
        let log = mine();
        let timed = &log.segments[(base + 2) as usize % RING];
        assert!(timed.first.load(Relaxed) <= timed.last.load(Relaxed));
        // The list is closed and reset on another thread and recorded here again: this thread's open segment is
        // that list's, and still a new one begins; calls while the list's count stands go on in it.
        call(SPANS, 0x10, 4);
        call(SPANS, 0x10, 4);
        let segments = read();
        assert_eq!(segments.len(), 5);
        assert_eq!((segments[4].0, segments[4].1), (0x10, 2));
    }

    /// Two made-up frames through the reader, a tick a microsecond: the lines say what the stamps say. (Printed,
    /// so the reader beside the logs, `face\chain_lines.py`, can be held against the very wording.)
    #[test]
    fn the_lines_tell_made_up_frames() {
        let mut reader = Reader::new();
        reader.whole_frame = Some((Instant::now(), Duration::from_secs(60)));
        let rate = 1000.0;
        let frame = |reader: &mut Reader, at: u64, number: u64| -> Vec<String> {
            let name = |reader: &mut Reader, n: u32| reader.name(0, Some(format!("[compute {n:016x}]")));
            let mut lists = Vec::new();
            // Thread 1: two lists end to start. Thread 2: one beside them, one after both.
            for (thread, list, first, last, id) in
                [(1, 0xa1, 0, 10_000, 1), (1, 0xa2, 10_000, 30_000, 2), (2, 0xb1, 5_000, 28_000, 3), (2, 0xb2, 31_000, 50_000, 4)]
            {
                let mut s = segment(thread, list, at + first, at + last);
                (s.calls, s.work) = (100, 10);
                if list == 0xa2 {
                    s.waited[HEAP_LOCK] = 2_000_000;
                }
                reader.open.push(s);
                lists.push((list, name(reader, id), 1));
            }
            // Thread 3: twelve short lists of one name, half a millisecond each, one every millisecond.
            for i in 0..12u64 {
                let list = 0xc00 + i as usize;
                reader.open.push(segment(3, list, at + i * 1000, at + i * 1000 + 500));
                lists.push((list, name(reader, 9), 1));
            }
            reader.submissions.push(Submission { at: at + 52_000, kind: 0, lists });
            // The heap pass ran four milliseconds, one of them its texture half, inside the list beside the run.
            reader.passes.push(Pass { thread: 2, list: 0xb1, end: at + 20_000, whole_ns: 4_000_000, textures_ns: 1_000_000 });
            reader.put_together(at + 53_000, number, rate)
        };
        let whole = frame(&mut reader, 1_000_000, 1);
        assert_eq!(whole.len(), 17, "a heading and a row a list");
        assert!(whole[1].starts_with("recording chain, row 0 *: 1 | 0.00 - 10.00 | 100, 10 |"), "{}", whole[1]);
        assert!(frame(&mut reader, 1_060_000, 2).is_empty(), "one frame whole a minute");
        // After each recording: the thread that shows is at the frame's present 2 ms after the title's call and has
        // shown it 1 ms later; two fences are set, 5 and 9 ms after their Signals, the last 10 ms after the call.
        for (number, call) in [(1, 1_053_000), (2, 1_113_000)] {
            reader.take(Event::Shows { at: call + 2_000, frame: number });
            reader.take(Event::Shown { at: call + 3_000, frame: number });
            reader.take(Event::FenceSet { at: call + 7_000, frame: number, after_ns: 5_000_000 });
            reader.take(Event::FenceSet { at: call + 10_000, frame: number, after_ns: 9_000_000 });
        }
        // Four presents with nothing recorded (a loading screen): the two frames' numbers go to the window.
        for number in 3..=6 {
            assert!(reader.put_together(1_200_000 + number * 1_000, number, rate).is_empty());
        }
        let lines = reader.lines_text(5.0, rate);
        for line in whole.iter().chain(&lines) {
            println!("{line}");
        }
        assert_eq!(lines.len(), 6);
        assert!(
            lines[5].contains(
                "(2 frames with their shows in): a frame every 60.00 ms; the title's present call at 53.00 ms after the first call; \
                 the thread that shows reaches that present (every list of the frame handed to the card) 2.00 ms after the call and \
                 has shown it 1.00 ms later; the frame's last fence is set 8.00 ms after that hand-over, 10.00 ms after the title's \
                 call (2.0 fences a frame, each set 7.00 ms after its Signal)"
            ),
            "{}",
            lines[5]
        );
        assert!(
            lines[0].contains(
                "2 world frames and 4 other presents in 5.0 s): 16.0 lists on 3.0 threads, 412 calls, 40 draws and dispatches; first \
                 call to last close 50.00 ms, of it 1.00 ms with no list open and 23.50 ms with one; first submission at 52.00 ms, last \
                 at 52.00, present at 53.00; the frame's first call came 7.00 ms after the present before it; 0.00 lists"
            ),
            "{}",
            lines[0]
        );
        assert!(
            lines[1].starts_with(
                "recording chain, threads per frame (busiest first): thread 2: 2.0 lists 42.00 ms in lists (- in our calls) 8.00 idle, \
                 200 calls, in 100 % of frames; thread 1: 2.0 lists 30.00 ms"
            ),
            "{}",
            lines[1]
        );
        assert!(
            lines[2].contains(
                "3.0 lists, 49.00 ms in lists + 1.00 ms in gaps (the largest 1.00) of the 50.00; the heaviest run end to start 49.00 ms \
                 in 3.0 lists; by list, ms a frame on the run and the share of frames on it: k0 [compute 0000000000000002]: 20.00 ms, \
                 100 %; k0 [compute 0000000000000004]: 19.00 ms, 100 %; k0 [compute 0000000000000001]: 10.00 ms, 100 %"
            ),
            "{}",
            lines[2]
        );
        assert!(
            lines[3].contains(
                "the heap pass ran in 100 % of frames: buffer half 3.00 ms from 16.00 ms after the first call, texture half 1.00 ms; in \
                 list k0 [compute 0000000000000003] (100 % of them), on thread 2 (100 %), its list on the run in 0 %; waits inside list \
                 calls: the view heap's lock 2.00 ms (2.00 on the run's lists), pipelines 0.00 ms (0.00)"
            ),
            "{}",
            lines[3]
        );
        assert!(
            lines[4].contains(
                "k0 [compute 0000000000000003]: 23.00 ms from 5.00 ms, 100 calls, 10 draws and dispatches, - ms in our calls, in 100 % \
                 of frames"
            ),
            "{}",
            lines[4]
        );
    }

    /// What a stamped call costs, printed (`cargo test ... -- --nocapture`): the mean of a million calls on four
    /// lists in turn of 64 calls each.
    #[test]
    fn the_cost_of_a_stamped_call_is_printed() {
        for (mode, name) in [(SPANS, "=1"), (CALLS, "=calls")] {
            let started = Instant::now();
            let mut calls = 0u64;
            for round in 0..15_625usize {
                let list = 0x1000 + (round % 4) * 0x100;
                for _ in 0..64 {
                    let entered = enter_as(mode, list, std::hint::black_box(0));
                    leave_as(list, std::hint::black_box(entered));
                    calls += 1;
                }
            }
            let each = started.elapsed().as_nanos() as f64 / calls as f64;
            println!("VICTORY_RECORD_CHAIN{name}: {each:.1} ns a stamped list call ({calls} calls)");
            assert!(each < 2_000.0, "{each} ns a call");
        }
    }
}
