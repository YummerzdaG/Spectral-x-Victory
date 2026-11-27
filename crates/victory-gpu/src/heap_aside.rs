//! The pass over the view heap's buffer views beside the recording
//! (`VICTORY_HEAP_PASS_ASIDE=1`; `check`; off by default).
//!
//! [`crate::draw::State::heap_buffers`] runs once a frame on whichever
//! thread of the title records the frame's first shader that picks buffers
//! by a computed index: it looks at every buffer view of the heap written
//! since the last pass, makes its host slot, finds its host copy and has
//! the list bring the copies up to date. 16 ms of one recording thread a
//! frame in play (8,000 slots), 23 to 104 ms in the opening, and the
//! recording phase is as long as its longest thread. With the switch a
//! thread of ours does the looking while the title records on.
//!
//! Who touches what. The recording thread keeps what belongs to its list at
//! that moment: the once-a-list key, the kept table of strides, the
//! once-a-frame rule, the texture half of the pass (`heap_textures`, or the
//! thread of `crate::heap_worker`). The side thread takes the buffer half:
//! the slots written since the pass before (and those whose turn it is),
//! their host slots (`HostHeap::mirror`), their host copies
//! (`descriptor::host::buffer_copy`), the ranges kept from pass to pass and
//! the span of each copy. These are the heap's and the copies' own tables,
//! which five recording threads and the submitting thread's pass over the
//! heap's records read and write side by side already, behind their locks;
//! nothing of the list is touched there.
//!
//! What orders it. Against its list: what the pass finds are refreshes of
//! host copies, which are steps of the list for its submission, and what it
//! makes are descriptors, which the card reads when the list runs: the
//! list's close waits for the pass ([`crate::host::HostList::take_coming`]),
//! and the refreshes are put among the list's steps at the place where the
//! pass was begun, with the leave-outs the list's own note of refreshed
//! ranges would have made there ([`splice_plan`]). So the draw that asked
//! for the pass, and every later draw of that list, runs on the card with
//! the pass done, as before. Against the submission: nothing changes; the
//! submitting thread runs the refreshes as steps of that list. Against the
//! frame: one pass a frame as before, and passes run one after another in
//! the order they were begun (one thread). Against other lists of the frame:
//! as before, nothing orders them against the pass (what the title writes
//! into such buffers between lists of one frame is seen a frame late: the
//! pass's old shortcut); a slot gets its new descriptor when the pass
//! reaches it, on either thread.
//!
//! `check` runs the pass on the recording thread as ever and holds it
//! against the side pass: the list's steps against what the splice would
//! have made of them, and each slot against a second look at it by the side
//! thread, where neither its record nor the tables of copies changed in
//! between ([`CHECKED`]; both differences must read 0).
//!
//! After avatarmanz/VIctory-7900XTX f672130 ("The pass over the heap's
//! buffer views is made beside the recording", 2026-11-25,
//! GPL-3.0-or-later), which every build of that family carries on by
//! default; the spread of the slots looked at for no write
//! (`VICTORY_HEAP_SPREAD`) after its 2aa8134. Ported by hand onto this
//! tree's pass; the check, the leave-outs of the splice and the helper
//! threads' taking of parts are this tree's.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// A host copy, and the title memory of it to bring up to date: address,
/// bytes.
pub(crate) type Refresh = (Arc<crate::shadow::Shadow>, u64, u64);

/// A look at a slot, kept for the check: the slot, its record's words when
/// it was looked at, the count of the tables of copies then
/// (`crate::shadow::tables_count`), and what it showed: the copy (its
/// address in our memory) and the title memory its view reads (from, to).
pub(crate) type Look = (u32, Option<[u32; 3]>, u64, Option<(usize, u64, u64)>);

/// What a pass is finding, until it has.
pub(crate) struct Coming(Mutex<Option<Vec<Refresh>>>, Condvar);

/// Since the last line: passes begun beside the recording, microseconds
/// lists waited for them at their close, microseconds the passes took in
/// either mode (looking at slots; the spans of their copies), heaps that
/// were gone before their pass ran.
pub(crate) static ASIDE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the last line, in every mode: slots looked at because they were
/// written, slots looked at because it was their turn, the passes that
/// looked at every slot, the longest pass in microseconds.
pub(crate) static LOOKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Since the start: lists sent to the card with their pass's refreshes
/// still to come. Must be 0: a list's close takes them.
pub(crate) static SENT_WITHOUT: AtomicU64 = AtomicU64::new(0);
/// With `check`, since the start: lists whose pass was held against the side
/// pass's steps; of them, lists whose steps would differ (must be 0); slots
/// the side thread looked at again with their record and the tables of
/// copies as the recording thread's pass had them; of them, slots that
/// showed other title memory (must be 0), and slots that showed another
/// copy of the same memory; slots not held against anything because their
/// record was written in between; because a copy was made or let go in
/// between.
pub(crate) static CHECKED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

#[cfg(test)]
thread_local! {
    /// A test's choice for [`mode`], for its thread only.
    pub(crate) static TEST_ASIDE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// A test's choice for [`spread`], for its thread only.
    pub(crate) static TEST_SPREAD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// What `VICTORY_HEAP_PASS_ASIDE` asks for: 0 the pass on the recording
/// thread, as before; 1 beside the recording; 2 (`check`) on the recording
/// thread as before, held against what the side pass would give.
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_ASIDE.get() {
        return mode;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_HEAP_PASS_ASIDE").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        match mode {
            1 => tracing::info!(
                "the pass over the heap's buffer views runs beside the recording (VICTORY_HEAP_PASS_ASIDE=1): a list's close waits for it"
            ),
            2 => tracing::info!(
                "the pass over the heap's buffer views runs on the recording thread as before and is held against the pass beside \
                 the recording (VICTORY_HEAP_PASS_ASIDE=check): its line's two differences must read 0"
            ),
            _ => {}
        }
        mode
    })
}

/// Whether the pass runs beside the recording (`VICTORY_HEAP_PASS_ASIDE=1`).
pub(crate) fn on() -> bool {
    mode() == 1
}

/// Whether the pass on the recording thread is held against the side pass
/// (`VICTORY_HEAP_PASS_ASIDE=check`).
pub(crate) fn check() -> bool {
    mode() == 2
}

/// Passes after which every buffer slot of a heap has been looked at again.
pub(crate) const ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a sixteenth of them
/// at every pass, each slot at every sixteenth pass (`VICTORY_HEAP_SPREAD=1`;
/// off by default: all of them at every sixteenth pass).
///
/// All at once is a pass over every buffer view of the heap on one frame in
/// sixteen (37,000 to 72,000 slots in the world), on a thread that records
/// the frame or, beside the recording, waited for at a list's close. A slot
/// is looked at as often as before.
pub(crate) fn spread() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SPREAD.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HEAP_SPREAD").is_ok_and(|v| v.trim() == "1"))
}

/// The threads a pass looks at its slots on, this one counted
/// (`VICTORY_HEAP_PASS_THREADS=<n>`, 1 to 8; 1 if not given: the thread of
/// the pass alone).
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_HEAP_PASS_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(1, |n| n.clamp(1, 8))
    })
}

impl Coming {
    /// What the pass found; waits for it.
    pub(crate) fn wait(&self) -> Vec<Refresh> {
        let began = std::time::Instant::now();
        let mut found = self.0.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(found) = found.take() {
                ASIDE[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
                return found;
            }
            found = self.1.wait(found).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn found(&self, what: Vec<Refresh>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(what);
        self.1.notify_all();
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// `work` begins on the thread kept for it, one job after another in the
/// order begun; here and now if there is no such thread.
pub(crate) fn begin(work: impl FnOnce() -> Vec<Refresh> + Send + 'static) -> Arc<Coming> {
    static THREAD: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    let coming = Arc::new(Coming(Mutex::new(None), Condvar::new()));
    let told = coming.clone();
    let job: Job = Box::new(move || {
        // (However it ends, the list that waits goes on.)
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_default();
        told.found(found);
    });
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-heap-aside".into())
            .spawn(move || {
                crate::framelog::keep_on_fast_cores("victory-heap-aside");
                jobs.into_iter().for_each(|job| job())
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
    coming
}

/// The threads kept for [`each`]: what they are to do, and the word that
/// there is something. The pass's own: the threads kept for a submission's
/// copies (`crate::shadow::wide_run`) are the submitting thread's, and
/// nothing of the pass may stand in its way.
struct Helpers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: Condvar,
}

fn helpers(n: usize) -> &'static Helpers {
    static HELPERS: OnceLock<Helpers> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let helpers = HELPERS.get_or_init(|| Helpers { jobs: Mutex::default(), more: Condvar::new() });
    STARTED.call_once(|| {
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("victory-heap-views-{i}")).spawn(move || {
                let helpers = HELPERS.get().expect("made above");
                loop {
                    let job = {
                        let mut jobs = helpers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.pop_front() {
                                break job;
                            }
                            jobs = helpers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    job();
                }
            });
        }
    });
    helpers
}

/// `work(n)` for every `n` below `parts`, on `threads` threads (this one and
/// the helpers kept), each part once; returns when all of them are done. A
/// part that panics counts as done.
pub(crate) fn each(threads: usize, parts: usize, work: Arc<dyn Fn(usize) + Send + Sync>) {
    if threads < 2 || parts < 2 {
        (0..parts).for_each(|n| work(n));
        return;
    }
    let next = Arc::new(AtomicUsize::new(0));
    let left = Arc::new((Mutex::new(parts), Condvar::new()));
    // Parts are taken one at a time by whoever is free: a helper that comes
    // late finds none left, and this thread alone would do them all.
    let run = {
        let (next, left) = (next.clone(), left.clone());
        move || loop {
            let n = next.fetch_add(1, Relaxed);
            if n >= parts {
                break;
            }
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(n)));
            let mut l = left.0.lock().unwrap_or_else(|e| e.into_inner());
            *l -= 1;
            if *l == 0 {
                left.1.notify_all();
            }
        }
    };
    let helpers = helpers(threads - 1);
    {
        let mut jobs = helpers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..(threads - 1).min(parts - 1) {
            jobs.push_back(Box::new(run.clone()));
        }
    }
    helpers.more.notify_all();
    run();
    let mut l = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *l > 0 {
        l = left.1.wait(l).unwrap_or_else(|e| e.into_inner());
    }
}

/// A list's step as the splice sees it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Seen {
    /// A refresh of a host copy (its address in our memory): address, bytes.
    Refresh(usize, usize, usize),
    /// A step after which ranges are refreshed again: a title copy, a write
    /// of ours at a place (what empties the list's note of refreshed
    /// ranges).
    Again,
    /// Any other step.
    Other,
}

/// Where the refreshes a pass found (`found`: copy, address, bytes) go among
/// a list's `steps`, the pass having been begun at step `at`: as the list's
/// own pushing of them there, one by one, would have left the steps. A range
/// the list held already since the last [`Seen::Again`] is left out; a range
/// found twice goes in once; and a later refresh of a range put in goes, up
/// to the next [`Seen::Again`]. Returns the places in `found` of those to put
/// in at `at`, in order, and the places in `steps` of those that go, rising.
pub(crate) fn splice_plan(steps: &[Seen], at: usize, found: &[(usize, usize, usize)]) -> (Vec<usize>, Vec<usize>) {
    let at = at.min(steps.len());
    let mut held: std::collections::HashSet<(usize, usize, usize)> = steps[..at]
        .iter()
        .rev()
        .take_while(|step| **step != Seen::Again)
        .filter_map(|step| match step {
            Seen::Refresh(copy, address, bytes) => Some((*copy, *address, *bytes)),
            _ => None,
        })
        .collect();
    let mut new = std::collections::HashSet::new();
    let put: Vec<usize> = found
        .iter()
        .enumerate()
        .filter_map(|(i, key)| {
            held.insert(*key).then(|| {
                new.insert(*key);
                i
            })
        })
        .collect();
    let gone = steps[at..]
        .iter()
        .take_while(|step| **step != Seen::Again)
        .enumerate()
        .filter_map(|(i, step)| match step {
            Seen::Refresh(copy, address, bytes) if new.contains(&(*copy, *address, *bytes)) => Some(at + i),
            _ => None,
        })
        .collect();
    (put, gone)
}

/// A pass took `micros` in all: for the line's longest pass.
pub(crate) fn pass_took(micros: u64) {
    LOOKED[3].fetch_max(micros, Relaxed);
}

/// For the frame lines: the pass's own line, in every mode.
pub(crate) fn line(frames: f64) {
    let [written, turn, whole, longest] = std::array::from_fn::<u64, 4, _>(|i| LOOKED[i].swap(0, Relaxed));
    let [begun, waited, looking, spans, gone] = std::array::from_fn::<u64, 5, _>(|i| ASIDE[i].swap(0, Relaxed));
    let sent_without = SENT_WITHOUT.load(Relaxed);
    if written + turn + begun == 0 && sent_without == 0 {
        return;
    }
    let f = frames.max(1.0);
    tracing::info!(
        "the pass over the heap's buffer views per frame: {:.0} slots looked at as written since the pass before and {:.0} as their \
         turn came ({}; {:.2} passes looked at every slot), {:.1} ms looking at slots and {:.1} ms on their copies' spans ({} threads \
         looking), the longest pass {:.1} ms; beside the recording (VICTORY_HEAP_PASS_ASIDE={}): {:.2} passes begun there, {:.2} ms \
         waited for at their lists' close, {} heaps gone before their pass; lists sent with their pass's refreshes still to come, \
         since the start: {} (must be 0)",
        written as f64 / f,
        turn as f64 / f,
        if spread() { "VICTORY_HEAP_SPREAD=1: a sixteenth of the slots a pass" } else { "every slot at every sixteenth pass" },
        whole as f64 / f,
        looking as f64 / 1e3 / f,
        spans as f64 / 1e3 / f,
        threads(),
        longest as f64 / 1e3,
        match mode() {
            1 => "1",
            2 => "check",
            _ => "0",
        },
        begun as f64 / f,
        waited as f64 / 1e3 / f,
        gone,
        sent_without,
    );
    if check() {
        let c: [u64; 7] = std::array::from_fn(|i| CHECKED[i].load(Relaxed));
        tracing::info!(
            "the pass beside the recording, checked (VICTORY_HEAP_PASS_ASIDE=check), since the start: {} lists' passes held against \
             the steps the side pass would leave, {} of them would differ (must be 0); {} slots looked at again by the side thread \
             with their record and the tables of copies unchanged, {} of them showed other title memory (must be 0), {} another \
             copy of the same memory; not held against anything: {} slots written in between, {} with a copy made or let go in \
             between",
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            c[6],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a pass finds is waited for; a pass that panics lets the list go
    /// on with nothing; passes run one after another in the order begun.
    #[test]
    fn what_is_found_is_waited_for_and_a_panic_lets_the_list_go_on() {
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let order = Arc::new(Mutex::new(Vec::new()));
        let first = {
            let order = order.clone();
            begin(move || {
                let _ = wait.recv();
                order.lock().unwrap().push(1);
                Vec::new()
            })
        };
        let second = {
            let order = order.clone();
            begin(move || {
                order.lock().unwrap().push(2);
                Vec::new()
            })
        };
        assert!(first.0.lock().unwrap().is_none(), "not found before its work ran");
        assert!(second.0.lock().unwrap().is_none(), "the second waits for the first");
        go.send(()).unwrap();
        assert!(first.wait().is_empty());
        assert!(second.wait().is_empty());
        assert_eq!(*order.lock().unwrap(), [1, 2]);
        assert!(begin(|| panic!("a panic of the work")).wait().is_empty());
        assert!(begin(Vec::new).wait().is_empty());
    }

    /// A test's choice of the switches holds for its thread.
    #[test]
    fn a_test_chooses_the_switches_for_its_thread() {
        TEST_ASIDE.set(Some(1));
        TEST_SPREAD.set(Some(true));
        assert!(on() && !check() && spread());
        TEST_ASIDE.set(Some(2));
        TEST_SPREAD.set(Some(false));
        assert!(!on() && check() && !spread());
        TEST_ASIDE.set(Some(0));
        assert!(!on() && !check());
        TEST_ASIDE.set(None);
        TEST_SPREAD.set(None);
        assert!((1..=8).contains(&threads()));
    }

    /// Every part is done once, on one thread or several, and a part that
    /// panics does not keep the others or the caller.
    #[test]
    fn each_part_is_done_once() {
        for threads in [1, 2, 4] {
            for parts in [0, 1, 2, 7, 300] {
                let done: Arc<Vec<AtomicU64>> = Arc::new((0..parts).map(|_| AtomicU64::new(0)).collect());
                let seen = done.clone();
                each(
                    threads,
                    parts,
                    Arc::new(move |n| {
                        seen[n].fetch_add(1, Relaxed);
                    }),
                );
                assert!(done.iter().all(|d| d.load(Relaxed) == 1), "{threads} threads, {parts} parts");
            }
        }
        let done = Arc::new(AtomicU64::new(0));
        let seen = done.clone();
        each(
            3,
            9,
            Arc::new(move |n| {
                if n == 4 {
                    panic!("a part's panic");
                }
                seen.fetch_add(1, Relaxed);
            }),
        );
        assert_eq!(done.load(Relaxed), 8);
    }

    /// The splice goes by what the list's note of refreshed ranges held where
    /// the pass was begun: a range refreshed since the last title copy is
    /// left out, one refreshed before it is put in again; a range found
    /// twice goes in once; a later refresh of a range put in goes, up to the
    /// next title copy; a place past the end is the end.
    #[test]
    fn the_splice_leaves_out_what_the_list_itself_would_have() {
        use Seen::{Again, Other, Refresh};
        let (a, b, c) = ((1, 0x1000, 8), (1, 0x2000, 8), (2, 0x1000, 8));
        let r = |k: (usize, usize, usize)| Refresh(k.0, k.1, k.2);
        // Held since the copy: out. Refreshed before the copy only: in.
        assert_eq!(splice_plan(&[r(a), Again, r(b)], 3, &[a, b]), (vec![0], vec![]));
        // Found twice: once. The same range of another copy is another range.
        assert_eq!(splice_plan(&[Other], 1, &[a, a, c]), (vec![0, 2], vec![]));
        // A later refresh of a range put in goes; behind a title copy it stays.
        assert_eq!(splice_plan(&[Other, r(b), Other, r(a), Again, r(a)], 1, &[a]), (vec![0], vec![3]));
        // A later refresh of a range that was held already, and so not put in, stays.
        assert_eq!(splice_plan(&[r(a), Other, r(b)], 1, &[a, c]), (vec![1], vec![]));
        // Begun at the very start, and at a place past the end.
        assert_eq!(splice_plan(&[r(a)], 0, &[a]), (vec![0], vec![0]));
        assert_eq!(splice_plan(&[r(a)], 9, &[b]), (vec![0], vec![]));
        assert_eq!(splice_plan(&[], 0, &[]), (vec![], vec![]));
    }
}
