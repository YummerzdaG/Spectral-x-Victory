//! The pass that uploads textures picked by index, on a thread of its own
//! (`VICTORY_HEAP_WORKER=1`, or `=auto` only while the pass is heavy:
//! [`Auto`]; off by default; needs `VICTORY_LATE_WAIT`).
//!
//! [`crate::draw::State::heap_textures`] runs on whichever thread of the
//! title records the frame's first shader that picks textures by index: it
//! asks what of each due texture is mapped, makes the host texture, makes a
//! staging buffer and records the copy, up to 250 ms of every frame while a
//! backlog waits, and the threads waiting for that list wait with it. The
//! detiling of what it recorded then runs on the thread that submits. With
//! the switch the pass runs here, and the recording thread only wakes it.
//!
//! What keeps the picture as it was:
//! - the uploads are recorded into host lists of ours ([`Batch`]), which the
//!   next submission of the title's runs ahead of its own lists
//!   ([`take_ready`]): texture states are settled by submission order, as
//!   between any two lists;
//! - a texture's host slot is given its view at that submission, not before
//!   ([`Publish`]): until then shaders see what the slot showed, never a
//!   texture without its contents. (A host texture may be placed in memory
//!   another texture had: `crate::placed`.) A slot the title wrote again
//!   meanwhile is left to the write's own turn in the queue;
//! - the detiling done here is checked at submission as any texture's is:
//!   memory the title wrote in between is read again;
//! - a title texture the pass works on is held ([`crate::resource::hold`]),
//!   and so is the title's heap;
//! - the uploads before the title's decoration bake, which must be there
//!   for that draw, still run on the recording thread; the worker makes way
//!   for them ([`urgent`]).
// shortcut: what a submission shows for a texture is up to a frame later
// than when the recording thread did it all; with a backlog it is earlier,
// since the pass has the whole frame instead of a slice of it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use crate::descriptor::Heap;
use crate::host::HostList;
use crate::object::This;

/// `VICTORY_HEAP_WORKER`: 0 off, 1 the pass always on the worker, 2
/// (`=auto`) on the worker only while it is heavy ([`Auto`]).
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("VICTORY_HEAP_WORKER").as_deref() {
            Ok("1") => 1,
            Ok("auto") => 2,
            _ => 0,
        };
        if m != 0 && crate::host::late() { m } else { 0 }
    })
}

/// Whether the worker may run the pass: with it, every pass on another
/// thread first takes the pass from the worker ([`urgent`]). With `=auto`
/// this holds in both of its modes.
pub(crate) fn on() -> bool {
    mode() != 0
}

/// `VICTORY_HEAP_WORKER=auto`: the pass goes to the worker while the
/// texture pass is heavy (scene cuts, streaming bursts) and stays on the
/// recording thread in steady play, where the worker loses (the boat
/// -11 %, play +3.1 ms in hw1). The measure is the pass's milliseconds a
/// frame wherever it ran: the recording thread's pass, or the worker's
/// time at work. Over `VICTORY_HEAP_WORKER_ON_MS` (default 8) in one
/// frame, or its running mean over half of that, or a backlog at the last
/// pass (`VICTORY_HEAP_WORKER_DUE`, default 1024 slots due, the pass's own
/// test for a backlog; not skewed by the pass's budget or by captures),
/// the worker takes it;
/// back on the recording thread once the last
/// `VICTORY_HEAP_WORKER_OFF_FRAMES` frames (default 90) averaged under
/// `VICTORY_HEAP_WORKER_OFF_MS` (default 3) with no backlog. The way back
/// is judged on that window's average, not the running mean, which a slow
/// frame lifts over the mark for a while: in ha1r / ha1br play averaged
/// 1.5-2.3 ms a frame on the worker and it never gave the pass back.
struct Auto {
    on_us: u64,
    off_us: u64,
    off_frames: u64,
    due: u64,
}

fn auto() -> &'static Auto {
    static AUTO: OnceLock<Auto> = OnceLock::new();
    AUTO.get_or_init(|| {
        let read = |name: &str, default: f64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| *v >= 0.0).unwrap_or(default)
        };
        let a = Auto {
            on_us: (read("VICTORY_HEAP_WORKER_ON_MS", 8.0) * 1e3) as u64,
            off_us: (read("VICTORY_HEAP_WORKER_OFF_MS", 3.0) * 1e3) as u64,
            off_frames: read("VICTORY_HEAP_WORKER_OFF_FRAMES", 90.0) as u64,
            due: read("VICTORY_HEAP_WORKER_DUE", 1024.0) as u64,
        };
        tracing::info!(
            "textures picked by index: on their own thread while the pass is heavy (VICTORY_HEAP_WORKER=auto): over {:.1} ms \
             in a frame, a mean over {:.1} or {} slots due, back on the recording thread after {} frames under {:.1} ms",
            a.on_us as f64 / 1e3,
            a.on_us as f64 / 2e3,
            a.due,
            a.off_frames,
            a.off_us as f64 / 1e3
        );
        a
    })
}

/// `=auto`'s state.
#[derive(Default)]
struct AutoState {
    /// Whether the worker has the pass now.
    worker: bool,
    /// The frame being summed, and its microseconds of pass so far.
    frame: u64,
    us: u64,
    /// The running mean (an eighth of each new frame), in microseconds.
    mean: f64,
    /// On the worker: the pass's microseconds in each of the last frames
    /// (at most `off_frames`), and their sum.
    window: VecDeque<u64>,
    sum: u64,
}

impl AutoState {
    const fn new() -> Self {
        AutoState { worker: false, frame: 0, us: 0, mean: 0.0, window: VecDeque::new(), sum: 0 }
    }

    /// Closes the frames before `frame` (those with no pass count as 0) and
    /// decides who runs the next pass; `due`: slots due at the last pass. Returns the frames closed and
    /// whether the worker had them, and `Some(to_worker)` on a switch.
    fn advance(&mut self, a: &Auto, frame: u64, due: u64) -> (u64, bool, Option<bool>) {
        if frame <= self.frame {
            return (0, self.worker, None);
        }
        let gap = (frame - self.frame).min(64);
        let had = self.worker;
        let first = self.us;
        let mut last = first as f64;
        for _ in 0..gap {
            self.mean += (last - self.mean) / 8.0;
            last = 0.0;
        }
        self.frame = frame;
        self.us = 0;
        let mut switch = None;
        let backlog = a.due > 0 && due >= a.due;
        if !self.worker {
            if first >= a.on_us || self.mean >= a.on_us as f64 / 2.0 || backlog {
                self.worker = true;
                self.window.clear();
                self.sum = 0;
                switch = Some(true);
            }
        } else if backlog {
            self.window.clear();
            self.sum = 0;
        } else {
            let frames = a.off_frames.max(1) as usize;
            for i in 0..gap {
                let us = if i == 0 { first } else { 0 };
                self.window.push_back(us);
                self.sum += us;
                if self.window.len() > frames {
                    self.sum -= self.window.pop_front().unwrap_or(0);
                }
            }
            if self.window.len() >= frames && self.sum < a.off_us * frames as u64 {
                self.worker = false;
                // The running mean starts from the calm window, so the
                // next frame does not send the pass straight back.
                self.mean = self.sum as f64 / frames as f64;
                self.window.clear();
                self.sum = 0;
                switch = Some(false);
            }
        }
        (gap, had, switch)
    }
}

static AUTO_STATE: Mutex<AutoState> = Mutex::new(AutoState::new());
/// For the frame line, since the last one: frames on the recording thread,
/// frames on the worker, switches to the worker, switches back.
pub(crate) static AUTO_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether `=auto` is set (for the frame line).
pub(crate) fn auto_on() -> bool {
    mode() == 2
}

/// `us` microseconds of the texture pass, on whichever thread ran it, for
/// `=auto`'s measure.
pub(crate) fn spent(us: u64) {
    if mode() == 2 {
        lock(&AUTO_STATE).us += us;
    }
}

/// `=auto`: closes the frames before `frame` into the measure and decides
/// who runs the next pass. Whether the worker does.
fn auto_decide(frame: u64) -> bool {
    let a = auto();
    let mut s = lock(&AUTO_STATE);
    let due = crate::draw::HEAP_TEXTURES_QUEUE[1].load(Relaxed);
    let (closed, had, switch) = s.advance(a, frame, due);
    AUTO_STATS[usize::from(had)].fetch_add(closed, Relaxed);
    if let Some(to_worker) = switch {
        AUTO_STATS[if to_worker { 2 } else { 3 }].fetch_add(1, Relaxed);
    }
    s.worker
}

#[cfg(test)]
mod tests {
    use super::{Auto, AutoState};

    const A: Auto = Auto { on_us: 8_000, off_us: 3_000, off_frames: 90, due: 1024 };

    /// Runs `frames` frames of `us` microseconds of pass each; the number of
    /// them the worker had.
    fn run(s: &mut AutoState, us: u64, frames: u64) -> u64 {
        let mut worker = 0;
        for _ in 0..frames {
            s.us += us;
            let f = s.frame + 1;
            let (_, had, _) = s.advance(&A, f, 0);
            worker += u64::from(had);
        }
        worker
    }

    #[test]
    fn steady_play_stays_on_the_recording_thread() {
        let mut s = AutoState::new();
        assert_eq!(run(&mut s, 1_500, 2_000), 0, "the boat's 1.5 ms");
        assert_eq!(run(&mut s, 3_900, 2_000), 0, "just under half the high mark");
        assert!(!s.worker);
    }

    #[test]
    fn a_cut_goes_to_the_worker_at_once_and_comes_back_after_calm() {
        let mut s = AutoState::new();
        run(&mut s, 1_000, 100);
        // One heavy frame (a scene cut): the worker takes the next pass.
        s.us += 31_000;
        let f = s.frame + 1;
        assert_eq!(s.advance(&A, f, 0).2, Some(true));
        // The montage: heavy frames stay on the worker.
        assert_eq!(run(&mut s, 20_000, 300), 300);
        // Calm again: back once the last 90 frames average under 3 ms.
        let back = run(&mut s, 500, 400);
        assert!(!s.worker);
        assert!((70..100).contains(&back), "frames on the worker after the burst: {back}");
    }

    #[test]
    fn play_with_a_slow_frame_now_and_then_comes_back() {
        // ha1r / ha1br: about 2 ms a frame in play with a slow one every
        // second or so; the running mean crossed 3 ms on each and the
        // worker kept the pass. The window's average (2.6 ms) brings it back.
        let mut s = AutoState::new();
        s.worker = true;
        let mut back = None;
        for f in 1..2_000 {
            s.us = if f % 30 == 0 { 20_000 } else { 2_000 };
            if s.advance(&A, f, 0).2 == Some(false) {
                back = Some(f);
                break;
            }
        }
        assert!(back.is_some_and(|f| f < 200), "back at {back:?}");
    }

    #[test]
    fn a_medium_load_holds_where_it_is() {
        // Between the marks (a mean of 3-4 ms): no flapping either way.
        let mut s = AutoState::new();
        assert_eq!(run(&mut s, 3_500, 500), 0);
        s.worker = true;
        assert_eq!(run(&mut s, 3_500, 500), 500);
    }

    #[test]
    fn a_backlog_goes_to_the_worker_and_holds_it() {
        // A cut whose first passes are cheap (the pass waits on memory) but
        // whose queue is long: the due count alone moves it.
        let mut s = AutoState::new();
        s.us = 500;
        assert_eq!(s.advance(&A, 1, 2_535).2, Some(true), "the cafe's 2,535 due");
        for f in 2..400 {
            s.us = 500;
            assert_eq!(s.advance(&A, f, 2_000).2, None, "still a backlog at {f}");
        }
        assert!(s.worker);
        // Drained: back after the calm frames.
        let mut back = None;
        for f in 400..600 {
            s.us = 500;
            if s.advance(&A, f, 0).2 == Some(false) {
                back = Some(f);
                break;
            }
        }
        assert_eq!(back, Some(489));
    }

    #[test]
    fn frames_with_no_pass_count_as_none() {
        let mut s = AutoState::new();
        s.worker = true;
        s.mean = 20_000.0;
        s.us = 20_000;
        // A long gap with no pass: the mean decays over the frames skipped.
        let (closed, had, _) = s.advance(&A, 64, 0);
        assert_eq!((closed, had), (64, true));
        assert!(s.mean < 3_000.0);
    }
}

/// For the frame line, since the last one: nanoseconds the worker was at
/// work, of them detiling, lists given to submissions, textures published,
/// slots the title had written again, and textures in those lists whose
/// detiling was not done here.
pub(crate) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// One upload list holds at most this much texture memory, or this many
/// milliseconds of work, so that its textures show soon.
const LIST_BYTES: u64 = 48 << 20;
const LIST_MS: u128 = 40;

/// A view to give a host slot once its texture's upload is in the queue:
/// the title's heap, the slot, the record's handle, and the record's key as
/// it was when the upload was recorded.
pub(crate) struct Publish {
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
}

/// Holds a reference to a title heap.
struct HeldHeap(This);
// SAFETY: a reference counted title object, of which only the count and the
// parts behind locks are touched.
unsafe impl Send for HeldHeap {}

impl HeldHeap {
    fn new(heap: &Heap) -> Self {
        let this = std::ptr::from_ref(heap).cast();
        crate::object::add_ref(this);
        HeldHeap(this)
    }

    fn heap(&self) -> &Heap {
        crate::descriptor::heap(self.0)
    }
}

impl Drop for HeldHeap {
    fn drop(&mut self) {
        crate::object::release_boxed::<Heap>(self.0);
    }
}

/// A closed upload list, and what is published when it is submitted.
struct Ready {
    list: HostList,
    publish: Vec<Publish>,
    _heap: HeldHeap,
}
// SAFETY: D3D12 objects are free-threaded; the list is closed and touched
// by nobody until it is taken out.
unsafe impl Send for Ready {}

static READY: Mutex<Vec<Ready>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a pass on the worker's thread records into: one upload list after
/// the other, made when first needed.
pub(crate) struct Batch {
    heap: This,
    list: Option<HostList>,
    publish: Vec<Publish>,
    bytes: u64,
    began: std::time::Instant,
}

impl Batch {
    fn new(heap: &Heap) -> Self {
        Batch {
            heap: std::ptr::from_ref(heap).cast(),
            list: None,
            publish: Vec::new(),
            bytes: 0,
            began: std::time::Instant::now(),
        }
    }

    /// The open upload list.
    pub(crate) fn list(&mut self) -> Option<&HostList> {
        if self.list.is_none() {
            self.list = crate::list::fresh_list();
            self.began = std::time::Instant::now();
        }
        self.list.as_ref()
    }

    /// Slot `index` (its record at `handle`, then with `key`) shows its
    /// texture when the open list is submitted. `bytes` were uploaded.
    pub(crate) fn publish(&mut self, index: u32, handle: u64, key: u64) {
        self.publish.push(Publish { heap: self.heap as usize, index, handle, key });
    }

    /// `bytes` more of texture memory in the open list, which is closed
    /// and handed over when it holds enough.
    pub(crate) fn uploaded(&mut self, bytes: u64) {
        self.bytes += bytes;
        if self.bytes >= LIST_BYTES || self.began.elapsed().as_millis() >= LIST_MS {
            self.flush();
        }
    }

    /// Detiles what the open list uploads, closes it and hands it to the
    /// next submission.
    fn flush(&mut self) {
        self.bytes = 0;
        let publish = std::mem::take(&mut self.publish);
        let Some(list) = self.list.take() else {
            return;
        };
        let started = std::time::Instant::now();
        let left = list.refresh_textures_ahead();
        STATS[1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        STATS[5].fetch_add(left, Relaxed);
        list.close();
        let heap = HeldHeap::new(crate::descriptor::heap(self.heap));
        lock(&READY).push(Ready { list, publish, _heap: heap });
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.flush();
    }
}

/// The upload lists ready now, for the submission about to be made, which
/// runs them ahead of its own lists; their host slots are given their views.
/// Called by the thread that submits.
pub(crate) fn take_ready() -> Vec<HostList> {
    // (Asked without the lock by every submission of a run without it.)
    if JOB.get().is_none() {
        return Vec::new();
    }
    let ready = std::mem::take(&mut *lock(&READY));
    STATS[2].fetch_add(ready.len() as u64, Relaxed);
    ready
        .into_iter()
        .map(|r| {
            for p in &r.publish {
                let Some(host) = crate::descriptor::heap(p.heap as This).host() else {
                    continue;
                };
                let shown = host.publish(p.index, p.handle, p.key);
                STATS[if shown { 3 } else { 4 }].fetch_add(1, Relaxed);
            }
            r.list
        })
        .collect()
}

/// The heap the next pass is over, and what wakes the worker.
struct Job {
    heap: Mutex<Option<HeldHeap>>,
    wake: Condvar,
}

static JOB: OnceLock<Job> = OnceLock::new();
/// Held by whoever runs the pass.
static PASS: Mutex<()> = Mutex::new(());
/// A recording thread waits for [`PASS`].
static URGENT: AtomicBool = AtomicBool::new(false);

/// A pass over `heap` is due (once a frame). False if there is no worker:
/// the caller runs the pass itself.
pub(crate) fn kick(heap: &Heap) -> bool {
    if !on() || (mode() == 2 && !auto_decide(crate::frame::current())) {
        return false;
    }
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        JOB.get_or_init(|| Job { heap: Mutex::new(None), wake: Condvar::new() });
        match std::thread::Builder::new().name("victory-heap".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!("textures picked by index are uploaded by a thread of their own (VICTORY_HEAP_WORKER)");
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread for textures picked by index");
                false
            }
        }
    });
    let Some(job) = JOB.get().filter(|_| started) else {
        return false;
    };
    *lock(&job.heap) = Some(HeldHeap::new(heap));
    job.wake.notify_one();
    true
}

/// Takes the pass from the worker for the caller, which cannot wait for a
/// later submission: what the worker has recorded so far is handed over
/// first, so the caller's list runs behind it.
pub(crate) fn urgent() -> MutexGuard<'static, ()> {
    if let Ok(pass) = PASS.try_lock() {
        return pass;
    }
    URGENT.store(true, Relaxed);
    let pass = lock(&PASS);
    URGENT.store(false, Relaxed);
    pass
}

/// Whether the worker is to stop where it is ([`urgent`]).
pub(crate) fn make_way() -> bool {
    URGENT.load(Relaxed)
}

fn worker() {
    let Some(job) = JOB.get() else {
        return;
    };
    loop {
        let heap = {
            let mut next = lock(&job.heap);
            loop {
                match next.take() {
                    Some(heap) => break heap,
                    None => next = job.wake.wait(next).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        let started = std::time::Instant::now();
        {
            let _pass = lock(&PASS);
            let heap = heap.heap();
            if let Some(host) = heap.host() {
                let mut batch = Batch::new(heap);
                crate::draw::State::heap_textures(crate::draw::Into::Ahead(&mut batch), heap, host);
            }
        }
        STATS[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        spent(started.elapsed().as_micros() as u64);
        // Whoever wants the pass now has it first.
        while make_way() {
            std::thread::yield_now();
        }
    }
}
