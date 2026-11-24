//! Submissions sent ahead of the wait for the card (`VICTORY_LATE_WAIT=1`),
//! landed by a thread of their own as the card finishes them. Ported from
//! fxceless/victory-port (GPL-3.0), whose `VICTORY_LATE_WAIT` +
//! `VICTORY_RELAY` cut the card's idle time behind the submitting thread
//! from ~136 to ~30 ms per frame; rebuilt here on this fork's submission
//! model (per-list sends, `Shadow::pending`, queue timelines).
//!
//! Every submission was prepared, sent, waited for and copied back before
//! the queue's next operation ran, so the card stood idle while we
//! prepared and we stood idle while it ran. With the switch a submission
//! is prepared and sent, and joins the [`LINE`] as a flight; the queue's
//! call returns. The relay thread waits for each flight's fence in turn
//! and lands it: copies back what its shaders wrote, does its
//! bottom-of-pipe writes, lets its lists, descriptor leases and retired
//! objects go. A queue's fence signal while flights are in the air joins
//! the line behind them ([`after_flights`]), so the title is told about
//! work when the card has really run it and its results are back: later
//! than before, never earlier.
//!
//! Whoever could observe a flight's results settles first ([`settle`]:
//! lands everything in the air itself), exactly where that is so:
//!
//! - a synchronous submission (a present, a read-back, a clear or upload
//!   run at once), and a queue's page-mapping update;
//! - a submission with a list still in the air (its prelude is recorded
//!   again, its deferred steps run again);
//! - preparing reads title memory that a flight's shaders may write (a
//!   title buffer copy's source or destination, a fill, a host step that
//!   reads title memory, a texture's memory), or runs code that may write
//!   anywhere;
//! - preparing declares a range shaders write that overlaps one a flight
//!   declared: the copy's bytes before a submission are kept per copy, not
//!   per flight;
//! - a texture's staging buffer a flight still uploads from is refreshed;
//! - more than `VICTORY_LATE_WAIT_LISTS` (128) host lists are in the air
//!   (their dynamic descriptor slots and upload memory are held).
//!
//! Refreshes of copies need nothing: they already leave alone the ranges
//! shaders of a submission not yet copied back may be writing
//! (`Shadow::pending`). What is assumed beyond today, as fxceless does:
//! memory the title rewrites between two of its submissions, without
//! waiting for the first, may be seen by the first's shaders (as on the
//! console, where the card reads title memory when it runs).
//!
//! Locks: the submission lock (`Host::submitted`) is taken before
//! [`LANDER`], never after; landing takes no submission lock and runs no
//! queue work (what it wakes is handed back, to run with no lock held), so
//! a settle never waits for the relay thread to submit.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::{COPY_BACK, FINISHED, HostList, SUBMISSION_US, bury, fail, host, last_notes};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

/// Why a settle happened, for the stats line.
#[derive(Clone, Copy)]
pub(crate) enum Why {
    Sync = 0,
    ListInAir,
    Copy,
    Fill,
    Run,
    Host,
    GpuWrite,
    Texture,
    Mapping,
    Most,
}

const WHYS: [&str; 10] = [
    "sync",
    "list in the air",
    "title copy",
    "fill",
    "run",
    "host step",
    "shader write range",
    "texture",
    "page mapping",
    "most lists",
];

/// A submission sent and not waited for.
pub(crate) struct Flight {
    /// The host fence's value signalled behind it.
    pub(crate) value: u64,
    /// Its number among the submissions started.
    pub(crate) number: u64,
    /// The ranges its shaders may write, to copy back.
    pub(crate) back: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Bottom-of-pipe writes: address, what, bytes.
    pub(crate) writes: Vec<(usize, crate::queue::Written, usize)>,
    pub(crate) lists: Vec<Arc<HostList>>,
    pub(crate) leases: Vec<Arc<crate::descriptor::lease::Lease>>,
    /// Texture staging buffers its lists upload from (by address).
    pub(crate) stagings: Vec<usize>,
}

enum Entry {
    Flight(Flight),
    /// Work done in the line's order (a queue's fence signal).
    After(Box<dyn FnOnce() -> crate::fence::Woken + Send>),
}

#[derive(Default)]
struct Air {
    line: VecDeque<Entry>,
    /// Entries popped and not yet landed (0 or 1: one lander at a time).
    landing: usize,
    /// Title ranges flights' shaders may write: start → ends.
    ranges: BTreeMap<usize, Vec<usize>>,
    /// The same, merged where they meet and in order, for [`touches`].
    merged: Vec<(usize, usize)>,
    /// Staging buffers flights upload from, with counts.
    stagings: BTreeMap<usize, usize>,
    /// Host lists in the air.
    lists: usize,
}

impl Air {
    fn idle(&self) -> bool {
        self.line.is_empty() && self.landing == 0
    }

    /// Makes [`Air::merged`] again from [`Air::ranges`] (after a send or a
    /// landing: a few dozen times a frame).
    fn merge(&mut self) {
        self.merged.clear();
        for (&start, ends) in &self.ranges {
            let Some(&end) = ends.iter().max() else {
                continue;
            };
            match self.merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => self.merged.push((start, end)),
            }
        }
    }

    /// Whether `[at, end)` meets a merged range.
    fn meets(&self, at: usize, end: usize) -> bool {
        // The first merged range ending past `at`.
        let i = self.merged.partition_point(|&(_, e)| e <= at);
        self.merged.get(i).is_some_and(|&(s, _)| s < end)
    }
}

/// Microseconds of settles so far (all threads), for callers that take
/// them out of their own times.
pub(crate) static SETTLED_US: AtomicU64 = AtomicU64::new(0);

static AIR: Mutex<Air> = Mutex::new(Air {
    line: VecDeque::new(),
    landing: 0,
    ranges: BTreeMap::new(),
    merged: Vec::new(),
    stagings: BTreeMap::new(),
    lists: 0,
});
/// Told when something joins the line.
static MOVED: Condvar = Condvar::new();
/// Held while landing: one lander at a time, in the line's order.
static LANDER: Mutex<()> = Mutex::new(());
/// Whether anything is in the air (a cheap look before [`AIR`]).
static FLYING: AtomicU64 = AtomicU64::new(0);

/// Since the last stats line: settles and their microseconds by reason;
/// flights sent; flights landed by the relay thread, its microseconds
/// landing and waiting for the card.
static SETTLES: [[AtomicU64; 2]; 10] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; 10];
static RELAY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn air() -> std::sync::MutexGuard<'static, Air> {
    AIR.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether anything is in the air.
pub(crate) fn flying() -> bool {
    FLYING.load(Ordering::Acquire) > 0
}

/// Whether `[at, at + len)` meets a range a flight's shaders may write.
pub(crate) fn touches(at: usize, len: usize) -> bool {
    if !flying() || len == 0 {
        return false;
    }
    air().meets(at, at.saturating_add(len))
}

/// Whether a flight uploads from the staging buffer at `staging`.
pub(crate) fn staging_in_air(staging: usize) -> bool {
    flying() && air().stagings.contains_key(&staging)
}

/// The most host lists in the air before a settle (`VICTORY_LATE_WAIT_LISTS`).
fn most_lists() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(128)
            .max(1)
    })
}

/// Whether sending `lists` more would hold too many in the air.
pub(crate) fn too_many(lists: usize) -> bool {
    flying() && air().lists + lists > most_lists()
}

/// Puts `flight` in the line (after it was sent).
pub(crate) fn send(flight: Flight) {
    ensure_relay();
    let mut air = air();
    for (_, at, len) in &flight.back {
        air.ranges
            .entry(*at)
            .or_default()
            .push(at.saturating_add(*len));
    }
    air.merge();
    for &s in &flight.stagings {
        *air.stagings.entry(s).or_default() += 1;
    }
    air.lists += flight.lists.len();
    for list in &flight.lists {
        list.flying.fetch_add(1, Ordering::AcqRel);
    }
    air.line.push_back(Entry::Flight(flight));
    FLYING.fetch_add(1, Ordering::AcqRel);
    drop(air);
    MOVED.notify_all();
}

/// Runs `work` now if nothing is in the air, else in the line behind what
/// is (a queue's fence signal: the title is told once the work before it
/// has landed).
pub(crate) fn after_flights(work: Box<dyn FnOnce() -> crate::fence::Woken + Send>) {
    {
        let mut air = air();
        if !air.idle() {
            air.line.push_back(Entry::After(work));
            FLYING.fetch_add(1, Ordering::AcqRel);
            drop(air);
            MOVED.notify_all();
            return;
        }
    }
    work().run();
}

/// Lands everything in the air on this thread; what the landings woke
/// joins `woken`, to run once no lock is held.
pub(crate) fn settle(why: Why, woken: &mut crate::fence::Woken) {
    if !flying() {
        return;
    }
    let started = std::time::Instant::now();
    let _lander = LANDER.lock().unwrap_or_else(|e| e.into_inner());
    while let Some(entry) = pop() {
        land(entry, woken, false);
    }
    let us = started.elapsed().as_micros() as u64;
    SETTLED_US.fetch_add(us, Ordering::Relaxed);
    SETTLES[why as usize][0].fetch_add(1, Ordering::Relaxed);
    SETTLES[why as usize][1].fetch_add(us, Ordering::Relaxed);
    // The submitting thread's wait for the card.
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
}

/// [`settle`] for callers that hold no lock: runs what it woke.
pub(crate) fn settle_now(why: Why) {
    let mut woken = crate::fence::Woken::default();
    settle(why, &mut woken);
    woken.run();
}

/// The line's front entry, marked as landing.
fn pop() -> Option<Entry> {
    let mut air = air();
    let entry = air.line.pop_front()?;
    air.landing += 1;
    Some(entry)
}

/// Lands one entry (with [`LANDER`] held): waits for the card if it is a
/// flight, copies back, writes, lets go.
fn land(entry: Entry, woken: &mut crate::fence::Woken, relay: bool) {
    match entry {
        Entry::After(work) => woken.add(work()),
        Entry::Flight(flight) => land_flight(flight, woken, relay),
    }
    {
        let mut air = air();
        air.landing -= 1;
    }
    FLYING.fetch_sub(1, Ordering::AcqRel);
}

fn land_flight(flight: Flight, woken: &mut crate::fence::Woken, relay: bool) {
    let Some(host) = host() else { return };
    let waiting = std::time::Instant::now();
    wait_for(&host.fence, flight.value);
    let waited = waiting.elapsed();
    // SAFETY: a plain query.
    if unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
        let runs: Vec<&HostList> = flight.lists.iter().map(|l| &**l).collect();
        fail(format_args!(
            "host GPU device removed after a submission sent ahead (VICTORY_LATE_WAIT) of {} lists{}{}",
            runs.len(),
            host.removal_data(&runs),
            last_notes(&runs)
        ));
    }
    let copying = std::time::Instant::now();
    if !flight.back.is_empty() {
        let mut title = vec![0; crate::watch::PAGE];
        for (shadow, address, len) in &flight.back {
            let written = shadow.copy_back(*address, *len, &mut title, woken);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        }
    }
    let copied = copying.elapsed();
    for &(at, what, bytes) in &flight.writes {
        woken.add(what.write(at as *mut u8, bytes));
    }
    FINISHED.fetch_max(flight.number, Ordering::AcqRel);
    bury(flight.number);
    for lease in &flight.leases {
        lease.finish();
    }
    {
        let mut air = air();
        for (_, at, len) in &flight.back {
            let end = at.saturating_add(*len);
            if let Some(ends) = air.ranges.get_mut(at) {
                if let Some(i) = ends.iter().position(|&e| e == end) {
                    ends.swap_remove(i);
                }
                if ends.is_empty() {
                    air.ranges.remove(at);
                }
            }
        }
        for s in &flight.stagings {
            if let Some(n) = air.stagings.get_mut(s) {
                *n -= 1;
                if *n == 0 {
                    air.stagings.remove(s);
                }
            }
        }
        air.lists -= flight.lists.len();
        air.merge();
    }
    for list in flight.lists {
        list.flying.fetch_sub(1, Ordering::AcqRel);
        if let Ok(orphan) = Arc::try_unwrap(list) {
            host.recycle_list(orphan);
        }
    }
    if relay {
        RELAY[0].fetch_add(1, Ordering::Relaxed);
        RELAY[1].fetch_add(copied.as_micros() as u64, Ordering::Relaxed);
        RELAY[2].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    } else {
        COPY_BACK[0].fetch_add(copied.as_micros() as u64, Ordering::Relaxed);
    }
}

/// Blocks until `fence` reaches `value`.
fn wait_for(fence: &ID3D12Fence, value: u64) {
    // SAFETY: plain fence calls; a null event blocks until the value.
    unsafe {
        if fence.GetCompletedValue() >= value {
            return;
        }
        if let Err(e) =
            fence.SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())
        {
            tracing::warn!(error = %e, "a submission sent ahead was not waited for");
        }
    }
}

/// Starts the relay thread once.
fn ensure_relay() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        tracing::info!(
            "submissions are sent to the card without a wait for each; a thread of its own lands them \
             (VICTORY_LATE_WAIT)"
        );
        if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay) {
            fail(format_args!("no thread to land submissions sent ahead (VICTORY_LATE_WAIT): {e}"));
        }
    });
}

/// The relay thread: lands the line's entries as the card finishes them,
/// one at a time, and runs what each woke with no lock held.
fn relay() {
    loop {
        {
            let mut air = air();
            while air.line.is_empty() {
                air = MOVED.wait(air).unwrap_or_else(|e| e.into_inner());
            }
        }
        let mut woken = crate::fence::Woken::default();
        {
            let _lander = LANDER.lock().unwrap_or_else(|e| e.into_inner());
            // A settle may have landed it meanwhile.
            if let Some(entry) = pop() {
                land(entry, &mut woken, true);
            }
        }
        woken.run();
    }
}

/// The stats line since the last call, per frame.
pub(crate) fn stats_line(frames: f64) -> Option<String> {
    let relay: [f64; 4] = std::array::from_fn(|i| RELAY[i].swap(0, Ordering::Relaxed) as f64);
    let settles: Vec<(usize, f64, f64)> = SETTLES
        .iter()
        .enumerate()
        .map(|(i, s)| {
            (
                i,
                s[0].swap(0, Ordering::Relaxed) as f64,
                s[1].swap(0, Ordering::Relaxed) as f64,
            )
        })
        .filter(|s| s.1 > 0.0)
        .collect();
    if relay[0] == 0.0 && settles.is_empty() {
        return None;
    }
    let mut line = format!(
        "late wait per frame: relay landed {:.1} flights ({:.1} ms copying back, {:.1} ms waiting for the card); settles:",
        relay[0] / frames,
        relay[1] / 1e3 / frames,
        relay[2] / 1e3 / frames
    );
    for (why, n, us) in settles {
        line.push_str(&format!(
            " {} {:.1} ({:.1} ms),",
            WHYS[why],
            n / frames,
            us / 1e3 / frames
        ));
    }
    Some(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A range a flight declared is met by ranges over it, not by ranges
    /// beside it; once landed, by none.
    #[test]
    fn ranges_in_the_air_are_met_only_where_they_lie() {
        let _lander = LANDER.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut air = air();
            air.ranges.entry(0x1000).or_default().push(0x2000);
            air.ranges.entry(0x8000).or_default().push(0x9000);
            air.ranges.entry(0x8100).or_default().push(0x8200);
            air.merge();
            assert_eq!(air.merged, vec![(0x1000, 0x2000), (0x8000, 0x9000)]);
        }
        FLYING.fetch_add(1, Ordering::AcqRel);
        assert!(touches(0x1800, 0x10));
        assert!(touches(0x0800, 0x900));
        assert!(touches(0x1fff, 1));
        assert!(!touches(0x2000, 0x100));
        assert!(!touches(0x0f00, 0x100));
        assert!(!touches(0x1800, 0));
        assert!(touches(0x8f00, 0x1000));
        assert!(!touches(0x2000, 0x6000));
        {
            let mut air = air();
            air.ranges.clear();
            air.merge();
        }
        FLYING.fetch_sub(1, Ordering::AcqRel);
        assert!(!touches(0x1800, 0x10));
    }

    /// Work behind nothing in the air runs at once; behind a flight it
    /// waits in the line until the flight has landed.
    #[test]
    fn work_after_flights_waits_for_them() {
        let _lander = LANDER.lock().unwrap_or_else(|e| e.into_inner());
        let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r = ran.clone();
        after_flights(Box::new(move || {
            r.store(true, Ordering::SeqCst);
            crate::fence::Woken::default()
        }));
        assert!(ran.load(Ordering::SeqCst));
        // Something being landed: the work joins the line.
        air().landing += 1;
        let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r = ran.clone();
        after_flights(Box::new(move || {
            r.store(true, Ordering::SeqCst);
            crate::fence::Woken::default()
        }));
        assert!(!ran.load(Ordering::SeqCst));
        air().landing -= 1;
        let entry = pop().expect("the work waits in the line");
        let mut woken = crate::fence::Woken::default();
        land(entry, &mut woken, false);
        assert!(ran.load(Ordering::SeqCst));
        assert!(!flying());
    }
}
