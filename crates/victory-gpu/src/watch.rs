//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! Writes into physical pages through another view are seen too: the
//! runtime tells us the views of the pages it wrote itself ([`writing`],
//! xmem's `write_physical` and DirectStorage's page destinations), and a
//! write by the title through any view of a guarded page faults like one
//! at the guarded address (the guard makes every view of the page
//! read-only, [`open`] gives them all back; not a page of more than
//! [`MANY_VIEWS`] views). A
//! system call writing into a guarded block fails (none is known to).
//!
//! With `VICTORY_LIGHT_REFRESH` a block that is read-only by our hand,
//! unwritten since, and whose earlier writes are all in the journal has a
//! bit ([`PUBLISHED`]): a range whose blocks all have theirs is answered
//! from the journal alone, with no lock of the guards and no kernel call
//! ([`light`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Kernel askings that reset written pages, all kinds counted.
    resets: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// With `VICTORY_DIRTY_4K` ([`dirty4k`]): page number → the asking of `written` for it, the asking before that
    /// which had found it written (0: never), and the 4 KiB kernel pages of it that asking found written (bit k: bytes
    /// `k * 4096..(k + 1) * 4096` of the page). Only where the kernel's write watch answered: a page noted written
    /// any other way (the guards, our own writes) has no entry, and counts as written whole.
    sub: BTreeMap<usize, (u64, u64, u16)>,
    /// `written` once more, as tables, for the runs of pages a reader has asked about with `VICTORY_JOURNAL_TABLES`
    /// ([`journal_tables`]): the number of a run of [`FLAT_LEAF`] pages → for each page of the run the asking that
    /// last found it written (0: never). A run's table is made from `written` the first time a reader wants it
    /// ([`table`]) and kept in step by every note from then on ([`note`]): a table that is there says what `written`
    /// says, whoever noted.
    flat: BTreeMap<usize, Box<[u64; FLAT_LEAF]>>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    asked: 0,
    resets: 0,
    written: BTreeMap::new(),
    sub: BTreeMap::new(),
    flat: BTreeMap::new(),
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    // View memory the guards hold is left to `writes`, which answers it
    // from the guards ([`known_view`]): the kernel's write watch can only
    // fail there. Asked here with the others, a run holding such a range
    // failed, was asked again by halves down to single ranges, failing
    // each time, and the range then went to `writes` all the same (after
    // triippywhale d0581a55). `VICTORY_VIEW_ASK=1` asks as before.
    #[cfg(feature = "diagnostics")]
    let all = pieces.len();
    pieces.retain(|&(first, _)| !known_view(first * PAGE));
    #[cfg(feature = "diagnostics")]
    AHEAD_VIEWS.fetch_add((all - pieces.len()) as u64, std::sync::atomic::Ordering::Relaxed);
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k]);
        i = k;
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// Since the last frame line: ranges of view memory the guards hold that a
/// submission's askings ahead ([`ask_ahead`], [`ask_once`]) left out. Each
/// was a kernel asking that failed, or several, before.
#[cfg(feature = "diagnostics")]
pub(crate) static AHEAD_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    // The light refresh: a few of the holes known by their bits are asked
    // of Windows again, a submission at a time ([`look_at_holes`]).
    if light_kept() {
        look_at_holes(HOLES_A_LOOK);
    }
    ask_once_end();
    ask_ahead(ranges);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        // View memory the guards hold is not asked about: the asking can
        // only fail there, one failed kernel call for each such copy at
        // every submission, and `writes` answers it from the guards
        // (after triippywhale cc368c7c).
        if known_view(start) {
            #[cfg(feature = "diagnostics")]
            AHEAD_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) && ask_kernel(j, first, last) {
            j.ahead.push((first, last));
        }
    }
    j.kept = !j.ahead.is_empty();
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.kept || len == 0 {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    // The asking that stands moves with it: `asked` and `writes` give it as
    // "now", and a page noted written after "now" stays stale for every
    // copy that takes it (copied at `now`, written at `now + 1`): copied
    // again at every refresh, and a reason to settle flights
    // (fxceless/victory-fork#410).
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        note(&mut j, page, now);
        j.sub.remove(&page);
    }
}

/// Asks the kernel, always (not the journal), for the written kernel pages
/// of `[start, end)` (whole 64 KiB pages) and resets them; notes their
/// pages in the journal under a new asking. Returns that asking and the
/// addresses of the written 4 KiB pages, or `None` if the memory is not
/// write-watched. For [`crate::shadow`]'s write-back without the echo
/// (`VICTORY_ECHO_SKIP`): one asking just before our write, one just after.
pub(crate) fn ask_fine(start: usize, end: usize) -> Option<(u64, u64, Vec<usize>)> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if first >= last {
        return None;
    }
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    j.resets += 1;
    if failed {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Watches, 1);
    j.asked += 1;
    let now = j.asked;
    let found: Vec<usize> = j.found[..count].to_vec();
    for &at in &found {
        note(j, at / PAGE, now);
    }
    Some((now, j.resets, found))
}

/// The asking that last found page `page` written (0: never).
pub(crate) fn last_write(page: usize) -> u64 {
    JOURNAL.lock().unwrap_or_else(|e| e.into_inner()).written.get(&page).copied().unwrap_or(0)
}

/// We wrote the 64 KiB page numbered `page` of title memory through a
/// view of our own (`crate::inplace::write_own`): no guard was opened and
/// no kernel write-watch bit set, so the journal is told here. The page,
/// and the same physical page at its other title addresses (`others`,
/// page numbers), count as written at a new asking, which every host copy
/// that holds them takes at its next refresh. Returns the asking that had
/// last found `page` written (0: never) and the new one, for the copy
/// that wrote to note itself current.
pub(crate) fn wrote_own(page: usize, others: &[usize]) -> (u64, u64) {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    j.asked += 1;
    let now = j.asked;
    // As in [`wrote`]: an asking that stands for a submission, or for a
    // flush, moves with it, or a copy taking the page at the standing
    // asking would find it written "later" at every refresh.
    if j.kept || !j.ahead.is_empty() {
        j.ahead_asked = now;
    }
    let before = note(j, page, now).unwrap_or(0);
    j.sub.remove(&page);
    for &other in others {
        if other != page {
            note(j, other, now);
            j.sub.remove(&other);
        }
    }
    (before, now)
}

/// The asking that last found the 64 KiB page numbered `page` written (0:
/// never). Read only, for `crate::backreads`.
#[cfg(feature = "diagnostics")]
pub(crate) fn stamp(page: usize) -> u64 {
    JOURNAL.lock().unwrap_or_else(|e| e.into_inner()).written.get(&page).copied().unwrap_or(0)
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    j.resets += 1;
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    for k in 0..count {
        let at = j.found[k];
        note_kernel(j, at, now);
    }
    true
}

/// Notes in the journal that the kernel's asking `now` found the 4 KiB page at `at` written: its 64 KiB page as
/// written at `now`, and with [`pieces_kept`] which of its 4 KiB pages the asking found ([`Journal::sub`]).
fn note_kernel(j: &mut Journal, at: usize, now: u64) {
    let page = at / PAGE;
    let before = note(j, page, now).unwrap_or(0);
    if !pieces_kept() {
        return;
    }
    let bit = 1u16 << ((at % PAGE) / KERNEL_PAGE);
    if before == now {
        // Found again in the same asking: one more 4 KiB page of it. A page this asking already noted whole (our
        // own writes under a standing asking) stays whole: it has no entry.
        if let Some(entry) = j.sub.get_mut(&page)
            && entry.0 == now
        {
            entry.2 |= bit;
        }
    } else {
        j.sub.insert(page, (now, before, bit));
    }
}

/// Whether refreshes of write-watched memory copy only the 4 KiB pages written (`VICTORY_DIRTY_4K=1`; off by
/// default; `alt`: twenty seconds with, twenty without, in turn, each change said in the log).
///
/// The journal and the copies keep 64 KiB pages ([`PAGE`]): a page the kernel found written was copied whole, though
/// the kernel names the 4 KiB pages written. With the switch the journal also keeps, for a page the kernel's write
/// watch answered, which 4 KiB pages its last asking found and the asking before that which found the page written
/// ([`subpages`]). A copy that took the page at or after that earlier asking holds every other 4 KiB page as it is now:
/// a write to one of them after that asking would have been found by an asking between (the kernel's bits are reset
/// only by an asking, and every asking's finds go in the journal), and that asking would be the earlier one. So it
/// copies only the pieces found. Pages noted written another way (the guards of view memory, our own writes, the
/// title's copies at submission) have no entry and are copied whole, as before; so does a copy that took the page
/// before the earlier asking, or never.
pub(crate) fn dirty4k() -> bool {
    match dirty4k_mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "refreshes of write-watched memory copy only the 4 KiB pages written from now (VICTORY_DIRTY_4K=alt): {}",
                    if on { "ON" } else { "off, whole 64 KiB pages as usual" }
                );
            }
            on
        }
    }
}

/// `VICTORY_DIRTY_4K`: 0 off, 1 on, 2 in turn.
fn dirty4k_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_DIRTY_4K").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    })
}

/// Whether the journal keeps the 4 KiB pages found ([`Journal::sub`]): with the switch on, and in both phases of
/// `alt` (the phase without counts what it would have saved).
pub(crate) fn dirty4k_kept() -> bool {
    dirty4k_mode() != 0
}

/// Whether the look for the title's bytes under flights' shader writes (`Shadow::merge_under_writes`) reads and
/// compares only the 4 KiB pages the kernel found written (`VICTORY_MERGE_PIECES=1`; off by default).
///
/// That look read every stale 64 KiB page whole and compared it byte by byte with what the copy held: 250 to 330
/// pages a frame (about 19 MB) for the 3 to 6 MB the title changed, 7.4 ms of the submitting thread a frame (pf32,
/// c32, the cell). With the switch it asks the journal which 4 KiB pages hold everything written since the copy took
/// the page ([`written_pieces`]) and looks at those alone. The record is [`Journal::sub`], the one `VICTORY_DIRTY_4K`
/// keeps for the refreshes, read by the same rule; the journal keeps it with either switch ([`pieces_kept`]).
///
/// `VICTORY_MERGE_PIECES=check` ([`merge_pieces_check`]) changes nothing the card reads: the journal keeps the record
/// and this is true, but the look stays whole and only holds what it finds against the record.
pub(crate) fn merge_pieces() -> bool {
    merge_pieces_mode() != 0
}

/// `VICTORY_MERGE_PIECES=check`: the look reads every stale page whole, as without the switch, and holds each run of
/// bytes it finds changed against the 4 KiB pages [`written_pieces`] names for the page. A run outside them that the
/// kernel does not hold as written since its last asking ([`written_since`]) is a write the switch would have left
/// behind: counted and said (`Shadow::merge_under_writes`). For a run of the title before `=1` is trusted.
pub(crate) fn merge_pieces_check() -> bool {
    merge_pieces_mode() == 2
}

/// `VICTORY_MERGE_PIECES`: 0 off, 1 on, 2 check.
fn merge_pieces_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_MERGE_PIECES.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_MERGE_PIECES").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        match mode {
            1 => tracing::info!("the look for title bytes under flights' shader writes reads only the 4 KiB pages written (VICTORY_MERGE_PIECES=1)"),
            2 => tracing::info!(
                "the look for title bytes under flights' shader writes stays whole and checks that what changed lies in the 4 KiB pages \
                 the journal names (VICTORY_MERGE_PIECES=check)"
            ),
            _ => {}
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_MERGE_PIECES` (0 off, 1 on, 2 check), for its thread only.
    pub(crate) static TEST_MERGE_PIECES: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Whether the kernel's write watch holds the 4 KiB page at `at` as written since its bits were last asked for and
/// reset (asked without resetting them). `None`: the memory is not write-watched. For [`merge_pieces_check`]: a
/// byte that changed after the look's own asking is the next asking's to find, not one the record missed.
pub(crate) fn written_since(at: usize) -> Option<bool> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let (mut found, mut count, mut granularity) = ([0usize; 1], 1usize, 0u32);
    // SAFETY: the answer buffer holds `count` entries; nothing is reset.
    let failed = unsafe {
        GetWriteWatch(0, (at / KERNEL_PAGE * KERNEL_PAGE) as *const _, KERNEL_PAGE, found.as_mut_ptr().cast(), &mut count, &mut granularity)
    } != 0;
    (!failed).then_some(count > 0)
}

/// The pages one table of [`Journal::flat`] holds: 256 (16 MiB of title memory, 2 KiB a table).
const FLAT_BITS: usize = 8;
const FLAT_LEAF: usize = 1 << FLAT_BITS;

/// Notes page `page` written at asking `now`; every note of the journal goes through here. `written`, and the
/// page's table if it has one ([`Journal::flat`]). Returns the asking that had last found the page written.
fn note(j: &mut Journal, page: usize, now: u64) -> Option<u64> {
    if let Some(table) = j.flat.get_mut(&(page >> FLAT_BITS)) {
        table[page & (FLAT_LEAF - 1)] = now;
    }
    j.written.insert(page, now)
}

/// The table of the run of pages numbered `index` ([`Journal::flat`]), made from `written` if it is not there yet.
fn table(j: &mut Journal, index: usize) -> &[u64; FLAT_LEAF] {
    let Journal { flat, written, .. } = j;
    flat.entry(index).or_insert_with(|| {
        let mut made = Box::new([0u64; FLAT_LEAF]);
        let first = index << FLAT_BITS;
        for (&page, &write) in written.range(first..first + FLAT_LEAF) {
            made[page - first] = write;
        }
        made
    })
}

/// The journal's last writes of the pages `[first, last)` from its tables, a table's part at a time: `f(page,
/// writes)` with the askings of the pages from `page` on (0: never written), until `f` says false (then false).
fn tables_in(j: &mut Journal, first: usize, last: usize, mut f: impl FnMut(usize, &[u64]) -> bool) -> bool {
    let mut page = first;
    while page < last {
        let index = page >> FLAT_BITS;
        let end = last.min((index + 1) << FLAT_BITS);
        let run = table(j, index);
        if !f(page, &run[page & (FLAT_LEAF - 1)..=(end - 1) & (FLAT_LEAF - 1)]) {
            return false;
        }
        page = end;
    }
    true
}

/// Whether refreshes read the journal from its tables (`VICTORY_JOURNAL_TABLES=1`; off by default).
///
/// A refresh asks the journal twice: whether anything in its range was written that its copy does not hold
/// ([`nothing_new`]), and if so which pages ([`writes`]). Both walked `written`, a tree with every page of the range
/// that was ever written, and the second copied all of them into a list for the refresh to go through: with the
/// title's large buffers refreshed range by range that is about 5 GB of ranges a frame, 77,000 tree entries walked
/// and listed for the 1,300 pages that changed (pf35, the cell: 4.7 ms of the submitting thread a frame beside the
/// kernel's and the guards' own time). With the switch the same askings are also kept in tables ([`Journal::flat`]),
/// read 256 pages at a stretch beside the copy's own notes: the first question is one pass over two arrays, and the
/// second gives the refresh only the pages it has to hear of ([`newer`]), its asking made apart ([`asking`]).
///
/// `VICTORY_JOURNAL_TABLES=check` ([`journal_tables_check`]) changes nothing a refresh does: the tables are kept and
/// asked, every answer is held against the tree's under the same lock, and the tree's is the one used.
pub(crate) fn journal_tables() -> bool {
    journal_tables_mode() != 0
}

/// `VICTORY_JOURNAL_TABLES=check`: refreshes go by the tree, as without the switch, and each answer of the tables is
/// held against it: the "nothing new?" answer, the list a refresh would be given, and for every page of the range
/// whether the copy would take it. Differences are counted and the first few said ([`tables_differ`]). For a run
/// of the title before `=1` is trusted.
pub(crate) fn journal_tables_check() -> bool {
    journal_tables_mode() == 2
}

/// `VICTORY_JOURNAL_TABLES`: 0 off, 1 on, 2 check.
fn journal_tables_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_JOURNAL_TABLES.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_JOURNAL_TABLES").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        match mode {
            1 => tracing::info!("refreshes read the journal of written pages from its tables (VICTORY_JOURNAL_TABLES=1)"),
            2 => tracing::info!(
                "refreshes go by the journal's tree and hold its tables' answers against it (VICTORY_JOURNAL_TABLES=check)"
            ),
            _ => {}
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_JOURNAL_TABLES` (0 off, 1 on, 2 check), for its thread only.
    pub(crate) static TEST_JOURNAL_TABLES: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// With `VICTORY_JOURNAL_TABLES`, since the last frame-rate line: "nothing new?" questions asked of the tables,
/// lists given by [`newer`], and their entries. With `=check`, since the start: "nothing new?" answers that
/// differed from the tree's, pages a copy would have taken by one answer and not by the other, and lists that
/// differed from the tree's.
pub(crate) static JOURNAL_TABLES: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// `VICTORY_JOURNAL_TABLES=check`: an answer of the tables for the pages `[first, last)` was not the tree's
/// (`which`: its count in [`JOURNAL_TABLES`]). Counted, and the first few said.
fn tables_differ(which: usize, first: usize, last: usize) {
    let n = JOURNAL_TABLES[which].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(
            "VICTORY_JOURNAL_TABLES=check: the tables' answer for title memory {:#x}..{:#x} is not the tree's ({}; {n} such so far)",
            first * PAGE,
            last * PAGE,
            ["", "", "", "the answer to \"nothing new?\"", "a page the copy would take by one and not by the other", "the list of pages to hear of"][which]
        );
    }
}

/// With [`journal_tables`]: of the journal's last writes of `[start, end)`, the ones a copy has to hear of, as
/// `(page, asking)` in page order. `copied` is the copy's note of when it took each page, from page `base` on
/// (as for [`nothing_new`]). Left out: a page the copy took at or after its last write, and a page it never took
/// (that one is taken whatever the journal says; kept with `VICTORY_REFRESH_PARTS`, whose notes of parts are held
/// against the page's last write). A page whose note has the echo mark keeps its entry. So
/// `crate::shadow::page_stale` says the same of every page with this list as with [`writes`]' whole one, a missing
/// entry counting as "never written" there.
///
/// Read after the refresh's [`asking`], under the copy's lock and then the journal's ([`nothing_new`]'s order). An
/// asking that came between the two may show here already: such a page is taken now and, noted at the refresh's own
/// asking, once more at the next refresh.
pub(crate) fn newer(start: usize, end: usize, base: usize, copied: &[u64]) -> Vec<(usize, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let taken = |page: usize| page.checked_sub(base).and_then(|at| copied.get(at)).copied();
    // (With `VICTORY_REFRESH_PARTS` a page never taken whole is named too: what the copy holds of it is held
    // against this write. `crate::shadow::page_stale` says the same of the page either way.)
    let parts = crate::shadow::refresh_parts_kept();
    let hear = |page: usize, write: u64| match taken(page) {
        // (Outside the copy's notes: nothing known, the entry is given.)
        None => true,
        Some(at) => at & crate::shadow::ECHO_BIT != 0 || (at != 0 && write > at) || (at == 0 && parts),
    };
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = Vec::new();
    tables_in(&mut j, first, last, |page, writes| {
        for (k, &write) in writes.iter().enumerate() {
            if write != 0 && hear(page + k, write) {
                list.push((page + k, write));
            }
        }
        true
    });
    JOURNAL_TABLES[1].fetch_add(1, Relaxed);
    JOURNAL_TABLES[2].fetch_add(list.len() as u64, Relaxed);
    if journal_tables_check() {
        // The tree's whole list, as `writes` gives it, at this same moment: the entries to hear of must be the
        // list's, and every page must be taken or left by both.
        let whole: Vec<(usize, u64)> = j.written.range(first..last).map(|(&p, &w)| (p, w)).collect();
        if !whole.iter().copied().filter(|&(p, w)| hear(p, w)).eq(list.iter().copied()) {
            tables_differ(5, first, last);
        }
        let write_in = |from: &[(usize, u64)], page: usize| from.binary_search_by_key(&page, |&(p, _)| p).map_or(0, |i| from[i].1);
        for page in first..last {
            if let Some(at) = taken(page)
                && crate::shadow::page_stale(at, write_in(&whole, page)) != crate::shadow::page_stale(at, write_in(&list, page))
            {
                tables_differ(4, page, page + 1);
            }
        }
    }
    list
}

/// With the frame-rate lines: what the journal's tables answered per frame over `frames`, and what `=check` found.
pub(crate) fn journal_tables_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !journal_tables() {
        return;
    }
    let [asked, lists, entries] = [0, 1, 2].map(|i| JOURNAL_TABLES[i].swap(0, Relaxed) as f64 / frames);
    let [answers, pages, differing] = [3, 4, 5].map(|i| JOURNAL_TABLES[i].load(Relaxed));
    let tables = JOURNAL.lock().unwrap_or_else(|e| e.into_inner()).flat.len();
    if journal_tables_check() {
        tracing::info!(
            "the journal's tables held against its tree per frame (VICTORY_JOURNAL_TABLES=check): {asked:.0} \"nothing new?\" \
             questions, {lists:.0} lists of {entries:.0} entries in all; differences since the start (each must be 0): {answers} \
             answers, {pages} pages taken by one and not the other, {differing} lists; {tables} tables ({:.1} MB)",
            tables as f64 * (FLAT_LEAF * 8) as f64 / 1e6
        );
    } else {
        tracing::info!(
            "refreshes by the journal's tables per frame (VICTORY_JOURNAL_TABLES=1): {asked:.0} \"nothing new?\" questions, \
             {lists:.0} lists of {entries:.0} entries in all (the tree gave every written page of the range); {tables} tables \
             ({:.1} MB)",
            tables as f64 * (FLAT_LEAF * 8) as f64 / 1e6
        );
    }
}

/// Whether the journal keeps the 4 KiB pages its kernel askings find ([`Journal::sub`]): for the refreshes
/// ([`dirty4k_kept`]) or for the merge under flights' writes ([`merge_pieces`]).
fn pieces_kept() -> bool {
    dirty4k_kept() || merge_pieces()
}

/// With [`merge_pieces`]: the 4 KiB pages of the 64 KiB page numbered `page` that hold everything written to it since
/// a host copy took it at asking `taken` (bit k: bytes `k * 4096..(k + 1) * 4096` of the page), if the journal can
/// say so. It can when the page's last asking was the kernel's write watch ([`Journal::sub`] holds that asking's
/// entry) and the asking before it that found the page written came no later than the copy's taking: a write after
/// the taking was then found by that last asking (an asking between the two would be "the asking before"), and the
/// other 4 KiB pages are as the copy took them ([`dirty4k`]'s rule, for one page). `None`: the whole page counts
/// (written another way, taken before the earlier asking or never, or not written since the taking).
pub(crate) fn written_pieces(page: usize, taken: u64) -> Option<u16> {
    if !merge_pieces() || taken == 0 {
        return None;
    }
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let &(asked, before, bits) = j.sub.get(&page)?;
    let last = *j.written.get(&page)?;
    (asked == last && before <= taken && taken < asked && bits != 0).then_some(bits)
}

/// With [`dirty4k_kept`]: the entries of [`Journal::sub`] for the pages of `[start, end)`, in page order, as `(page,
/// asking, the asking before, 4 KiB pages found)`. Empty without the switch. Read once the refresh's asking is done;
/// an entry whose asking is not the one the refresh was given for its page (a later asking came between) is not used.
pub(crate) fn subpages(start: usize, end: usize) -> Vec<(usize, u64, u64, u16)> {
    if !dirty4k_kept() || start >= end {
        return Vec::new();
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    j.sub.range(first..last).map(|(&p, &(asked, before, bits))| (p, asked, before, bits)).collect()
}

/// Since the start, with `VICTORY_DIRTY_4K`: stale pages a refresh could narrow to their 4 KiB pages, the 4 KiB pages
/// of them, those narrowed in fact (the switch on), and stale pages copied whole (no entry, or taken too long ago).
pub(crate) static DIRTY4K: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Counts a stale page of a refresh ([`DIRTY4K`]): `found`, its 4 KiB pages if it could be narrowed; `narrowed`,
/// whether it was. Says the counts at each power of two of the pages that could be.
pub(crate) fn dirty4k_count(found: Option<u16>, narrowed: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(bits) = found else {
        DIRTY4K[3].fetch_add(1, Relaxed);
        return;
    };
    DIRTY4K[1].fetch_add(u64::from(bits.count_ones()), Relaxed);
    DIRTY4K[2].fetch_add(u64::from(narrowed), Relaxed);
    let n = DIRTY4K[0].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let pieces = DIRTY4K[1].load(Relaxed);
        tracing::info!(
            "stale 64 KiB pages of write-watched memory (VICTORY_DIRTY_4K), since the start: {n} could be copied as their {pieces} written 4 KiB pages ({:.1} MB instead of {:.1} MB), {} were; {} copied whole (written another way, or taken too long ago)",
            pieces as f64 * 4096.0 / 1e6,
            n as f64 * 65536.0 / 1e6,
            DIRTY4K[2].load(Relaxed),
            DIRTY4K[3].load(Relaxed)
        );
    }
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    j.ahead
        .iter()
        .any(|&(a, b)| a <= first && last <= b)
        .then(|| (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_as(start, end, guarded, light_for(guarded))
}

/// [`writes`] without its list: the asking alone, with whatever it had to ask of the kernel or the guards noted in
/// the journal. For a refresh that then reads only what its copy has to hear of ([`newer`],
/// `VICTORY_JOURNAL_TABLES`).
pub(crate) fn asking(start: usize, end: usize, guarded: bool) -> Option<u64> {
    let light = light_for(guarded);
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    asking_in(&mut j, first, last, guarded, light)
}

/// How an asking of [`writes`] or [`asking`] takes the light refresh ([`writes_as`]'s `light`); `guarded`: the
/// asking allows for view memory.
fn light_for(guarded: bool) -> u8 {
    // The light refresh: its bits kept, and asked or not, as the switch
    // says now.
    let light = if light_kept() { 1 + u8::from(light()) } else { 0 };
    // Always on: the counts every 65,536 askings that allow for view
    // memory (in turn they are said at each change).
    if guarded && light_mode() == 1 {
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if (CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1).is_multiple_of(65_536) {
            let [bits, locked, filled] = light_asks();
            tracing::info!(
                "refreshes of host copies go the light way (VICTORY_LIGHT_REFRESH=1): of the last 65536 askings that allowed for view memory {bits} were answered by the bits of their blocks and {locked} took the guards' lock (the others were of memory the kernel watches); {filled} holes found filled with nobody telling"
            );
        }
    }
    light
}

/// [`writes`] with the light refresh as `light` says ([`light`]): 0, as
/// without the switch, no bit is set or asked; 1, the blocks the asking
/// leaves clean get their bits and none is asked (the phase of `alt`
/// without); 2, a range whose blocks all have their bit is answered from
/// the journal.
fn writes_as(start: usize, end: usize, guarded: bool, light: u8) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    let now = asking_in(j, first, last, guarded, light)?;
    Some((now, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

/// [`writes_as`]'s asking, under the journal's lock: the number of the asking that stands for the pages `[first,
/// last)`, with whatever had to be asked of the kernel or the guards noted in the journal first. `None` as there.
fn asking_in(j: &mut Journal, first: usize, last: usize, guarded: bool, light: u8) -> Option<u64> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    // Asked ahead with the submission's other ranges: the journal has it.
    if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        return Some(j.ahead_asked);
    }
    // The light refresh: every block of the range is read-only by our hand
    // and unwritten since an asking noted it, or a hole noted for good
    // ([`PUBLISHED`]). The guards would find nothing written and this
    // asking would note nothing: its number and the journal as it is are
    // the answer, with the guards' lock not taken and no kernel call.
    if guarded && light == 2 && published(j, first * PAGE, last * PAGE) {
        LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        j.asked += 1;
        return Some(j.asked);
    }
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // View memory the guards already hold cannot be write-watched: the
    // kernel asking would only fail. Copies of it are flushed many times a
    // frame, each time paying that failed call before the guards answer.
    let known_view = guarded && known_view(first * PAGE);
    // SAFETY: the answer buffer holds `count` entries.
    let failed = known_view
        || unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                j.found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        if known_view {
            crate::copystat::C::WatchKnownView
        } else {
            crate::copystat::C::WatchFailed
        },
        failed as u64,
    );
    j.resets += 1;
    #[cfg(feature = "diagnostics")]
    if failed && !known_view && guarded {
        failed_asking(first * PAGE, last * PAGE);
    }
    let guarded = if failed {
        count = 0;
        if !guarded {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let guarding = std::time::Instant::now();
        let written = guard(first * PAGE, last * PAGE);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
        written?
    } else {
        Vec::new()
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
        // What one failed asking costs, against one the guards answer
        // without the kernel (fps41 round 7: the cost of `VICTORY_VIEW_KNOWN`'s
        // case was known only from runs 222/225).
        if failed {
            add(
                if known_view { C::WatchKnownUs } else { C::WatchFailedUs },
                started.elapsed().as_micros() as u64,
            );
        }
    }
    j.asked += 1;
    let now = j.asked;
    let pages: Vec<usize> = j.found[..count].iter().map(|&at| at / PAGE).chain(guarded).collect();
    // The kernel's finds with their 4 KiB pages; the guards' as whole pages.
    for k in 0..count {
        let at = j.found[k];
        note_kernel(j, at, now);
    }
    for &page in &pages[count..] {
        note(j, page, now);
        j.sub.remove(&page);
    }
    // The light refresh: the guards were asked, and what they found is
    // noted. The blocks they made clean are known by their bits from now
    // on (the journal's lock is still held: no other asking came between).
    if failed && light != 0 {
        LIGHT_ASKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        publish(j, &pages, first * PAGE, last * PAGE, told());
    }
    Some(now)
}

/// Diagnostics: one in 2,048 of the askings the kernel's write watch
/// refused for memory the guards did not know (some 200 a frame in the
/// first rooms, each followed by a question to Windows about the memory):
/// what the memory is and what the guards hold of its first block.
#[cfg(feature = "diagnostics")]
fn failed_asking(start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(2048) {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(start as *const _, &mut info, size_of_val(&info)) };
    let (protected, clean, absent, viewed, aliased) = {
        let g = guards();
        let b = start / BLOCK;
        (g.protected.contains(&b), g.clean.contains(&b), g.absent.contains(&b), g.viewed.contains(&b), g.aliased.contains(&b))
    };
    tracing::info!(
        "a failed write-watch asking (one in 2048): {start:#x}+{:#x}; Windows says (answered {n}): base {:#x} region {:#x} state {:#x} type {:#x} protect {:#x} allocation protect {:#x}; \
         the guards of its first block: protected {protected} clean {clean} absent {absent} viewed {viewed} aliased {aliased}; is a view: {}",
        end - start,
        info.BaseAddress as usize,
        info.RegionSize,
        info.State,
        info.Type,
        info.Protect,
        info.AllocationProtect,
        is_view(start, end)
    );
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (page, write) in pages {
            if seen.get(&page).is_some_and(|&last| last >= write) {
                continue;
            }
            let (start, end) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            if start >= end {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            match ranges.last_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ => ranges.push((start, end)),
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the block holding `start` is view memory the guards already
/// hold (read-only by our hand, or noted absent): asking the kernel's write
/// watch about it can only fail. `VICTORY_VIEW_ASK=1` (or
/// `VICTORY_GUARD_ASK=1`) asks the kernel anyway, as before.
fn known_view(start: usize) -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ask = *ASK.get_or_init(|| {
        ["VICTORY_VIEW_ASK", "VICTORY_GUARD_ASK"]
            .iter()
            .any(|n| std::env::var_os(n).is_some_and(|v| v == "1"))
    });
    if ask {
        return false;
    }
    let first = start / BLOCK;
    // The light refresh: a block known by its bit is read-only by our hand
    // or a hole the guards noted, which is what they are asked below.
    if light() && PUBLISHED.all(first, first + 1) {
        return true;
    }
    let g = guards();
    g.protected.contains(&first) || g.absent.contains(&first) || (view_known() && g.viewed.contains(&first))
}

/// [`Guards::clean`]: the set of blocks, and with `VICTORY_GUARD_OPEN` a bit a block beside it ([`CLEAN_BITS`]).
/// Every change of the set goes through here, so no place that changes it can leave the bits behind (a way of
/// changing it that is not here does not compile).
struct Clean(BTreeSet<usize>);

impl Clean {
    fn contains(&self, block: &usize) -> bool {
        self.0.contains(block)
    }

    fn range(&self, blocks: std::ops::Range<usize>) -> std::collections::btree_set::Range<'_, usize> {
        self.0.range(blocks)
    }

    fn insert(&mut self, block: usize) {
        self.0.insert(block);
        if guard_open_kept() {
            CLEAN_BITS.set(block);
        }
    }

    fn extend(&mut self, blocks: std::ops::Range<usize>) {
        if guard_open_kept() {
            for block in blocks.clone() {
                CLEAN_BITS.set(block);
            }
        }
        self.0.extend(blocks);
    }

    /// (Also from the write fault's handler: nothing here allocates.)
    fn remove(&mut self, block: &usize) {
        self.0.remove(block);
        if guard_open_kept() {
            CLEAN_BITS.clear(*block);
        }
    }
}

/// With [`guard_open_kept`]: a bit for every block of [`Guards::clean`], set and cleared with the set under the
/// guards' lock ([`Clean`]) and read under it, for an asking of the guards to find the blocks of its range that
/// are NOT clean without walking the ones that are ([`guard_at`]).
static CLEAN_BITS: Bits = Bits::new();

/// `VICTORY_GUARD_OPEN=1` (off by default): an asking of the guards walks only the blocks of its range that are
/// not clean.
///
/// An asking about view memory that the bits of the light refresh cannot answer goes to the guards, which have
/// work for the blocks written since they were last made read-only and for no others. To find them, the walk
/// read every clean block of the range off the set into a list and then went over every block of the range: for
/// the title's 174 MB heap, asked about some fifty times a frame over a thousand blocks each, that is most of
/// the 2.1 ms a frame the guards spend outside the kernel (skp, the cell: 4.39 ms in `guard_at`, 2.29 of it
/// `VirtualProtect`). With the switch a bit a block says which are clean ([`CLEAN_BITS`]), and the walk goes from
/// one block that is not to the next, 64 blocks a look. What it does at each such block, and where a run of
/// blocks to make read-only ends, is the same code as before.
///
/// `VICTORY_GUARD_OPEN=check`: the bits are kept and every asking walks as without the switch; the blocks the
/// bits name are held against the ones the set gives, and an asking where the two lists differ is counted and
/// said ([`GUARD_OPEN`]). For a run of the title before `=1` is trusted.
///
/// 0 off, 1 on, 2 check. Read first where the write fault's handler is registered ([`install`]): reading the
/// environment allocates, and the handler asks this.
fn guard_open_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_GUARD_OPEN.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_GUARD_OPEN").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        match mode {
            1 => tracing::info!("an asking of the guards walks only the blocks of its range that are not clean (VICTORY_GUARD_OPEN=1)"),
            2 => tracing::info!(
                "an asking of the guards walks its range as ever, and the blocks its bits name as not clean are held \
                 against the set's (VICTORY_GUARD_OPEN=check)"
            ),
            _ => {}
        }
        mode
    })
}

/// Whether the bits are kept at all (`VICTORY_GUARD_OPEN=1` or `=check`).
fn guard_open_kept() -> bool {
    guard_open_mode() != 0
}

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_GUARD_OPEN` (0 off, 1 on, 2 check), for its thread only. The bits are kept
    /// only for what that thread makes clean or opens: a test keeps to memory of its own.
    static TEST_GUARD_OPEN: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// With `VICTORY_GUARD_OPEN` set, since the last line: askings of the guards that went by the bits (or, with
/// `=check`, were held against them), the blocks not clean they found, and the blocks of their ranges; and since
/// the start, askings where the bits and the set named different blocks.
static GUARD_OPEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// With the frame-rate lines: what `VICTORY_GUARD_OPEN` did per frame over `frames`, and what `=check` found.
pub(crate) fn guard_open_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mode = guard_open_mode();
    if mode == 0 {
        return;
    }
    let [askings, open, blocks] = [0, 1, 2].map(|i| GUARD_OPEN[i].swap(0, Relaxed) as f64 / frames);
    if mode == 2 {
        tracing::info!(
            "askings of the guards per frame (VICTORY_GUARD_OPEN=check: walked as ever): {askings:.0} over {blocks:.0} blocks, \
             {open:.0} of them not clean by the bits; since the start {} askings where the bits and the set named different \
             blocks (must be 0)",
            GUARD_OPEN[3].load(Relaxed)
        );
    } else {
        tracing::info!(
            "askings of the guards per frame, walked by their blocks that are not clean (VICTORY_GUARD_OPEN=1): {askings:.0} \
             over {blocks:.0} blocks, {open:.0} of them walked"
        );
    }
}

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: Clean,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: BTreeSet<usize>,
    /// Blocks whose physical page was guarded together with its other views
    /// (those views' blocks are in it too): a write to one opens them all.
    /// A write range can be huge (`fread`), so only these are looked up.
    aliased: BTreeSet<usize>,
    /// With [`view_known`]: blocks made read-only at least once since the
    /// runtime last mapped or unmapped them. They are view memory whether
    /// their guard stands now or a write has opened it.
    viewed: BTreeSet<usize>,
    /// With [`absent_once`]: for blocks of `absent`, when ([`guard_ms`])
    /// Windows last said they are uncommitted.
    verified: BTreeMap<usize, u64>,
    /// With the light refresh and notes kept for good ([`told`]): the
    /// blocks of `verified` that [`publish`] has looked at. Those of them
    /// that lie in a placeholder reservation ([`placeholder`]) are known by
    /// their bits ([`PUBLISHED`]) until the runtime tells of them; the
    /// others are answered from their notes, which then grow old
    /// ([`note_life`]).
    holes: BTreeSet<usize>,
}

/// Whether a block once guarded stays known as view memory while its
/// guard is open (`VICTORY_VIEW_KNOWN=1`; off by default).
///
/// A range whose first block the title wrote since the last check has
/// that block neither read-only nor noted absent, so nothing says it is a
/// view: the kernel's write watch is asked and fails, and then Windows is
/// asked what the memory is (`is_view`), a walk of the page tables to the
/// end of the pages that share the first one's state. In runs 222 and 225
/// that was 338-450 failed askings a frame and 6.5-7.8 ms a frame of the
/// submitting thread in `VirtualQuery`. With the switch the block is
/// remembered from the time it was first made read-only until the runtime
/// maps or unmaps it ([`title_memory_remapped`]).
///
/// `VICTORY_VIEW_KNOWN=alt`: twenty seconds with, twenty without, in turn,
/// each change said in the log, for measuring it in one scene. (Blocks
/// noted in one phase are forgotten at a remapping in either.)
fn view_known() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_VIEW_KNOWN").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "view memory stays known while its guard is open from now (VICTORY_VIEW_KNOWN=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BTreeSet::new(),
    clean: Clean(BTreeSet::new()),
    absent: BTreeSet::new(),
    aliased: BTreeSet::new(),
    viewed: BTreeSet::new(),
    verified: BTreeMap::new(),
    holes: BTreeSet::new(),
});

fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the block `page` is read-only by our hand and unwritten since a
/// copy took it (diagnostics of `VICTORY_BACK_OWN_CHECK`).
pub(crate) fn clean(page: usize) -> bool {
    guards().clean.contains(&page)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`light`] (whether the journal answers a refresh with nothing asked), for its thread
    /// only. The bits of the light refresh are not kept by it: a test's ranges are answered inside a standing
    /// asking ([`ask_once`]).
    pub(crate) static TEST_LIGHT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_LIGHT_REFRESH`: 0 off, 1 on, 2 in turn ([`light`]).
fn light_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_LIGHT_REFRESH").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    })
}

/// Whether the bits of the light refresh are kept ([`PUBLISHED`]): with
/// the switch on, and in both phases of `alt`, so that the phase that asks
/// them finds them true whatever was written in the phase before.
fn light_kept() -> bool {
    light_mode() != 0
}

/// Whether an asking about view memory is answered from the bits of its
/// blocks where they can answer (`VICTORY_LIGHT_REFRESH=1`; off by
/// default).
///
/// A frame asks the guards about view memory 2,000 to 3,700 times, 4.5 to
/// 9.4 GB of it, to hear for 98-99 % that nothing was written; every such
/// asking takes the guards' lock, which the title's threads wait for in
/// their write faults, and reads the range's clean blocks off the set:
/// 22.8 ms a frame of the submitting thread in the rooms, 44.5 ms outdoors
/// (run 275). With the switch a range whose blocks all have their bit
/// ([`PUBLISHED`]) is answered from the journal alone ([`writes`],
/// [`nothing_new`]), and its first block is known for view memory without
/// the lock ([`known_view`]).
///
/// What changes in the answers: nothing. A range is known by its bits
/// exactly while the guards would find it all clean, or clean but for
/// holes noted for good ([`told`]); only who is asked changes.
///
/// `VICTORY_LIGHT_REFRESH=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log with the counts of the phase before.
/// The bits are kept in both phases ([`light_kept`]) and asked in one.
/// (After avatarmanz/VIctory-7900XTX 2aa8134b and 74045e46, by hand.)
pub(crate) fn light() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LIGHT.get() {
        return on;
    }
    match light_mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                let [bits, locked, filled] = light_asks();
                tracing::info!(
                    "refreshes of host copies go the light way from now (VICTORY_LIGHT_REFRESH=alt): {}; since the change before: {bits} askings of view memory answered by the bits of their blocks, {locked} that took the guards' lock, {filled} holes found filled with nobody telling",
                    if on { "ON" } else { "off, as usual (the bits are kept)" }
                );
            }
            on
        }
    }
}

/// Since they were last taken ([`light_asks`]), with the light refresh
/// kept: askings of view memory answered by the bits of their blocks,
/// askings that went to the guards, and holes known by their bits that
/// Windows said were filled with nobody telling ([`look_at_holes`]).
static LIGHT_ASKS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`LIGHT_ASKS`], taken.
fn light_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| LIGHT_ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The words of a piece of [`Bits`]: the bits of 4 GiB.
const BITS_WORDS: usize = 1 << 10;
/// The pieces of [`Bits`]: 128 TiB, what a process has.
const BITS_PIECES: usize = 1 << 15;

/// A bit per 64 KiB block of the address space, read and cleared with no
/// lock; in pieces made when first needed and never let go.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; BITS_PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; BITS_WORDS];

impl Bits {
    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; BITS_PIECES])
    }

    /// The piece that holds word `word`, if it was ever made.
    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / BITS_WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    /// Sets `block`'s bit (nothing past the address space).
    fn set(&self, block: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / BITS_WORDS) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let made: *mut BitsPiece = Box::into_raw(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; BITS_WORDS]));
            if place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire).is_err() {
                // SAFETY: made above and shown to nobody: another thread's
                // piece is in the place.
                drop(unsafe { Box::from_raw(made) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % BITS_WORDS].fetch_or(1u64 << (block % 64), SeqCst);
        }
    }

    /// Clears `block`'s bit: ahead of what makes the block writable, and
    /// seen by whoever looks after it.
    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            piece[word % BITS_WORDS].fetch_and(!(1u64 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// The blocks of `[first, last)` whose bit is not set, in order, added to `out` (a block past the address
    /// space never has one).
    fn unset_in(&self, first: usize, last: usize, out: &mut Vec<usize>) {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let set = self.piece(word).map_or(0, |piece| piece[word % BITS_WORDS].load(std::sync::atomic::Ordering::SeqCst));
            let mut unset = !set & mask;
            while unset != 0 {
                out.push(word * 64 + unset.trailing_zeros() as usize);
                unset &= unset - 1;
            }
            block = until;
        }
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % BITS_WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        self.next_set(first, last).is_some()
    }

    /// The first block of `[first, last)` whose bit is set. A range of any length: a piece that was never made
    /// is one look, a word of one that was is one look, and nothing past the address space is looked at.
    fn next_set(&self, first: usize, last: usize) -> Option<usize> {
        let last = last.min(BITS_PIECES * BITS_WORDS * 64);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let Some(piece) = self.piece(word) else {
                block = (word / BITS_WORDS + 1) * BITS_WORDS * 64;
                continue;
            };
            let bits = piece[word % BITS_WORDS].load(std::sync::atomic::Ordering::SeqCst) >> (block % 64);
            if bits == 0 {
                block = (word + 1) * 64;
                continue;
            }
            let at = block + bits.trailing_zeros() as usize;
            return (at < last).then_some(at);
        }
        None
    }

    /// Clears `block`'s bit; whether it was set.
    fn take(&self, block: usize) -> bool {
        let word = block / 64;
        let bit = 1u64 << (block % 64);
        self.piece(word)
            .is_some_and(|piece| piece[word % BITS_WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
    }
}

/// The blocks an asking can answer for from the journal alone. A block has
/// its bit only while both of these hold: it is read-only by our hand and
/// noted clean (`Guards::clean`), or it is a hole noted for good that lies
/// in a placeholder reservation (`Guards::holes`); and the journal holds
/// every write to it that an asking found.
///
/// Why that is so. A bit is set in one place, [`publish`]: by the asking
/// that found the block written and had it made clean, after it noted that
/// in the journal and with the journal's lock still held, under the
/// guards' lock, and only if the block is clean at that moment. It is
/// cleared under the guards' lock before the block's write access is given
/// back (`open_here`, which the write fault's handler, [`writing`],
/// [`title_memory_written`] and [`views_mapped`] all go through), and when
/// the runtime tells that what the block shows is new
/// ([`title_memory_remapped`], [`title_memory_committed`]). Clearing does
/// nothing where no bit was ever set, so it is not behind the switch.
///
/// Who asks the bits holds the journal's lock from before the look until
/// it has read the journal ([`published`]), and nobody sets a bit without
/// that lock: a block opened and guarded again between the look and the
/// reading cannot have its bit back in time to be taken for unwritten. A
/// write that comes while the bits are looked at is no different from one
/// that comes just after an asking: its block's bit is gone, and the next
/// asking goes to the guards and finds the block open.
///
/// Our own stores through a view of our own (`crate::inplace::write_own`)
/// open no guard and take no bit: they are noted in the journal
/// ([`wrote_own`]), which is where an asking answered by the bits looks.
static PUBLISHED: Bits = Bits::new();

/// An asking of view memory `[start, end)` found the pages `written` (page
/// numbers) written, had the guards make their blocks read-only and clean
/// ([`guard`]) and has noted them in the journal, whose lock it holds
/// still (`_noted`): the blocks of them that are clean now are known by
/// their bits from here on ([`PUBLISHED`]). With `holes` ([`told`]), so
/// are the blocks of the range noted uncommitted for good that lie in a
/// placeholder reservation; Windows is asked that once for each
/// ([`placeholder`]).
///
/// The blocks an asking leaves clean that have no bit yet are the ones it
/// reports written: every other clean block was left clean by an asking
/// before it, which did this.
fn publish(_noted: &Journal, written: &[usize], start: usize, end: usize, holes: bool) {
    let mut g = guards();
    let g = &mut *g;
    for &page in written {
        let block = page * PAGE / BLOCK;
        // (Not one that a write has opened since the guards were asked,
        // nor one that could not be made read-only.)
        if g.clean.contains(&block) {
            PUBLISHED.set(block);
        }
    }
    if !holes {
        return;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // The notes of the range not looked at yet. Both sets are read in
    // block order, and every block of `holes` has a note.
    let fresh: Vec<usize> = {
        let mut looked = g.holes.range(first..last).copied().peekable();
        g.verified
            .range(first..last)
            .map(|(&block, _)| block)
            .filter(|&block| {
                while looked.next_if(|&hole| hole < block).is_some() {}
                looked.next_if_eq(&block).is_none()
            })
            .collect()
    };
    for block in fresh {
        g.holes.insert(block);
        // (Asked now, not when the note was made: a view the runtime is
        // mapping there, and has not told of yet, is no placeholder.)
        if g.absent.contains(&block) && placeholder(block) {
            PUBLISHED.set(block);
        }
    }
}

/// Whether every block of `[start, end)` has its bit ([`PUBLISHED`]): what
/// [`writes`] would answer of the range is in the journal. `_held`: the
/// journal's lock, which the caller holds from before this look until it
/// has read the journal (no bit is set meanwhile: [`publish`]).
fn published(_held: &Journal, start: usize, end: usize) -> bool {
    PUBLISHED.all(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether a block noted uncommitted stays noted until the runtime tells
/// of it (`VICTORY_ABSENT_ONCE=1` with `VICTORY_ABSENT_MS=told`): then, and
/// only then, can such a block be known by its bit ([`publish`]). With
/// notes that grow old, or none, every asking of a range that holds a hole
/// goes to the guards, which put the question to Windows as they do.
fn told() -> bool {
    absent_mode() == 1 && absent_keep_ms() == u64::MAX
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's question about a process's memory, `(process, address,
    /// class of the answer, answer out, its room, bytes answered out)`: an
    /// NTSTATUS, negative when it cannot answer. It changes nothing.
    fn NtQueryVirtualMemory(
        process: *mut std::ffi::c_void,
        at: *const std::ffi::c_void,
        class: u32,
        out: *mut std::ffi::c_void,
        len: usize,
        returned: *mut usize,
    ) -> i32;
}

/// Whether `block` lies in a placeholder reservation: memory in which pages
/// come to be only by mapping a view, or making an allocation, in its
/// place, which the runtime does and tells of ([`title_memory_remapped`],
/// [`title_memory_committed`]). An ordinary reservation can be committed
/// by anybody, and free memory taken by anybody, with no word to us:
/// `VirtualQuery` does not tell the three apart, this question does.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk); only the kinds are read.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    // (`MemoryRegionInformationEx`; class 3 answers with the kind of memory
    // in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size; the kernel checks the address.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    let is = status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0;
    if is {
        // (`VICTORY_SOFT_VIEWS`) Only a hole is asked this: a view in the runtime's books alone, which lies in
        // such a reservation too, must never be (counted; must be 0).
        soft_missed(block * BLOCK, BLOCK, "a hole asked of Windows whether it lies in a placeholder reservation");
    }
    is
}

/// The note that `block` is uncommitted is gone, or is true no longer: the
/// block is not known by its bit any more ([`publish`]).
fn forget_hole(g: &mut Guards, block: usize) {
    if g.holes.remove(&block) {
        PUBLISHED.clear(block);
    }
}

/// How long a note kept for good lives for a hole that lies in no
/// placeholder reservation ([`note_life`]), in milliseconds.
const UNSURE_MS: u64 = 100;

/// How long the note that `block` is uncommitted lives, of `keep`
/// ([`absent_once`]). With the light refresh a note kept for good is kept
/// so only where pages cannot come to be without the runtime's word: in a
/// placeholder reservation, whose holes are known by their bits. A hole
/// that [`publish`] looked at and found in an ordinary reservation or in
/// free memory, which anybody can commit or take with no word to us, is
/// asked of Windows again when its note is [`UNSURE_MS`] old. (Without the
/// light refresh no hole is looked at, and `keep` stands.)
fn note_life(g: &Guards, block: usize, keep: u64) -> u64 {
    if keep == u64::MAX && g.holes.contains(&block) && !PUBLISHED.all(block, block + 1) {
        UNSURE_MS
    } else {
        keep
    }
}

/// Holes asked of Windows again at each submission ([`look_at_holes`]): a
/// question is a microsecond or so, and the submitting thread is the
/// frame's limit.
const HOLES_A_LOOK: usize = 16;

/// With the light refresh: `most` of the holes known by their bits are
/// asked of Windows again, the next ones each time and round again, in
/// case one was filled with nobody telling ([`title_memory_remapped`],
/// [`title_memory_committed`]), which this title is not known to do. One
/// that was loses its bit and its note, so that the next asking of it goes
/// to the guards, which find it; counted, and said once. One whose
/// reservation is a placeholder no longer (let go, or made anew) loses its
/// bit and keeps its note.
///
/// Not while the runtime changes a mapping: a view it has mapped and not
/// told of yet is no hole filled behind our back, and forgotten here it
/// could be made read-only before the runtime's word, which forgets the
/// guard and leaves the protection.
fn look_at_holes(most: usize) {
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(_still) = title_memory_reading_now() else {
        return;
    };
    let part: Vec<usize> = {
        let g = guards();
        if g.holes.is_empty() {
            return;
        }
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.holes.range(from..).take(most).copied().collect();
        FROM.store(part.last().map_or(0, |last| last + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    for block in part {
        // (Not the ones looked at that lie in no placeholder: they have no
        // bit, and their notes are the guards' to keep.)
        if !PUBLISHED.all(block, block + 1) {
            continue;
        }
        let filled = block >= uncommitted_end(block);
        if !filled && placeholder(block) {
            continue;
        }
        let mut g = guards();
        // (Told of since the part was taken: forgotten already.)
        if !g.holes.contains(&block) {
            continue;
        }
        PUBLISHED.clear(block);
        if filled {
            g.holes.remove(&block);
            g.verified.remove(&block);
            LIGHT_ASKS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    address = format_args!("{:#x}", block * BLOCK),
                    "a hole of view memory was filled with nobody telling: host copies of it held old bytes until now (VICTORY_LIGHT_REFRESH; said once, counted with the light refresh's askings)"
                );
            });
        }
    }
}

/// Whether nothing of `[start, end)` was written that a copy does not
/// hold, known with nothing asked of the guards or the kernel: `copied` is
/// the copy's note, for each page from page `base` on, of the asking after
/// which it last took the page (0: never), as `crate::shadow` keeps it.
/// True only if [`writes`] would answer from the journal (the range was
/// asked ahead, or its blocks are known by their bits) and the answer would
/// have the copy take no page. `false` if something would have to be
/// asked, and always without the light refresh ([`light`]).
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64]) -> bool {
    light() && nothing_noted(start, end, base, copied)
}

/// [`nothing_new`], whatever the switch says.
fn nothing_noted(start: usize, end: usize, base: usize, copied: &[u64]) -> bool {
    if start >= end {
        return false;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    // A page never taken is taken at the next refresh (so is, at every
    // refresh, a page the copy's refreshes only ever hold in part).
    if taken.contains(&0) {
        return false;
    }
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    // The bits first, then the journal, both under its lock ([`published`]).
    let by_bits = !j.ahead.iter().any(|&(a, b)| a <= first && last <= b);
    if by_bits && !published(&j, first * PAGE, last * PAGE) {
        return false;
    }
    let by_map = |j: &Journal| j.written.range(first..last).all(|(&page, &write)| write <= taken[page - first]);
    let same = match journal_tables_mode() {
        0 => by_map(&*j),
        mode => {
            // The same question, of the tables: no page's last write is after the copy took it.
            let by_tables = tables_in(&mut j, first, last, |page, writes| {
                writes.iter().zip(&taken[page - first..]).all(|(&write, &at)| write <= at)
            });
            JOURNAL_TABLES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if mode == 2 {
                let by_map = by_map(&*j);
                if by_map != by_tables {
                    tables_differ(3, first, last);
                }
                by_map
            } else {
                by_tables
            }
        }
    };
    if same && by_bits {
        LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    same
}

/// Whether a refresh of `[start, end)` by a copy whose note of taken pages
/// is `copied` (from page `base` on, as for [`nothing_new`]) would copy
/// nothing, known before asking and whatever the light refresh says:
/// every page of the range was taken, the journal notes no write of a page
/// after the copy took it, and either the range lies in a standing asking
/// ahead (the journal is then the whole answer, as [`writes`] gives it) or
/// every 64 KiB block of it is read-only by our hand and clean (no write
/// opened its guard since a copy took it: the guard fault handler, our own
/// writes through the kernel ([`writing`]), DirectStorage's writes through
/// the runtime's views ([`title_memory_written`]) and a remapping
/// ([`title_memory_remapped`]) all open or forget the block first).
///
/// What it cannot see is what the guards cannot see either: a write
/// through another view of the same physical page where the two were not
/// guarded together, and a write into private memory that no asking has
/// reported yet (such a range is answered here only inside a standing
/// asking, where [`writes`] would answer from the journal too). So where
/// this says yes, [`writes`] would say the same (fps41 round 8).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn unchanged_known(start: usize, end: usize, base: usize, copied: &[u64]) -> bool {
    if start >= end {
        return false;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    if taken.contains(&0) {
        return false;
    }
    let ahead = {
        let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
        if !j.written.range(first..last).all(|(&page, &write)| write <= taken[page - first]) {
            return false;
        }
        j.ahead.iter().any(|&(a, b)| a <= first && last <= b)
    };
    if ahead {
        return true;
    }
    // (The journal's lock is let go first: `writes_as` takes it, then the
    // guards'.)
    let g = guards();
    let blocks = last - first;
    g.protected.range(first..last).count() == blocks && g.clean.range(first..last).count() == blocks
}

/// `VICTORY_ABSENT_ONCE`: 0 off, 1 on, 2 in turn ([`absent_once`]).
fn absent_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_ABSENT_ONCE").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    })
}

/// Whether a block of view memory that Windows said is uncommitted is not
/// asked about again for [`absent_keep_ms`] (`VICTORY_ABSENT_ONCE=1`; off
/// by default).
///
/// A block noted absent is never "clean", so a range that holds one is
/// walked block by block at every asking, and every such block is a
/// question to Windows (`uncommitted_end`): the title's unmapped pages are
/// placeholders of 64 KiB each, so one question answers for one block. The
/// profile of run 249 has 5.7 ms a frame of the submitting thread in
/// `VirtualQuery` under [`guard`], with the guards' lock held, which the
/// title's threads wait for in their write faults.
///
/// What the runtime maps there it tells ([`title_memory_remapped`]), and
/// that forgets the block and its note at once, with or without the
/// switch. What changes: memory that appears at such an address without
/// the runtime's word (a commit that is not a page mapping) is seen up to
/// [`absent_keep_ms`] later than before; until then its copy holds zeros,
/// as it did while nothing was there.
///
/// `VICTORY_ABSENT_ONCE=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log with the counts of the phase before.
fn absent_once() -> bool {
    match absent_mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                let [asked, kept] = absent_looks();
                tracing::info!(
                    "blocks of view memory found uncommitted are asked of Windows again only after {} ms from now (VICTORY_ABSENT_ONCE=alt): {}; since the change before: {asked} questions to Windows about such blocks, {kept} blocks answered from their note",
                    absent_keep_ms(),
                    if on { "ON" } else { "off, at every asking as usual" }
                );
            }
            on
        }
    }
}

/// How long a block found uncommitted is not asked about again
/// ([`absent_once`]): `VICTORY_ABSENT_MS`, 100 by default (about a frame),
/// 1 to 1000.
fn absent_keep_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| match std::env::var("VICTORY_ABSENT_MS").as_deref().map(str::trim) {
        // Until the runtime tells of the block ([`title_memory_remapped`],
        // [`title_memory_committed`]): no question to Windows at all for a
        // block noted uncommitted. Run 279 with 100 ms: 600,000 to 690,000
        // questions in twenty seconds without the notes, and still 357,000
        // to 604,000 with them, because a frame is as long as a note lives.
        Ok("told") => u64::MAX,
        Ok(v) => v.parse::<u64>().map_or(100, |n| n.clamp(1, 1000)),
        Err(_) => 100,
    })
}

/// Since they were last taken ([`absent_looks`]): questions to Windows
/// about blocks noted absent, and such blocks answered from their note
/// ([`absent_once`]). Counted with the switch off too.
static ABSENT_LOOKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`ABSENT_LOOKS`], taken.
fn absent_looks() -> [u64; 2] {
    [0, 1].map(|i| ABSENT_LOOKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Milliseconds since the guards' first asking: the clock of
/// [`absent_once`]'s notes.
fn guard_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    let keep = if absent_once() { absent_keep_ms() } else { 0 };
    let written = guard_at(start, end, if keep != 0 { guard_ms() } else { 0 }, keep);
    // Always on: the counts every 65,536 askings (in turn they are said
    // at each change).
    if absent_mode() == 1 {
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if (CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1).is_multiple_of(65_536) {
            let [asked, kept] = absent_looks();
            tracing::info!(
                "blocks of view memory found uncommitted are asked of Windows again only after {} ms (VICTORY_ABSENT_ONCE=1): in the last 65536 askings of the guards {asked} questions to Windows about such blocks, {kept} blocks answered from their note",
                absent_keep_ms()
            );
        }
    }
    written
}

/// [`guard`] at the moment `now` ([`guard_ms`]). `keep`: for how many
/// milliseconds a block Windows said is uncommitted is not asked about
/// again ([`absent_once`]); 0: it is asked about at every asking.
fn guard_at(start: usize, end: usize, now: u64, keep: u64) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1")) && {
        let g = guards();
        let first = start / BLOCK;
        g.protected.contains(&first) || g.absent.contains(&first) || (view_known() && g.viewed.contains(&first))
    };
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    let mut g = guards();
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut uncommitted_until = first;
    // One block of the walk, in order of blocks. `open`: it is in the range and not clean. A block that is not
    // open (clean, or the range's end) only ends the run of blocks to make read-only, if there is one: the walk
    // need not come to it otherwise.
    let mut step = |g: &mut Guards, written: &mut Vec<usize>, run: &mut Option<usize>, block: usize, open: bool| {
        let mut open = open;
        if open && g.absent.contains(&block) {
            // Found uncommitted a moment ago ([`absent_once`]): Windows is
            // not asked again yet. What the runtime maps there it tells,
            // and that takes the block out of `absent` and its note away.
            // (With the light refresh, kept for good only in a placeholder
            // reservation: [`note_life`].)
            let life = note_life(g, block, keep);
            let noted = life != 0 && g.verified.get(&block).is_some_and(|&at| now < at.saturating_add(life));
            if noted {
                ABSENT_LOOKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                open = false;
            } else {
                // Ordinary commits need no runtime mapping notification. Reuse
                // this asking's query for the following blocks in the same region.
                if block >= uncommitted_until {
                    ABSENT_LOOKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    uncommitted_until = uncommitted_end(block);
                }
                open = block >= uncommitted_until;
                if open {
                    g.absent.remove(&block);
                    g.verified.remove(&block);
                    forget_hole(g, block);
                } else if keep != 0 {
                    g.verified.insert(block, now);
                }
            }
        }
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if g.protected.contains(&block) {
                // Written through the runtime, still read-only.
                g.clean.insert(block);
            } else {
                run.get_or_insert(block);
                return;
            }
        }
        if let Some(from) = run.take() {
            protect(g, from, block);
        }
    };
    let mode = guard_open_mode();
    if mode == 1 {
        // `VICTORY_GUARD_OPEN`: from one block that is not clean to the next, by the bits ([`CLEAN_BITS`]). What
        // the walk makes clean meanwhile is the block it stands at or ones before it, as below.
        let mut open = Vec::new();
        CLEAN_BITS.unset_in(first, last, &mut open);
        GUARD_OPEN[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        GUARD_OPEN[1].fetch_add(open.len() as u64, std::sync::atomic::Ordering::Relaxed);
        GUARD_OPEN[2].fetch_add((last - first) as u64, std::sync::atomic::Ordering::Relaxed);
        // (The block after the last one walked: clean if the next open one does not follow at once, else the
        // range's end; either ends a run.)
        let mut next = first;
        for &block in &open {
            if block != next && run.is_some() {
                step(&mut *g, &mut written, &mut run, next, false);
            }
            step(&mut *g, &mut written, &mut run, block, true);
            next = block + 1;
        }
        if run.is_some() {
            step(&mut *g, &mut written, &mut run, next, false);
        }
        return Some(written);
    }
    // The range's clean blocks, in order: read off the set in one pass,
    // not looked up one block at a time. A frame asks about some 10 GB of
    // view memory, 150,000 blocks, nearly all clean: the lookups were most
    // of the 60-90 ms a frame of "guards" (run 54). What the loop adds to
    // the set meanwhile is the block it stands at or ones before it.
    let clean: Vec<usize> = g.clean.range(first..last).copied().collect();
    if mode == 2 {
        // `VICTORY_GUARD_OPEN=check`: the blocks the bits name as not clean are the ones the set leaves out.
        let mut by_bits = Vec::new();
        CLEAN_BITS.unset_in(first, last, &mut by_bits);
        let mut held = clean.iter().copied().peekable();
        let by_set: Vec<usize> = (first..last).filter(|&block| held.next_if_eq(&block).is_none()).collect();
        GUARD_OPEN[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        GUARD_OPEN[1].fetch_add(by_bits.len() as u64, std::sync::atomic::Ordering::Relaxed);
        GUARD_OPEN[2].fetch_add((last - first) as u64, std::sync::atomic::Ordering::Relaxed);
        if by_bits != by_set {
            let n = GUARD_OPEN[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                let other = |a: &[usize], b: &[usize]| a.iter().find(|block| !b.contains(block)).map(|&block| block * BLOCK);
                tracing::warn!(
                    "VICTORY_GUARD_OPEN=check: the bits and the set name different blocks as not clean in {start:#x}..{end:#x}: \
                     {} by the bits, {} by the set; the first only the bits name {:#x?}, the first only the set names {:#x?} \
                     ({n} such askings so far)",
                    by_bits.len(),
                    by_set.len(),
                    other(&by_bits, &by_set),
                    other(&by_set, &by_bits)
                );
            }
        }
    }
    if clean.len() == last - first {
        // Nothing written, mapped or new since the range was last taken.
        return Some(written);
    }
    let mut next_clean = 0;
    for block in first..=last {
        while next_clean < clean.len() && clean[next_clean] < block {
            next_clean += 1;
        }
        let is_clean = next_clean < clean.len() && clean[next_clean] == block;
        step(&mut *g, &mut written, &mut run, block, block < last && !is_clean);
    }
    Some(written)
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // (`VICTORY_SOFT_VIEWS`) A view in the runtime's books alone is a view; to Windows it is a hole.
        if soft_any(at, 1) {
            return true;
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        // (A hole to Windows may hold views in the books further on: their placeholder is cut out of it only
        // when they are made real.)
        if soft_any(at, next - at) {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &mut Guards, from: usize, to: usize) {
    protect_here(g, from, to);
    if !view_guard() {
        return;
    }
    for (base, bytes) in crate::inplace::views_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK)) {
        let first = (base / BLOCK).max(from);
        let last = (base.saturating_add(bytes).div_ceil(BLOCK)).min(to);
        for block in first..last {
            let shown = crate::inplace::pages_of(block * BLOCK);
            // One view (nothing else to guard), or the page the title shows
            // wherever it has nothing (thousands of views): each view of
            // that one is guarded by itself.
            if shown.len() < 2 || shown.len() > MANY_VIEWS {
                continue;
            }
            #[cfg(feature = "diagnostics")]
            ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for alias in shown {
                let alias = alias / BLOCK;
                g.aliased.insert(alias);
                if alias != block {
                    protect_alias(g, alias);
                }
            }
        }
    }
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Makes `block` read-only: another view of pages a copy has just taken
/// through its own view, so that a write through this one faults too. It is
/// not noted clean. The copies of title memory at this view have not taken
/// the pages: noted clean, the block would not be reported written at their
/// next check and they would keep the bytes from before the write (`guard`
/// reports a block that is read-only and not clean as written, then notes it
/// clean). A block that is clean stays so: had the pages been written since
/// its copies took them, `open` would have opened it.
fn protect_alias(g: &mut Guards, block: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    if g.protected.contains(&block) {
        return;
    }
    // (`VICTORY_SOFT_VIEWS`) A view in the runtime's books alone: nothing writes through it before it is made
    // real, and it is made real read-only because it is held here (under this lock, or read-only without it).
    // Guarded in the books, with no call: the host has a placeholder there and would refuse.
    if soft_any(block * BLOCK, BLOCK) {
        g.protected.insert(block);
        if view_known() {
            g.viewed.insert(block);
        }
        soft_count(SN_GUARD_ALIAS, 1);
        return;
    }
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0 {
        g.protected.insert(block);
        if view_known() {
            g.viewed.insert(block);
        }
    }
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize) {
    // (`VICTORY_SOFT_VIEWS`) Views in the runtime's books alone are guarded there: noted read-only and clean
    // with no protection call, which the host would refuse for the placeholder it has there (and the block would
    // then be noted absent, and copied as zeros). Nothing writes one before it is made real, and it is made real
    // read-only because it is held here ([`soft_make_real`]). The runs between them as before.
    if soft_any(from * BLOCK, (to - from) * BLOCK) {
        let mut at = from;
        while at < to {
            match soft_next(at, to) {
                Some(soft) if soft == at => {
                    protect_note(g, at, at + 1);
                    soft_count(SN_GUARD_HERE, 1);
                    at += 1;
                }
                next => {
                    let end = next.unwrap_or(to);
                    protect_plain(g, at, end);
                    at = end;
                }
            }
        }
        return;
    }
    protect_plain(g, from, to);
}

/// Blocks `[from, to)` are read-only by our hand from now on, and clean.
fn protect_note(g: &mut Guards, from: usize, to: usize) {
    g.protected.extend(from..to);
    g.clean.extend(from..to);
    if view_known() {
        g.viewed.extend(from..to);
    }
}

/// [`protect_here`] of blocks none of which was a view in the runtime's books alone when it looked.
fn protect_plain(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        }
    };
    if set(from, to) {
        protect_note(g, from, to);
        return;
    }
    for block in from..to {
        if set(block, block + 1) {
            protect_note(g, block, block + 1);
        } else if soft_any(block * BLOCK, BLOCK) {
            // (`VICTORY_SOFT_VIEWS`) Kept in the books since this asking looked: guarded there, not absent.
            protect_note(g, block, block + 1);
            soft_count(SN_GUARD_HERE, 1);
        } else {
            #[cfg(feature = "diagnostics")]
            let error = std::io::Error::last_os_error();
            if block < uncommitted_end(block) {
                g.absent.insert(block);
            } else {
                // Diagnostics: a committed block that will not be made
                // read-only is reported written at every asking and never
                // known to the guards (one in 1,024 said).
                #[cfg(feature = "diagnostics")]
                {
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(1024) {
                        tracing::info!("a block of title memory could not be made read-only (one in 1024): {:#x}: {error}", block * BLOCK);
                    }
                }
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        // (`VICTORY_SOFT_VIEWS`) Every decision that a block is not there rests on this answer: a view in the
        // runtime's books alone must never come to it (counted; must be 0).
        soft_missed(block * BLOCK, BLOCK, "a block asked of Windows whether it is committed");
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded. The same physical pages at
/// every other view of them are opened too: the write that faulted (or is
/// ours, `crate::host::copy_mapped`) goes through one view, and every
/// guard over the pages must copy them again.
fn open(g: &mut Guards, start: usize, end: usize) -> bool {
    // The light refresh: no view of these pages is known by its bit once
    // one of them can be written (who asks the bits takes no lock of ours;
    // after avatarmanz/VIctory-7900XTX 689df313).
    if light_kept() && start < end && !g.aliased.is_empty() {
        for &block in g.aliased.range(start / BLOCK..end.div_ceil(BLOCK)) {
            for alias in crate::inplace::pages_of(block * BLOCK) {
                PUBLISHED.clear(alias / BLOCK);
            }
        }
    }
    let any = open_here(g, start, end);
    if start >= end || g.aliased.is_empty() {
        return any;
    }
    let aliased: Vec<usize> = g.aliased.range(start / BLOCK..end.div_ceil(BLOCK)).copied().collect();
    for block in aliased {
        g.aliased.remove(&block);
        for alias in crate::inplace::pages_of(block * BLOCK) {
            if alias / BLOCK != block && open_here(g, alias, alias.saturating_add(BLOCK)) {
                #[cfg(feature = "diagnostics")]
                ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            g.aliased.remove(&(alias / BLOCK));
        }
    }
    any
}

/// [`open`] for one range, without the other views of its pages.
fn open_here(g: &mut Guards, start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let blocks: Vec<usize> = g
        .protected
        .range(start / BLOCK..end.div_ceil(BLOCK))
        .copied()
        .collect();
    for &block in &blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
        // Before the block can be written ([`PUBLISHED`]; nothing to do
        // where no bit was ever set).
        PUBLISHED.clear(block);
        let mut old = 0;
        // SAFETY: a block we made read-only. (`VICTORY_SOFT_VIEWS`: or one guarded in the runtime's books
        // alone, where the host has a placeholder and refuses; nothing is protected there to give back.)
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        // (Read-write now, whoever made it read-only: [`SOFT_RO`].)
        if SOFT_RO_ANY.load(std::sync::atomic::Ordering::Relaxed) {
            SOFT_RO.clear(block);
        }
    }
    !blocks.is_empty()
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory, and for the addresses that show pages it wrote
/// through a view of its own (a note: nothing writes through those addresses,
/// so a view in the runtime's books alone stays there; a write that does go
/// through the address is [`writing_through`]'s).
pub fn writing(at: usize, len: usize) {
    {
        let mut g = guards();
        let end = at.saturating_add(len);
        // The length is the title's (`fread`'s size times count, saturated).
        open(&mut g, at, end);
        // (`VICTORY_SOFT_VIEWS`) Blocks made real read-only for want of this lock: read-write too.
        soft_ro_open(&g, at, end);
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// [`writing`] for a write that goes through the addresses `[at, at + len)` themselves and does not fault into
/// our handler (the kernel's, for a file read into title memory) or need not (a copy of ours that follows at
/// once). `VICTORY_SOFT_VIEWS`: views in the runtime's books alone there are made real first; the kernel's write
/// into a placeholder fails, a read cut short, which the title takes for what the file holds. The runtime calls
/// it as `kernel_will_write_through`.
pub fn writing_through(at: usize, len: usize) {
    soft_make_real(at, len, SOFT_BY_TITLE_CALL);
    soft_would_write(at, len);
    writing(at, len);
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished;
/// 8, for reads to plain addresses the textures alone (bit 2's look).
/// Unset: bits 1, 2 and 8. `guards`: bit 1 alone (the default until
/// 2026-11-26). `0`: nothing, counted only (the default until run 199).
/// `1`: bits 1 and 2. `slots`: bit 2 alone. `all`: everything.
///
/// Bits 2 and 8 by default (gfx41, the black faces of the opening
/// cutscene): a read makes the placed textures under it due before it
/// begins ([`writing`]), and the texture pass of its own thread
/// (`VICTORY_HEAP_WORKER=1`) uploads them while the read is under way,
/// from memory that does not hold the bytes yet; nothing asked again once
/// they were there. Run 345 at the cutscene: 282 slots of placed textures
/// uploaded before a DirectStorage write into their pages, "left as they
/// were", and 55,836 reads to plain addresses finished, "counted only".
/// Only slots uploaded before the bytes landed are made due again
/// (`HostHeap::texture_slots_page_written`): a slot still waiting for its
/// first upload takes the bytes that are there by then.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("guards") => 1,
        Ok("all") => 15,
        _ => 1 | 2 | 8,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished; of those, the ones passed to the texture
/// pass (bit 8 or 4 of [`page_writes`]).
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & (4 | 8) == 0 {
            return;
        }
        WRITTEN[4].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            // (Bit 8 alone: the placed textures under it, not the guards.)
            crate::descriptor::host::page_written(at, len);
            return;
        }
    }
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again — and are, the pages noted written, which also has the next check
/// guard the new view (`protect`).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    if ranges.is_empty() {
        return;
    }
    let mut g = guards();
    // The light refresh: all of them told as written before the first can
    // be written (as in [`open`]).
    if light_kept() {
        for &(at, n) in &ranges {
            for &block in g.protected.range(at / BLOCK..at.saturating_add(n).div_ceil(BLOCK)) {
                PUBLISHED.clear(block);
            }
        }
    }
    for &(at, n) in &ranges {
        if open_here(&mut g, at, at.saturating_add(n)) {
            #[cfg(feature = "diagnostics")]
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>, std::time::Instant);

/// Since the last frame-rate line: times the runtime took the remapping
/// lock, microseconds it waited for it, and microseconds it held it (what
/// texture refreshes wait behind: "waiting for title memory to hold still").
pub static REMAPPINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

impl Drop for Remapping {
    fn drop(&mut self) {
        let held = self.1.elapsed().as_micros() as u64;
        REMAPPINGS[2].fetch_add(held, std::sync::atomic::Ordering::Relaxed);
        // The frame log's remapping time is from asking until let go: the
        // wait was added when the lock was had (`title_memory_remapping`).
        crate::framelog::add(crate::framelog::T::RemapUs, held);
    }
}

/// Since the last frame-rate line, where the runtime's remappings spend
/// their time (nanoseconds) and what they move (counts and bytes), by part:
/// 0 waiting for the page table, 1 unmapping views, 2 splitting the
/// placeholder and mapping, 3 committing, 4 all of
/// [`title_memory_remapped`], of it 5 the texture slots' note, 6 the views
/// forgotten, 7 what was in place let go, 8 waiting for the guards, 9 the
/// guards' own work, 10 all of `title_memory_view`, of it 11 the other
/// views' guards opened; 12 views unmapped, 13 their bytes, 14 those larger
/// than the range asked for (mapped again around it), 15 views mapped, 16
/// their bytes, 17 calls that map a run of pages, 18 scatter calls, 19
/// page-mapping copies of the card's, 20 pages asked for where they
/// already were shown, 21 splitting the placeholder alone (part of 2), 22
/// placeholder splits asked for, 23 views mapped and unmapped for one write
/// of ours into physical pages (a DirectStorage destination); with
/// `VICTORY_REMAP_TOUCHED=1`, of the views unmapped: 24 never touched and
/// 25 touched among those the title's own calls mapped, 26 never touched
/// and 27 touched among those the card's page copies mapped, 28 the asking.
pub static REMAP_PARTS: [std::sync::atomic::AtomicU64; 32] = [const { std::sync::atomic::AtomicU64::new(0) }; 32];

/// Adds `n` to part `i` of the remapping account ([`REMAP_PARTS`]).
pub fn remap_part(i: usize, n: u64) {
    REMAP_PARTS[i].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// `f`'s result, its nanoseconds added to part `i` of the remapping account.
pub fn remap_timed<T>(i: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    remap_part(i, started.elapsed().as_nanos() as u64);
    out
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    use std::sync::atomic::Ordering::Relaxed;
    let asked = std::time::Instant::now();
    let guard = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    let waited = asked.elapsed().as_micros() as u64;
    REMAPPINGS[0].fetch_add(1, Relaxed);
    REMAPPINGS[1].fetch_add(waited, Relaxed);
    crate::framelog::add(crate::framelog::T::Remaps, 1);
    crate::framelog::add(crate::framelog::T::RemapWaitUs, waited);
    crate::framelog::add(crate::framelog::T::RemapUs, waited);
    Remapping(guard, std::time::Instant::now())
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>, std::time::Instant);

/// Since the last frame-rate line: reads in place that held the lock, and
/// microseconds they held it (what a remapping waits behind).
pub static READINGS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Reading {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        READINGS[0].fetch_add(1, Relaxed);
        READINGS[1].fetch_add(self.1.elapsed().as_micros() as u64, Relaxed);
    }
}

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()), std::time::Instant::now())
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard, std::time::Instant::now())),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner(), std::time::Instant::now())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime committed title memory `[at, at + len)` for the title
/// (`XMemVirtualAlloc` with a commit): what [`absent_once`] noted about its
/// blocks is forgotten, so the next asking puts the question to Windows
/// again, as every asking did before the notes. With `VICTORY_ABSENT_MS=told`
/// this and [`title_memory_remapped`] are the only ways a block noted
/// uncommitted is asked about again.
pub fn title_memory_committed(at: usize, len: usize) {
    if len == 0 || absent_mode() == 0 {
        return;
    }
    let mut g = guards();
    if g.verified.is_empty() {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let noted: Vec<usize> = g.verified.range(first..last).map(|(&block, _)| block).collect();
    for block in noted {
        g.verified.remove(&block);
        forget_hole(&mut g, block);
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    let whole = std::time::Instant::now();
    remapped_notes(at, len);
    let mut g = remap_timed(8, guards);
    let working = std::time::Instant::now();
    forget_remapped(&mut g, at, len);
    drop(g);
    remap_part(9, working.elapsed().as_nanos() as u64);
    remap_part(4, whole.elapsed().as_nanos() as u64);
}

/// [`title_memory_remapped`]'s notes that are not the guards'.
fn remapped_notes(at: usize, len: usize) {
    // Stored pages followed there end (`VICTORY_BACK_READS`): counted only.
    #[cfg(feature = "diagnostics")]
    crate::backreads::remapped(at, len);
    crate::texback::remapped(at, len);
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    remap_timed(5, || crate::descriptor::host::remapped(at, len));
    // The views the runtime told us of there are no longer what it shows.
    remap_timed(6, || crate::inplace::views_gone(at, len));
    // And nothing stays in place over it.
    remap_timed(7, || crate::inplace::title_memory_freeing(at, len));
}

/// [`title_memory_remapped`]'s part under the guards' lock: what the guards noted of the blocks of `[at, at +
/// len)` (uncommitted, a hole, guarded, clean, guarded with other views) is forgotten.
fn forget_remapped(g: &mut Guards, at: usize, len: usize) {
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let absent: Vec<usize> = g.absent.range(range.clone()).copied().collect();
    for block in absent {
        g.absent.remove(&block);
        g.verified.remove(&block);
        forget_hole(g, block);
    }
    let blocks: Vec<usize> = g.protected.range(range).copied().collect();
    for block in blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
        // What it shows is new ([`PUBLISHED`]).
        PUBLISHED.clear(block);
    }
    let aliased: Vec<usize> = g.aliased.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).copied().collect();
    for block in aliased {
        g.aliased.remove(&block);
    }
    if view_known() {
        // The runtime calls this for two things only (`xmem`: `map` and
        // `unmap`): a range it has just mapped a section's pages into,
        // and a view it is about to make a placeholder again. Either way
        // what stands there is view memory or a hole in it, which is what
        // `is_view` would answer for a range that begins there; and the
        // write watch's asking can only fail there. The title remaps some
        // 83 times a frame, and each time the blocks were forgotten, so
        // that the next asking about each range went to the kernel twice
        // (run 235: 266 to 565 failed askings a frame with the blocks
        // remembered from their guards alone, no fewer than without).
        g.viewed.extend(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK));
        return;
    }
    // What the range shows is new: no longer known to be a view.
    let viewed: Vec<usize> = g.viewed.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).copied().collect();
    for block in viewed {
        g.viewed.remove(&block);
    }
}

// `VICTORY_SOFT_VIEWS=copies|verify` (off by default; the runtime's `xmem::soft`). After Op-lite /
// scarlett-local, victory-scarlett `scarlett-fox` bc264a4 (GPL-3.0-or-later), ported by hand to this tree.
//
// The views the title's page-mapping copies make (`CopyPageMappingsBatchX`: pool pages shown in its tiled heap,
// which its CPU never touches) are kept in the runtime's books alone: told to us as mapped
// ([`title_memory_remapped`], `crate::inplace::title_memory_view`) while the host has an empty placeholder
// there. Each such view cost a `MapViewOfFile3` and later an `UnmapViewOfFile2`, behind the kernel's
// address-space lock; the opening's flashback makes and lets go some 400 to 800 of them a frame. So:
// - our reads of title memory take the bytes of such a view from the books, which copy them out of the
//   section's standing view ([`soft_read`]: `crate::host::read` and everything that goes through it; a texture
//   is read through the copy, `crate::texture`; a block of one is "there" to `crate::texture::readable`);
// - the guards guard it in their books, with no protection call, which the host would refuse
//   ([`protect_here`], [`protect_alias`]); it is never noted absent, and it is a view to [`is_view`];
// - what writes through its address without faulting has it made real first ([`soft_make_real`]:
//   `crate::host::write_mapped`, `crate::host::copy_mapped` to a title destination, [`writing_through`] for the
//   runtime's file reads, the title's questions to the host about it);
// - any other touch, the title's or a direct one of ours, faults: the fault case ([`soft_install`], first of
//   all handlers) makes the view real and the access is made again.
// Made real, a view is read-only where the guards hold its block (as a guarded view is) and read-write where
// they do not, decided under the guards' lock. In the fault case that lock is only tried (the thread that
// faulted may hold it): when it is busy the view is made real read-only and noted ([`SOFT_RO`]), and the first
// write to it, a fault's or one of ours ([`writing`]), opens it if the guards do not hold it.
//
// `verify`: every such view is mapped as before and noted as one that would be kept ([`WOULD`]); our reads of
// it are compared with what the books would have given ([`soft_verify`]), and our writes and the kernel's that
// would have made one real are counted ([`soft_would_write`]).
//
// No thread waits for a mapping call here. Lock order: the guards, then the runtime's books (its own lock,
// never held across a call into this crate but the one that clears a bit).

/// What the runtime gives for the views it keeps in its books alone.
pub struct SoftViews {
    /// `(address, to, bytes)`: if a view in the books holds `address`, copies its bytes from there on (to the
    /// view's end at most) to `to`, host memory, and says `(true, bytes copied)`; else `(false, n)`: the next
    /// `n` bytes (up to `bytes`) are in no such view.
    pub read: fn(usize, *mut u8, usize) -> (bool, usize),
    /// `(address, bytes, read_only(block), by)`: maps every view in the books that overlaps the range for real,
    /// read-only where `read_only` of its 64 KiB block says so; whether one was. `by`: [`SOFT_BY_TITLE_FAULT`]
    /// and the others. Must not log (it runs in the fault case).
    pub make_real: fn(usize, usize, &dyn Fn(usize) -> bool, u8) -> bool,
    /// `(address, bytes)`: whether a view in the books overlaps the range.
    pub holds: fn(usize, usize) -> bool,
    /// (verify) `(address, bytes)`: the views mapped for real there that would have been kept in the books,
    /// compared byte for byte with what the books read: (pages the same, pages that differ).
    pub verify: fn(usize, usize) -> (u64, u64),
}

/// Who had a view made real: a fault of the title's code or of a host library's (a touch that is not ours), a
/// fault of our own code, a write of ours (copy-back, a copy to a title destination), a call of the title's (a
/// file read into it, a question to the host about it).
pub const SOFT_BY_TITLE_FAULT: u8 = 0;
pub const SOFT_BY_OUR_FAULT: u8 = 1;
pub const SOFT_BY_OUR_WRITE: u8 = 2;
pub const SOFT_BY_TITLE_CALL: u8 = 3;

static SOFT_HOOKS: std::sync::OnceLock<SoftViews> = std::sync::OnceLock::new();

/// The runtime keeps views in its books alone ([`SoftViews`]), or notes the ones it would keep: its hooks, and
/// the fault case registered ahead of every other handler of ours.
pub fn use_soft_views(hooks: SoftViews) {
    let _ = SOFT_HOOKS.set(hooks);
    soft_install();
}

/// Blocks of views in the books alone: set before the runtime records one, cleared after it is made real or
/// gone (a clear bit is never one).
static SOFT: Bits = Bits::new();
/// Blocks made real read-only for want of the guards' lock.
static SOFT_RO: Bits = Bits::new();
/// (verify) Blocks of views mapped for real that would be in the books.
static WOULD: Bits = Bits::new();
/// Whether a bit of [`SOFT`], [`SOFT_RO`], [`WOULD`] was ever set: one look, with the switch off, for every
/// reader of title memory.
static SOFT_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SOFT_RO_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WOULD_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn blocks_of(at: usize, len: usize) -> std::ops::Range<usize> {
    at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)
}

/// The runtime keeps `[at, at + len)` in its books alone from now on; `record` puts it there. This is the word
/// [`title_memory_remapped`] is for a view mapped for real, and the runtime gives it in that one's place (then
/// `crate::inplace::title_memory_view`, as ever).
///
/// First, under the guards' lock: the bit is set, `record` is called, and what the guards noted of the blocks
/// (uncommitted, a hole, guarded) is forgotten. Whoever holds the guards' lock so sees a block either as it was
/// or as a view in the books of which nothing is noted, never one that is both in the books and noted absent:
/// the count of views met and not served ([`soft_missed`]) rests on that. Then the notes that are not the
/// guards': only now, with the view in the books, is anything told to look at the memory again (a placed
/// texture made due before that would be found not there).
pub fn soft_view_noted(at: usize, len: usize, record: &dyn Fn()) {
    let whole = std::time::Instant::now();
    SOFT_ANY.store(true, std::sync::atomic::Ordering::SeqCst);
    {
        let mut g = remap_timed(8, guards);
        let working = std::time::Instant::now();
        blocks_of(at, len).for_each(|b| SOFT.set(b));
        record();
        forget_remapped(&mut g, at, len);
        drop(g);
        remap_part(9, working.elapsed().as_nanos() as u64);
    }
    remapped_notes(at, len);
    remap_part(4, whole.elapsed().as_nanos() as u64);
}

/// The runtime mapped `[at, at + len)` for real (it stays its view).
pub fn soft_view_real(at: usize, len: usize) {
    blocks_of(at, len).for_each(|b| SOFT.clear(b));
}

/// The runtime let `[at, at + len)` go (whichever it was, in the books alone or made real).
pub fn soft_view_gone(at: usize, len: usize) {
    blocks_of(at, len).for_each(|b| {
        SOFT.clear(b);
        SOFT_RO.clear(b);
    });
}

/// (verify) `[at, at + len)` is (`on`), or is no more, a view mapped for real that would be kept in the books.
pub fn soft_view_would(at: usize, len: usize, on: bool) {
    if on {
        WOULD_ANY.store(true, std::sync::atomic::Ordering::SeqCst);
        blocks_of(at, len).for_each(|b| WOULD.set(b));
    } else {
        blocks_of(at, len).for_each(|b| WOULD.clear(b));
    }
}

/// Whether a view in the books alone may hold a byte of `[at, at + len)`.
#[inline]
pub(crate) fn soft_any(at: usize, len: usize) -> bool {
    len != 0 && SOFT_ANY.load(std::sync::atomic::Ordering::Relaxed) && {
        let r = blocks_of(at, len);
        SOFT.any(r.start, r.end)
    }
}

/// (verify) Whether a view that would be in the books holds a byte of `[at, at + len)`.
#[inline]
fn would_any(at: usize, len: usize) -> bool {
    len != 0 && WOULD_ANY.load(std::sync::atomic::Ordering::Relaxed) && {
        let r = blocks_of(at, len);
        WOULD.any(r.start, r.end)
    }
}

/// The first block of `[first, last)` that may be a view in the books alone.
pub(crate) fn soft_next(first: usize, last: usize) -> Option<usize> {
    if !SOFT_ANY.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    SOFT.next_set(first, last)
}

/// Since the runtime's last line ([`soft_view_counts`]): reads served from the books and their bytes; blocks
/// guarded in the books (here, as another view of a guarded page); views made real read-only for want of the
/// guards' lock, and of those opened by a write; (verify) reads of views that would be in the books and their
/// bytes, pages compared the same, pages that differ, our writes and the kernel's that would have made one
/// real; kernel reads and "not there" answers that met a view the books hold (must be 0).
static SOFT_N: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
const SN_READS: usize = 0;
const SN_READ_BYTES: usize = 1;
const SN_GUARD_HERE: usize = 2;
const SN_GUARD_ALIAS: usize = 3;
const SN_RO: usize = 4;
const SN_RO_OPENED: usize = 5;
const SN_WOULD_READS: usize = 6;
const SN_WOULD_BYTES: usize = 7;
const SN_SAME: usize = 8;
const SN_DIFFER: usize = 9;
const SN_WOULD_WRITES: usize = 10;
const SN_MISSED: usize = 11;

/// Since the start, the two that must stay 0: views the books hold met and not served from them, and (verify)
/// pages that differ.
static SOFT_TOTAL: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn soft_count(what: usize, n: u64) {
    SOFT_N[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`SOFT_N`] since the last asking (the runtime's line, every five seconds).
pub fn soft_view_counts() -> [u64; 12] {
    std::array::from_fn(|i| SOFT_N[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// [`SOFT_TOTAL`]: since the start, views the books hold that were met and not served from them, and (verify)
/// pages that differ. Both must be 0.
pub fn soft_view_totals() -> [u64; 2] {
    [0, 1].map(|i| SOFT_TOTAL[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// [`SoftViews::read`]; `None` without the runtime's books.
pub(crate) fn soft_read(at: usize, to: *mut u8, len: usize) -> Option<(bool, usize)> {
    let hooks = SOFT_HOOKS.get()?;
    let (books, n) = (hooks.read)(at, to, len);
    if books && n != 0 {
        soft_count(SN_READS, 1);
        soft_count(SN_READ_BYTES, n as u64);
    }
    Some((books, n))
}

/// Whether the runtime's books hold a view that overlaps `[at, at + len)` right now.
pub(crate) fn soft_holds(at: usize, len: usize) -> bool {
    soft_any(at, len) && SOFT_HOOKS.get().is_some_and(|hooks| (hooks.holds)(at, len))
}

/// Something that does not fault found `[at, at + len)` "not there" (the kernel's read failed, Windows said
/// reserved): counted if the books hold a view there, which should have been served from them or never asked
/// about. MUST BE 0: it is the count that catches a path the port forgot. One bit test where no view is.
pub(crate) fn soft_missed(at: usize, len: usize, what: &'static str) {
    use std::sync::atomic::Ordering::Relaxed;
    if !soft_holds(at, len) {
        return;
    }
    soft_count(SN_MISSED, 1);
    let n = SOFT_TOTAL[0].fetch_add(1, Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(
            "soft views (VICTORY_SOFT_VIEWS): a view the books hold was met and not served from them: {what}, at \
             {at:#x}+{len:#x} ({n} so far; must be 0)"
        );
    }
}

/// (verify) A read of ours of `[at, at + len)` went to memory mapped for real: what of it would be in the books
/// is compared with the books (64 MB of reads a second at most are compared).
pub(crate) fn soft_verify(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    if !would_any(at, len) {
        return;
    }
    soft_count(SN_WOULD_READS, 1);
    soft_count(SN_WOULD_BYTES, len as u64);
    static WINDOW: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
    let now = crate::host::now_ms() / 1000;
    if WINDOW[0].swap(now, Relaxed) != now {
        WINDOW[1].store(0, Relaxed);
    }
    if WINDOW[1].fetch_add(len as u64, Relaxed) > 64 << 20 {
        return;
    }
    if let Some(hooks) = SOFT_HOOKS.get() {
        let (same, differ) = (hooks.verify)(at, len);
        soft_count(SN_SAME, same);
        soft_count(SN_DIFFER, differ);
        SOFT_TOTAL[1].fetch_add(differ, Relaxed);
    }
}

/// (verify) A write of ours or the kernel's into `[at, at + len)` that would have made a view in the books real
/// first.
pub(crate) fn soft_would_write(at: usize, len: usize) {
    if would_any(at, len) {
        soft_count(SN_WOULD_WRITES, 1);
    }
}

/// Makes the views in the books alone over `[at, at + len)` real ([`SoftViews::make_real`]), as `by` says;
/// whether one was. Read-only where the guards hold the block, decided under their lock. A fault only tries
/// that lock (the thread that faulted may hold it): busy, the view is made real read-only and noted
/// ([`SOFT_RO`]). Every other caller waits for it, and must not hold it: a write of ours whose view came
/// read-only with nobody to open it would be a kernel write lost in silence.
pub fn soft_make_real(at: usize, len: usize, by: u8) -> bool {
    if !soft_any(at, len) {
        return false;
    }
    let Some(hooks) = SOFT_HOOKS.get() else {
        return false;
    };
    let held = |g: &Guards, block: usize| g.protected.contains(&block);
    if by != SOFT_BY_TITLE_FAULT && by != SOFT_BY_OUR_FAULT {
        let g = guards();
        return (hooks.make_real)(at, len, &|block| held(&g, block), by);
    }
    match GUARDS.try_lock() {
        Ok(g) => (hooks.make_real)(at, len, &|block| held(&g, block), by),
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let g = e.into_inner();
            (hooks.make_real)(at, len, &|block| held(&g, block), by)
        }
        Err(std::sync::TryLockError::WouldBlock) => (hooks.make_real)(
            at,
            len,
            &|block| {
                SOFT_RO_ANY.store(true, std::sync::atomic::Ordering::SeqCst);
                SOFT_RO.set(block);
                soft_count(SN_RO, 1);
                true
            },
            by,
        ),
    }
}

/// Blocks of `[start, end)` made real read-only for want of the guards' lock ([`SOFT_RO`]) that the guards do
/// not hold: read-write, as they would have been made. `g`: the guards' lock, held, so that no guard of them is
/// being made meanwhile.
fn soft_ro_open(g: &Guards, start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !SOFT_RO_ANY.load(std::sync::atomic::Ordering::Relaxed) || start >= end {
        return;
    }
    let (mut from, last) = (start / BLOCK, end.div_ceil(BLOCK));
    while let Some(block) = SOFT_RO.next_set(from, last) {
        from = block + 1;
        if g.protected.contains(&block) || !SOFT_RO.take(block) {
            continue;
        }
        let mut old = 0;
        // SAFETY: a view the runtime mapped read-only for us; only its protection changes.
        if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0 {
            soft_count(SN_RO_OPENED, 1);
        }
    }
}

/// Our own image, first byte and end: a fault at an instruction in it is a touch of ours, any other the
/// title's or a host library's. Read where the fault case is registered, not in it.
fn own_image() -> (usize, usize) {
    static IMAGE: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *IMAGE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW,
        };
        use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut module = std::ptr::null_mut();
        let mut info = MODULEINFO { lpBaseOfDll: std::ptr::null_mut(), SizeOfImage: 0, EntryPoint: std::ptr::null_mut() };
        // SAFETY: looks up the module that holds this function, no reference taken, and asks its size.
        let found = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                own_image as *const () as *const u16,
                &mut module,
            ) != 0
                && K32GetModuleInformation(GetCurrentProcess(), module, &mut info, size_of::<MODULEINFO>() as u32) != 0
        };
        if !found {
            return (0, 0);
        }
        let base = info.lpBaseOfDll as usize;
        (base, base + info.SizeOfImage as usize)
    })
}

/// Registers the fault case of `VICTORY_SOFT_VIEWS`, once, ahead of every other handler of ours: a touch of a
/// view in the runtime's books alone, any kind and anyone's, has the view made real and is made again. First,
/// so that nothing takes it for memory that is not there: the handler of the copies in place
/// (`crate::plaincopy`) would end its copy and send it to the kernel's, and the guards' ([`install`]) knows
/// writes only. Both register once, at the front of the line, whenever they are first needed; they are made to
/// register here, before this one goes in front of them.
fn soft_install() {
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_soft(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        if !soft_any(at, 1) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (base, end) = own_image();
        let by = if (base..end).contains(&(r.ExceptionAddress as usize)) { SOFT_BY_OUR_FAULT } else { SOFT_BY_TITLE_FAULT };
        // Made real now, or by another thread's fault since this one faulted (its bit was still set when
        // this thread looked): the access is made again. If it then faults for another reason (a write to a
        // guarded view), its bit is clear and the fault is the guards'.
        if soft_make_real(at, 1, by) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // (Not made real here. Made again only a few times for one address: a thread that would fault there
        // for ever is better handed on, to be reported.)
        thread_local! {
            static AGAIN: std::cell::Cell<(usize, u32)> = const { std::cell::Cell::new((0, 0)) };
        }
        let times = AGAIN.with(|again| {
            let (last, n) = again.get();
            let n = if last == at { n + 1 } else { 1 };
            again.set((at, n));
            n
        });
        if times <= 16 && mapped(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        EXCEPTION_CONTINUE_SEARCH
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        install();
        crate::plaincopy::install();
        own_image();
        // SAFETY: the handler only looks at the record it is given and at our own state; what it has mapped
        // is the runtime's own view.
        unsafe { AddVectoredExceptionHandler(1, Some(on_soft)) };
    });
}

/// Whether `at` is committed memory now.
fn mapped(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        let mut g = guards();
        if open(&mut g, at, at + 1) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            crate::framelog::add(crate::framelog::T::GuardFaults, 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // (`VICTORY_SOFT_VIEWS`) A view made real read-only for want of this lock ([`soft_make_real`]) that
        // the guards do not hold (`open` found nothing): read-write, as it would have been made. Under the
        // lock, so that no guard of it is being made meanwhile.
        if SOFT_RO_ANY.load(std::sync::atomic::Ordering::Relaxed) && SOFT_RO.take(at / BLOCK) {
            use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
            let mut old = 0;
            // SAFETY: a view the runtime mapped read-only for us; only its protection changes.
            if unsafe { VirtualProtect((at / BLOCK * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0 {
                soft_count(SN_RO_OPENED, 1);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // The switch is read here, not first in the handler ([`open`] asks
    // it): reading the environment allocates.
    light_kept();
    // (So is `VICTORY_GUARD_OPEN`: the handler opens blocks, and their bits go with them.)
    guard_open_mode();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // (Not empty by rule: the journal is the process's and keeps what
        // was written at an address for good, and a fresh allocation can
        // land where another test's freed one stood; that failed this test
        // now and then. Nothing written since the allocation is new.)
        let (asked, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, at)| at < asked), "a fresh allocation has no page written at this asking");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new: Vec<(usize, u64)> = after.iter().copied().filter(|entry| !before.contains(entry)).collect();
        assert_eq!(new, [(p / PAGE + 1, now)], "the written page, and no other, is new at this asking");
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// `VICTORY_MERGE_PIECES`: the journal names a page's written 4 KiB pages only where they are everything
    /// written since a copy took the page: the kernel's last asking found them, and nothing found the page written
    /// between the copy's taking and that asking.
    #[test]
    fn written_pieces_are_given_only_where_they_are_all_that_was_written() {
        TEST_MERGE_PIECES.set(Some(1));
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let (start, end, page) = (p, p + 2 * PAGE, p / PAGE);
        // SAFETY: committed pages of ours.
        let write = |piece: usize| unsafe { ((p + piece * KERNEL_PAGE + 8) as *mut u8).write(1) };
        // A copy takes the page at this asking: nothing of it is written after.
        let (taken, _) = writes(start, end, false).expect("watched");
        assert_eq!(written_pieces(page, taken), None, "not written since the taking");
        // The title writes the page's 4 KiB pages 3 and 5; the next asking finds both.
        write(3);
        write(5);
        let (first, found) = writes(start, end, false).expect("watched");
        assert!(found.contains(&(page, first)));
        assert_eq!(written_pieces(page, taken), Some(1 << 3 | 1 << 5));
        // A copy that never took the page takes it whole; one that took it at that asking has nothing to take.
        assert_eq!(written_pieces(page, 0), None);
        assert_eq!(written_pieces(page, first), None);
        // 4 KiB page 9 is written and found by a later asking: a copy taken between the two askings has that one to
        // take; a copy taken before both takes the whole page (the journal no longer says what the first found).
        write(9);
        let (second, _) = writes(start, end, false).expect("watched");
        assert_eq!(written_pieces(page, first), Some(1 << 9));
        assert_eq!(written_pieces(page, taken), None);
        // A write the journal hears of by the page alone (ours, through a view of our own): the whole page.
        let (_, own) = wrote_own(page, &[]);
        assert_eq!(written_pieces(page, second), None);
        // After it the kernel finds 4 KiB page 1: a copy that took the page at our own write has that one to take,
        // an older copy the whole page (our write came between).
        write(1);
        let (third, _) = writes(start, end, false).expect("watched");
        assert!(third > own);
        assert_eq!(written_pieces(page, own), Some(1 << 1));
        assert_eq!(written_pieces(page, second), None);
        // The second 64 KiB page was never written.
        assert_eq!(written_pieces(page + 1, taken), None);
        // `=check`: the journal answers as with `=1` (the look then stays whole and holds what it finds against it).
        TEST_MERGE_PIECES.set(Some(2));
        assert!(merge_pieces() && merge_pieces_check());
        assert_eq!(written_pieces(page, own), Some(1 << 1));
        // The kernel holds a 4 KiB page as written from its write until the next asking, and says so without a reset.
        assert_eq!(written_since(p + 2 * KERNEL_PAGE), Some(false));
        write(2);
        assert_eq!(written_since(p + 2 * KERNEL_PAGE + 100), Some(true));
        assert_eq!(written_since(p + 2 * KERNEL_PAGE + 100), Some(true), "asked without a reset");
        assert_eq!(written_since(p + 6 * KERNEL_PAGE), Some(false));
        let plain = vec![0u8; PAGE];
        assert_eq!(written_since(plain.as_ptr() as usize), None, "memory that is not write-watched");
        // Without the switch: never.
        TEST_MERGE_PIECES.set(Some(0));
        assert!(!merge_pieces() && !merge_pieces_check());
        assert_eq!(written_pieces(page, own), None);
        TEST_MERGE_PIECES.set(None);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// With a note kept ([`absent_once`]): a block Windows said is
    /// uncommitted is not asked about again until the note is old, so what
    /// appears there without a word is seen that much later; what the
    /// runtime tells of is seen at once; and with no note kept (`keep` 0)
    /// everything is seen at the next asking, as before.
    #[test]
    fn a_block_noted_uncommitted_is_asked_about_again_only_when_its_note_is_old() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of four blocks and a pagefile
        // section of four, as the runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (4 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let (from, to) = (p, p + 4 * BLOCK);
        const KEEP: u64 = 100;
        let first = map(0);
        let all: Vec<usize> = (0..4).flat_map(pages).collect();
        assert_eq!(guard_at(from, to, 1_000, KEEP), Some(all), "the first asking takes every block");
        assert_eq!(guard_at(from, to, 1_000, KEEP), Some(Vec::new()), "blocks 1 to 3 are noted uncommitted");
        // Mapped without a word to the guards.
        let second = map(1);
        assert_eq!(guard_at(from, to, 1_050, KEEP), Some(Vec::new()), "the note is 50 ms old: Windows is not asked");
        assert_eq!(guard_at(from, to, 1_100, KEEP), Some(pages(1).collect()), "the note is old: the block is found");
        assert_eq!(guard_at(from, to, 1_100, KEEP), Some(Vec::new()));
        // Mapped and told, as the runtime does: seen at once, note or not.
        let third = map(2);
        title_memory_remapped(p + 2 * BLOCK, BLOCK);
        assert_eq!(guard_at(from, to, 1_101, KEEP), Some(pages(2).collect()));
        // No note kept: a block mapped without a word is found at the next
        // asking, though its note is one millisecond old.
        let fourth = map(3);
        assert_eq!(guard_at(from, to, 1_101, 0), Some(pages(3).collect()));
        assert_eq!(guard_at(from, to, 1_101, KEEP), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            for view in [first, second, third, fourth] {
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            for block in 0..4 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 4 * BLOCK);
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// The tests of the light refresh take turns: they read its counts,
    /// which no other test moves (the switch is not set in tests, so
    /// [`writes`] itself keeps no bits and asks none).
    fn light_turn() -> std::sync::MutexGuard<'static, ()> {
        static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Askings answered by the bits, and askings that went to the guards.
    fn light_counts() -> [u64; 2] {
        [0, 1].map(|i| LIGHT_ASKS[i].load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Whether `[start, end)` is known by its bits.
    fn known(start: usize, end: usize) -> bool {
        published(&JOURNAL.lock().unwrap_or_else(|e| e.into_inner()), start, end)
    }

    /// The pages of an answer of [`writes`] written after the asking `since`.
    fn since(since: u64, written: Vec<(usize, u64)>) -> Vec<usize> {
        written.into_iter().filter(|w| w.1 > since).map(|w| w.0).collect()
    }

    /// The asking that makes blocks clean gives them their bits; the next
    /// one is answered by them, and the guards are not asked. A write takes
    /// the written block's bit, through the guarded view or through another
    /// view of the same pages, and the next asking reports it.
    #[test]
    fn a_range_is_known_by_its_bits_until_a_write() {
        let _turn = light_turn();
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |block: usize| (one + block * BLOCK) / PAGE;
        assert!(!known(one, one + SIZE), "nothing asked yet");
        // The first asking takes every block in, read-only and clean.
        let (first, all) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(all, [(pages(0), first), (pages(1), first), (pages(2), first)]);
        assert!(known(one, one + SIZE), "made clean and noted");
        // The second is answered by the bits.
        let before = light_counts();
        let (second, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(second > first);
        assert!(since(first, written).is_empty(), "nothing written");
        assert_eq!(light_counts(), [before[0] + 1, before[1]], "the guards were not asked");
        // A write to the guarded view faults: the handler takes the bit.
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(!known(one, one + SIZE));
        assert!(known(one, one + BLOCK) && known(one + 2 * BLOCK, one + SIZE), "the blocks beside it keep theirs");
        let before = light_counts();
        let (third, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(second, written), [pages(1)]);
        assert_eq!(light_counts(), [before[0], before[1] + 1], "the guards were asked");
        assert!(known(one, one + SIZE), "guarded again and noted");
        // A write through the other view of the same pages takes it too.
        // SAFETY: the second view, as above.
        unsafe { ((two + 2 * BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(!known(one + 2 * BLOCK, one + SIZE), "written through another view");
        assert!(known(one, one + 2 * BLOCK));
        let (fourth, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(third, written), [pages(2)]);
        // A write of ours that is told of (`writing`) does as well.
        writing(one + 8, 8);
        assert!(!known(one, one + BLOCK));
        let (_, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(fourth, written), [pages(0)]);
        assert!(known(one, one + SIZE));
        // What the runtime maps anew is not known.
        title_memory_remapped(one + BLOCK, BLOCK);
        assert!(!known(one + BLOCK, one + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// `VICTORY_LIGHT_REFRESH=alt`: in the phase without, the bits are not
    /// asked, and they are kept: what is written in that phase, asked about
    /// in it or not, is reported by the first asking of the phase with.
    /// With the switch off no bit is ever set.
    #[test]
    fn bits_kept_through_a_phase_that_does_not_ask_them_are_true_in_the_next() {
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |block: usize| (one + block * BLOCK) / PAGE;
        // With: taken in, then known by its bits.
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(known(one, one + SIZE));
        // Without: the bits are there and are not asked.
        let before = light_counts();
        let (second, written) = writes_as(one, one + SIZE, true, 1).expect("a view");
        assert!(since(first, written).is_empty());
        assert_eq!(light_counts(), [before[0], before[1] + 1], "without: the guards answer");
        // Written in the phase without: the fault takes the bit all the
        // same, and that phase's asking gives it back.
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + 8) as *mut u8).write_volatile(1) };
        assert!(!known(one, one + BLOCK));
        let (third, written) = writes_as(one, one + SIZE, true, 1).expect("a view");
        assert_eq!(since(second, written), [pages(0)]);
        assert!(known(one, one + SIZE));
        // Written again in the phase without, through the other view, and
        // not asked about until the phase with: its first asking goes to
        // the guards and reports it.
        // SAFETY: the second view, as above.
        unsafe { ((two + BLOCK + 8) as *mut u8).write_volatile(1) };
        let before = light_counts();
        let (fourth, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(third, written), [pages(1)], "a bit from before the phase without was trusted");
        assert_eq!(light_counts(), [before[0], before[1] + 1]);
        let before = light_counts();
        let (fifth, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(since(fourth, written).is_empty());
        assert_eq!(light_counts(), [before[0] + 1, before[1]]);
        // The switch off: a write still takes the bit, the asking sets none
        // and counts nothing.
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write_volatile(2) };
        let before = light_counts();
        let (_, written) = writes_as(one, one + SIZE, true, 0).expect("a view");
        assert_eq!(since(fifth, written), [pages(0)]);
        assert_eq!(light_counts(), before);
        assert!(!known(one, one + BLOCK), "off: no bit is set");
        drop_views(section, &[one, two], SIZE);
    }

    /// A range with unmapped blocks is not known by its bits while its
    /// holes are asked about at every asking. Noted for good, a hole that
    /// lies in a placeholder is; then nothing is asked until the runtime
    /// tells of the block, or the look at the holes finds it filled. A
    /// hole in an ordinary reservation is never known by a bit, and its
    /// note grows old.
    #[test]
    fn holes_are_known_by_their_bits_only_when_noted_for_good() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let _turn = light_turn();
        // SAFETY: a fresh placeholder of four blocks and a pagefile
        // section of four, as the runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (4 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE;
        let (from, to) = (p, p + 4 * BLOCK);
        let first = map(0);
        assert!(placeholder(p / BLOCK + 1) && placeholder(p / BLOCK + 3), "what is left of the placeholder");
        assert!(!placeholder(p / BLOCK), "a view is none");
        // The first asking takes every block; blocks 1 to 3 are unmapped.
        let (one, all) = writes_as(from, to, true, 2).expect("a view");
        assert_eq!(since(one - 1, all), [pages(0), pages(1), pages(2), pages(3)]);
        assert!(known(p, p + BLOCK) && !known(from, to));
        // Their notes are not for good (no switch says so here): each
        // asking goes to the guards, which ask Windows.
        let before = light_counts();
        let (two, written) = writes_as(from, to, true, 2).expect("a view");
        assert!(since(one, written).is_empty());
        assert_eq!(light_counts(), [before[0], before[1] + 1]);
        assert!(!known(from, to), "a hole not noted for good has no bit");
        // Noted for good, as with `VICTORY_ABSENT_MS=told`, and looked at
        // as the asking after the notes does.
        assert_eq!(guard_at(from, to, 1, u64::MAX), Some(Vec::new()));
        publish(&JOURNAL.lock().unwrap_or_else(|e| e.into_inner()), &[], from, to, true);
        assert!(known(from, to), "holes in a placeholder, noted for good");
        let before = light_counts();
        let (three, written) = writes_as(from, to, true, 2).expect("a view");
        assert!(since(two, written).is_empty());
        assert_eq!(light_counts(), [before[0] + 1, before[1]], "answered by the bits, holes and all");
        // Mapped without a word: not seen, as with the notes alone ...
        let second = map(1);
        let (four, written) = writes_as(from, to, true, 2).expect("a view");
        assert!(since(three, written).is_empty(), "nothing is asked about a hole known by its bit");
        // ... until the look at the holes comes by (it goes round, and
        // waits its turn while another test changes a mapping).
        for _ in 0..2000 {
            if !known(p + BLOCK, p + 2 * BLOCK) {
                break;
            }
            look_at_holes(usize::MAX);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(!known(p + BLOCK, p + 2 * BLOCK), "found filled");
        assert!(known(p + 2 * BLOCK, to), "the holes beside it are holes still");
        let (five, written) = writes_as(from, to, true, 2).expect("a view");
        assert_eq!(since(four, written), [pages(1)]);
        assert!(known(from, to));
        // Mapped and told, as the runtime does: the bit goes at once.
        let third = map(2);
        title_memory_remapped(p + 2 * BLOCK, BLOCK);
        assert!(!known(p + 2 * BLOCK, p + 3 * BLOCK));
        let (_, written) = writes_as(from, to, true, 2).expect("a view");
        assert_eq!(since(five, written), [pages(2)]);
        // A hole in an ordinary reservation, noted for good all the same:
        // anybody can commit it with no word to us, so it gets no bit.
        // SAFETY: a fresh reservation of one block, released below.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(plain, 0);
        assert!(!placeholder(plain / BLOCK));
        assert_eq!(guard_at(plain, plain + BLOCK, 1, u64::MAX), Some(vec![plain / PAGE]));
        assert_eq!(guard_at(plain, plain + BLOCK, 2, u64::MAX), Some(Vec::new()), "noted");
        publish(&JOURNAL.lock().unwrap_or_else(|e| e.into_inner()), &[], plain, plain + BLOCK, true);
        assert!(!known(plain, plain + BLOCK));
        // Nor does its note live for good: committed with no word, it is
        // found when the note is old.
        // SAFETY: the reservation made above.
        let committed = unsafe { VirtualAlloc(plain as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed as usize, plain);
        assert_eq!(guard_at(plain, plain + BLOCK, 50, u64::MAX), Some(Vec::new()), "the note is 48 ms old");
        assert_eq!(guard_at(plain, plain + BLOCK, 2 + UNSURE_MS, u64::MAX), Some(vec![plain / PAGE]), "the note is old");
        title_memory_remapped(plain, BLOCK);
        // SAFETY: our views, placeholder and reservation.
        unsafe {
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
            for view in [first, second, third] {
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            for block in 0..4 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 4 * BLOCK);
    }

    /// A copy has nothing new to take of a range known by its bits when it
    /// took every page of it after the page's last noted write, and that is
    /// known with nothing asked.
    #[test]
    fn a_copy_that_holds_every_noted_write_has_nothing_new() {
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let base = one / PAGE;
        assert!(!nothing_noted(one, one + SIZE, base, &[1, 1]), "never asked about: something would have to be asked");
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        let before = light_counts();
        assert!(nothing_noted(one, one + SIZE, base, &[first, first]), "both pages taken at the asking that found them");
        assert_eq!(light_counts(), [before[0] + 1, before[1]]);
        assert!(!nothing_noted(one, one + SIZE, base, &[first, first - 1]), "a page taken before its write was found");
        assert!(!nothing_noted(one, one + SIZE, base, &[first, 0]), "a page never taken");
        assert!(!nothing_noted(one, one + SIZE, base + 1, &[first, first]), "a range the copy's notes do not hold");
        assert!(!nothing_noted(one, one + SIZE, base, &[first]));
        assert!(!nothing_noted(one, one, base, &[first, first]), "no range");
        // Written: the block's bit is gone, and something must be asked.
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(!nothing_noted(one, one + SIZE, base, &[first, first]));
        assert!(nothing_noted(one, one + BLOCK, base, &[first, first]), "the block beside it is as it was");
        let (second, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(!nothing_noted(one, one + SIZE, base, &[first, first]), "the journal has the write");
        assert!(nothing_noted(one, one + SIZE, base, &[first, second]));
        drop_views(section, &[one, two], SIZE);
    }

    /// `VICTORY_JOURNAL_TABLES`: the "nothing new?" answer is the same from the journal's tables as from its tree,
    /// for tables made from the tree when first asked for and kept in step by notes made with the switch off.
    #[test]
    fn nothing_new_is_answered_the_same_from_the_tables() {
        use std::sync::atomic::Ordering::Relaxed;
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let base = one / PAGE;
        let differences = || [3, 4, 5].map(|i| JOURNAL_TABLES[i].load(Relaxed));
        let before = differences();
        // Noted with the switch off: the tree alone has it.
        TEST_JOURNAL_TABLES.set(Some(0));
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        for mode in [1, 2] {
            TEST_JOURNAL_TABLES.set(Some(mode));
            assert!(nothing_noted(one, one + SIZE, base, &[first, first]), "mode {mode}: both pages taken at the asking that found them");
            assert!(!nothing_noted(one, one + SIZE, base, &[first, first - 1]), "mode {mode}: a page taken before its write was found");
            assert!(!nothing_noted(one, one + SIZE, base, &[first, 0]), "mode {mode}: a page never taken");
        }
        // A write found with the switch off again: the tables follow.
        TEST_JOURNAL_TABLES.set(Some(0));
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        let (second, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        for mode in [1, 2] {
            TEST_JOURNAL_TABLES.set(Some(mode));
            assert!(!nothing_noted(one, one + SIZE, base, &[first, first]), "mode {mode}: the journal has the write");
            assert!(nothing_noted(one, one + SIZE, base, &[first, second]), "mode {mode}");
        }
        assert_eq!(differences(), before, "the tables' answers were the tree's");
        TEST_JOURNAL_TABLES.set(None);
        drop_views(section, &[one, two], SIZE);
    }

    /// `VICTORY_JOURNAL_TABLES`: a refresh is given the pages its copy has to hear of and no others, across tables
    /// and from tables made late, and the copy then takes the same pages as with the tree's whole list.
    #[test]
    fn the_tables_give_a_copy_the_pages_it_has_to_hear_of() {
        use crate::shadow::{ECHO_BIT, page_stale};
        use std::sync::atomic::Ordering::Relaxed;
        const PAGES: usize = 600;
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let (start, end, base) = (p, p + PAGES * PAGE, p / PAGE);
        // SAFETY: committed pages of ours.
        let write = |page: usize| unsafe { ((p + page * PAGE + 8) as *mut u8).write(1) };
        // The pages a copy with the notes `copied` takes, by `crate::shadow`'s rule, given a list of last writes.
        let takes = |list: &[(usize, u64)], copied: &[u64]| -> Vec<usize> {
            (0..PAGES)
                .filter(|&k| {
                    let write = list.binary_search_by_key(&(base + k), |&(q, _)| q).map_or(0, |i| list[i].1);
                    page_stale(copied[k], write)
                })
                .collect()
        };
        let differences = || [3, 4, 5].map(|i| JOURNAL_TABLES[i].load(Relaxed));
        let before = differences();
        // With the switch off, so that the tree alone has them: an asking, then five pages written and found.
        TEST_JOURNAL_TABLES.set(Some(0));
        let (a0, _) = writes(start, end, false).expect("watched");
        for page in [0, 255, 256, 300, 599] {
            write(page);
        }
        let (a1, whole) = writes(start, end, false).expect("watched");
        // A copy that took every page at the first asking, but page 300 never, and page 599 by an echo of the second.
        let mut copied = vec![a0; PAGES];
        copied[300] = 0;
        copied[599] = a1 | ECHO_BIT;
        for mode in [1, 2] {
            TEST_JOURNAL_TABLES.set(Some(mode));
            let list = newer(start, end, base, &copied);
            assert_eq!(list, [(base, a1), (base + 255, a1), (base + 256, a1), (base + 599, a1)], "mode {mode}");
            assert_eq!(takes(&list, &copied), [0, 255, 256, 300], "mode {mode}");
            assert_eq!(takes(&list, &copied), takes(&whole, &copied), "mode {mode}");
        }
        // The copy takes them. With the switch off again page 7 is written and found: the tables follow.
        for k in [0, 255, 256, 300] {
            copied[k] = a1;
        }
        TEST_JOURNAL_TABLES.set(Some(0));
        write(7);
        let (a2, whole) = writes(start, end, false).expect("watched");
        for mode in [1, 2] {
            TEST_JOURNAL_TABLES.set(Some(mode));
            let list = newer(start, end, base, &copied);
            assert_eq!(list, [(base + 7, a2), (base + 599, a1)], "mode {mode}");
            assert_eq!(takes(&list, &copied), [7], "mode {mode}");
            assert_eq!(takes(&list, &copied), takes(&whole, &copied), "mode {mode}");
            // Parts of the range, starting and ending inside tables.
            assert_eq!(newer(start + 5 * PAGE, start + 300 * PAGE, base, &copied), [(base + 7, a2)], "mode {mode}");
            assert!(newer(start + 8 * PAGE, start + 599 * PAGE, base, &copied).is_empty(), "mode {mode}");
        }
        // The asking alone finds a write and notes it, in the tree and in the tables.
        TEST_JOURNAL_TABLES.set(Some(1));
        write(511);
        let a3 = asking(start, end, false).expect("watched");
        assert!(a3 > a2);
        assert_eq!(newer(start + 500 * PAGE, start + 520 * PAGE, base, &copied), [(base + 511, a3)]);
        // A write of ours, noted by the page alone, reaches its table too.
        let (_, own) = wrote_own(base + 400, &[]);
        assert_eq!(newer(start + 399 * PAGE, start + 402 * PAGE, base, &copied), [(base + 400, own)]);
        TEST_JOURNAL_TABLES.set(Some(2));
        assert_eq!(newer(start, end, base, &copied).len(), 4);
        assert_eq!(differences(), before, "the tables' answers were the tree's");
        TEST_JOURNAL_TABLES.set(None);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: Bits = Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        BITS.set(1 << 40);
        BITS.clear(1 << 40);
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(all(test, windows))]
mod guard_open_tests {
    use super::{BLOCK, Bits, CLEAN_BITS, GUARD_OPEN, PAGE, TEST_GUARD_OPEN, guard, title_memory_remapped};
    use std::sync::atomic::Ordering::Relaxed;

    /// The blocks without a bit are found in order, over words and pieces of the bits, as a set says they are.
    #[test]
    fn the_blocks_without_a_bit_are_the_ones_not_set() {
        let bits = Box::new(Bits::new());
        let mut set = std::collections::BTreeSet::new();
        // A range across two words, one across two pieces of 4 GiB (65,536 blocks each), and a block far away.
        let spans = [(100usize, 300usize), (65_536 * 3 - 70, 65_536 * 3 + 90), (1usize << 30, (1 << 30) + 1)];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for turn in 0..4000 {
            let (first, last) = spans[turn % 3];
            let block = first + (next() as usize) % (last - first);
            if next() % 3 == 0 {
                bits.clear(block);
                set.remove(&block);
            } else {
                bits.set(block);
                set.insert(block);
            }
            if turn % 50 == 0 {
                for &(first, last) in &spans {
                    for (a, b) in [(first, last), (first + 7, last - 3), (first.saturating_sub(40), last + 40)] {
                        if a >= b {
                            continue;
                        }
                        let mut unset = Vec::new();
                        bits.unset_in(a, b, &mut unset);
                        let model: Vec<usize> = (a..b).filter(|block| !set.contains(block)).collect();
                        assert_eq!(unset, model, "blocks {a}..{b} at turn {turn}");
                    }
                }
            }
        }
        let mut none = Vec::new();
        bits.unset_in(500, 500, &mut none);
        assert!(none.is_empty());
    }

    /// The guards asked about a view by each way give the same written pages after the same writes; with `=check`
    /// the bits name the blocks the set names, and a bit that is wrong is counted.
    #[test]
    fn an_asking_by_the_open_blocks_finds_what_the_walk_of_all_finds() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        };
        const BLOCKS: usize = 200;
        let mut answers: Vec<Vec<Option<Vec<usize>>>> = Vec::new();
        for mode in [0u8, 2, 1] {
            TEST_GUARD_OPEN.set(Some(mode));
            // SAFETY: a pagefile section of `BLOCKS` blocks, mapped read-write.
            let view = unsafe {
                let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * BLOCK) as u32, std::ptr::null());
                assert!(!section.is_null());
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCKS * BLOCK).Value as usize
            };
            assert_ne!(view, 0);
            let write = |block: usize| {
                // SAFETY: a byte of our view; a block the guards made read-only is opened by their handler.
                unsafe { ((view + block * BLOCK + 9) as *mut u8).write_volatile(block as u8) };
            };
            let pages = |blocks: &[usize]| Some(blocks.iter().map(|b| view / PAGE + b).collect::<Vec<usize>>());
            let differing = GUARD_OPEN[3].load(Relaxed);
            let mut got = Vec::new();
            // All of it is new to the guards; then nothing is.
            got.push(guard(view, view + BLOCKS * BLOCK));
            assert_eq!(got[0], pages(&(0..BLOCKS).collect::<Vec<_>>()));
            got.push(guard(view, view + BLOCKS * BLOCK));
            assert_eq!(got[1], pages(&[]));
            // Blocks apart, blocks in a row, the first and the last, across a word of the bits.
            for block in [2, 5, 62, 63, 64, 65, 130, BLOCKS - 1] {
                write(block);
            }
            got.push(guard(view, view + BLOCKS * BLOCK));
            assert_eq!(got[2], pages(&[2, 5, 62, 63, 64, 65, 130, BLOCKS - 1]));
            // A part of the view: what was written outside it stays for the asking that holds it.
            for block in [0, 70, 71, 150] {
                write(block);
            }
            got.push(guard(view + 60 * BLOCK, view + 100 * BLOCK));
            assert_eq!(got[3], pages(&[70, 71]));
            got.push(guard(view, view + BLOCKS * BLOCK));
            assert_eq!(got[4], pages(&[0, 150]));
            got.push(guard(view, view + BLOCKS * BLOCK));
            assert_eq!(got[5], pages(&[]));
            if mode == 2 {
                assert_eq!(GUARD_OPEN[3].load(Relaxed), differing, "the bits name the blocks the set names");
                // A bit made wrong by hand: the asking still goes by the set, and the difference is counted.
                CLEAN_BITS.clear(view / BLOCK + 33);
                assert_eq!(guard(view, view + BLOCKS * BLOCK), pages(&[]));
                assert_eq!(GUARD_OPEN[3].load(Relaxed), differing + 1);
                CLEAN_BITS.set(view / BLOCK + 33);
            }
            answers.push(got);
            // SAFETY: our view.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
            title_memory_remapped(view, BLOCKS * BLOCK);
            let mut left = Vec::new();
            CLEAN_BITS.unset_in(view / BLOCK, view / BLOCK + BLOCKS, &mut left);
            assert_eq!(left.len(), BLOCKS, "no bit is left for memory the runtime remapped");
        }
        // (Page numbers are of each run's own view: the runs are held against what they should find above.)
        assert_eq!(answers.len(), 3);
        TEST_GUARD_OPEN.set(None);
    }
}

/// `VICTORY_SOFT_VIEWS`: a runtime that keeps views in its books alone, for tests: one set of hooks for the test
/// process, over real sections and placeholders (the runtime's own books are tested with it, `victory-hle`
/// `xmem`). The tests keep to memory of their own; they share the handlers and the guards' lock, and are run
/// one after the other (`--test-threads=1`), as the suite is.
#[cfg(test)]
mod soft_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
        MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, PAGE_READONLY,
        PAGE_READWRITE, UnmapViewOfFile, UnmapViewOfFile2, VirtualAlloc2, VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// What the test runtime keeps in its books alone: address, section, offset in it, and where the page's
    /// bytes are (a view of our own of the section, as the runtime's standing view).
    static IN_BOOKS: Mutex<Vec<(usize, usize, u64, usize)>> = Mutex::new(Vec::new());
    /// (verify) Views mapped for real that would be kept: address, and where the books would read the page.
    static WOULD_BE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    fn in_books() -> std::sync::MutexGuard<'static, Vec<(usize, usize, u64, usize)>> {
        IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn would_be() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
        WOULD_BE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The test runtime's hooks, registered once.
    fn books() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            use_soft_views(SoftViews {
                read: |at, to, len| {
                    let books = in_books();
                    if let Some(&(base, _, _, bytes)) = books.iter().find(|v| (v.0..v.0 + BLOCK).contains(&at)) {
                        let n = (base + BLOCK - at).min(len);
                        // SAFETY: our view of the page, and room for `len` bytes.
                        unsafe { std::ptr::copy_nonoverlapping((bytes + at - base) as *const u8, to, n) };
                        return (true, n);
                    }
                    let next = books.iter().map(|v| v.0).filter(|&base| base > at).min();
                    (false, next.map_or(len, |next| (next - at).min(len)))
                },
                make_real: |at, len, read_only, _| {
                    let mut books = in_books();
                    let mut any = false;
                    books.retain(|&(base, section, offset, _)| {
                        if base + BLOCK <= at || base >= at + len.max(1) {
                            return true;
                        }
                        let map = || {
                            // SAFETY: the section over the view's placeholder; acts only on a placeholder.
                            unsafe {
                                MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    base as _,
                                    offset,
                                    BLOCK,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                )
                            }
                            .Value as usize
                                == base
                        };
                        // As the runtime: the block's own placeholder is cut out only if mapping fails.
                        // SAFETY: acts only on a placeholder.
                        if !map() && (unsafe { VirtualFree(base as _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 || !map()) {
                            return true;
                        }
                        if read_only(base / BLOCK) {
                            let mut old = 0;
                            // SAFETY: the view just mapped.
                            unsafe { VirtualProtect(base as _, BLOCK, PAGE_READONLY, &mut old) };
                        }
                        soft_view_real(base, BLOCK);
                        any = true;
                        false
                    });
                    any
                },
                holds: |at, len| in_books().iter().any(|v| v.0 + BLOCK > at && v.0 < at + len.max(1)),
                verify: |at, len| {
                    let (mut same, mut differ) = (0, 0);
                    for &(base, bytes) in would_be().iter() {
                        if base + BLOCK <= at || base >= at + len {
                            continue;
                        }
                        // SAFETY: a view mapped for real and our view of the page the books would read.
                        let (here, there) = unsafe {
                            (std::slice::from_raw_parts(base as *const u8, BLOCK), std::slice::from_raw_parts(bytes as *const u8, BLOCK))
                        };
                        if here == there {
                            same += 1;
                        } else {
                            differ += 1;
                        }
                    }
                    (same, differ)
                },
            });
        });
    }

    /// What byte `i` of a scene's section holds.
    fn pattern(i: usize) -> u8 {
        (i / 7 + i / BLOCK * 3) as u8
    }

    /// A pagefile section of `blocks` blocks filled with [`pattern`], a view of our own of all of it, and a
    /// placeholder of as many blocks with nothing cut out of it: (section, our view, the placeholder).
    fn scene(blocks: usize) -> (usize, usize, usize) {
        let size = blocks * BLOCK;
        // SAFETY: a section and a view of our own, written inside the view; a fresh placeholder.
        unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, size as u32, std::ptr::null());
            assert!(!section.is_null());
            let ours = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, size).Value as usize;
            assert_ne!(ours, 0);
            for i in 0..size {
                ((ours + i) as *mut u8).write(pattern(i));
            }
            let hole = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(hole, 0);
            (section as usize, ours, hole)
        }
    }

    /// As the runtime keeps `[at, at + BLOCK)`, a view of `section` at `offset`, in its books alone and tells of
    /// it: no call to the host.
    fn keep(at: usize, section: usize, offset: usize, ours: usize) {
        soft_view_noted(at, BLOCK, &|| in_books().push((at, section, offset as u64, ours + offset)));
        crate::inplace::title_memory_view(at, BLOCK, section, offset as u64);
    }

    /// As the runtime maps `[at, at + BLOCK)`, a view of `section` at `offset`, for real and tells of it.
    fn map_real(at: usize, section: usize, offset: usize) {
        // SAFETY: cuts the block's placeholder out and maps the section's page there.
        let view = unsafe {
            VirtualFree(at as _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            MapViewOfFile3(
                section as _,
                GetCurrentProcess(),
                at as _,
                offset as u64,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, at);
        title_memory_remapped(at, BLOCK);
        crate::inplace::title_memory_view(at, BLOCK, section, offset as u64);
    }

    /// As the runtime lets the view at `at` go, in the books alone or mapped.
    fn let_go(at: usize) {
        let soft = {
            let mut books = in_books();
            let before = books.len();
            books.retain(|v| v.0 != at);
            books.len() != before
        };
        would_be().retain(|v| v.0 != at);
        soft_view_gone(at, BLOCK);
        soft_view_would(at, BLOCK, false);
        title_memory_remapped(at, BLOCK);
        if !soft {
            // SAFETY: a view mapped for the test; a placeholder again.
            unsafe { UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ }, MEM_PRESERVE_PLACEHOLDER) };
        }
    }

    /// The scene's section and our view of it go (its placeholder stays reserved: no later test gets its
    /// addresses).
    fn end(section: usize, ours: usize) {
        // SAFETY: our view and the section's last handle.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: ours as *mut _ });
            windows_sys::Win32::Foundation::CloseHandle(section as _);
        }
    }

    /// Our view of the scene's bytes `[from, from + n)`.
    fn held(ours: usize, from: usize, n: usize) -> &'static [u8] {
        // SAFETY: inside our view, for a test that ends before the view goes.
        unsafe { std::slice::from_raw_parts((ours + from) as *const u8, n) }
    }

    /// A view kept in the books alone: read from its page, there as far as a texture or a copy goes, guarded in
    /// the books (told once, then clean, never absent) with nothing mapped; made real read-only since it is
    /// guarded, a write through it faults, opens it and is reported; a direct read of the other one makes it
    /// real (read-only too, guarded) and reads the page.
    #[test]
    fn a_view_in_the_books_alone_is_read_guarded_and_made_real() {
        books();
        let (section, ours, soft) = scene(2);
        keep(soft, section, 0, ours);
        keep(soft + BLOCK, section, BLOCK, ours);
        // Read from the pages, across both views.
        let mut out = vec![0u8; 2 * BLOCK - 200];
        assert!(crate::host::read_into((soft + 100) as *const u8, &mut out));
        assert!(out.iter().enumerate().all(|(i, &b)| b == pattern(i + 100)));
        // There, as far as a texture or a copy goes.
        assert!(crate::texture::committed(soft as *const u8, 2 * BLOCK));
        assert_eq!(crate::texture::mapped_bytes(soft as *const u8, 2 * BLOCK), 2 * BLOCK as u64);
        // Guarded in the books: told once, then clean; never absent; nothing mapped for it.
        let blocks = vec![soft / BLOCK, soft / BLOCK + 1];
        assert_eq!(guard(soft, soft + 2 * BLOCK), Some(blocks));
        assert_eq!(guard(soft, soft + 2 * BLOCK), Some(Vec::new()));
        assert!(guards().absent.range(soft / BLOCK..soft / BLOCK + 2).next().is_none());
        assert!(soft_any(soft, BLOCK) && soft_any(soft + BLOCK, BLOCK) && !mapped(soft) && !mapped(soft + BLOCK));
        // A write of ours is coming: made real, read-only, as guarded.
        assert!(soft_make_real(soft, 1, SOFT_BY_OUR_WRITE));
        assert!(!soft_any(soft, BLOCK) && soft_any(soft + BLOCK, BLOCK));
        assert!(mapped(soft) && !writable(soft));
        // A write through it faults, opens it and is reported.
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((soft + 8) as *mut u8).write_volatile(0xee) };
        assert_eq!(guard(soft, soft + BLOCK), Some(vec![soft / BLOCK]));
        assert_eq!(held(ours, 8, 1), [0xee]);
        // A direct read of the other: the fault case makes it real and the read is made again.
        // SAFETY: made real by the read's fault.
        assert_eq!(unsafe { ((soft + BLOCK + 70) as *const u8).read_volatile() }, pattern(BLOCK + 70));
        assert!(!soft_any(soft, 2 * BLOCK));
        assert!(mapped(soft + BLOCK) && !writable(soft + BLOCK), "read-only: the guards hold it");
        // Still clean: nothing wrote it.
        assert_eq!(guard(soft + BLOCK, soft + 2 * BLOCK), Some(Vec::new()));
        let_go(soft);
        let_go(soft + BLOCK);
        end(section, ours);
    }

    /// A write to a view in the books that nothing guards: the fault case makes it real read-write, cutting its
    /// own placeholder out of the larger one only then, and the write lands; the guards then report it.
    #[test]
    fn a_write_to_a_view_in_the_books_makes_it_real_and_lands() {
        books();
        let (section, ours, at) = scene(3);
        keep(at + BLOCK, section, BLOCK, ours);
        // SAFETY: made real by the write's fault.
        unsafe { ((at + BLOCK + 5) as *mut u8).write_volatile(0x5a) };
        assert!(!soft_any(at + BLOCK, BLOCK) && writable(at + BLOCK));
        assert_eq!(held(ours, BLOCK + 5, 1), [0x5a]);
        // The blocks beside it are the placeholder's still.
        assert!(!mapped(at) && !mapped(at + 2 * BLOCK));
        assert_eq!(guard(at + BLOCK, at + 2 * BLOCK), Some(vec![at / BLOCK + 1]));
        let_go(at + BLOCK);
        end(section, ours);
    }

    /// The kernel's read fails on a view in the books and faults into nothing: reads of ours take such a view
    /// from the books, mapped memory from the kernel, and zeros only where nothing is; how much is there is
    /// answered right; the guards note the hole absent and the view never; and no view was met unserved.
    #[test]
    fn a_read_is_served_from_the_books_between_mapped_memory_and_a_hole() {
        books();
        let (section, ours, at) = scene(4);
        map_real(at, section, 0);
        keep(at + BLOCK, section, BLOCK, ours);
        // (The third block: nothing.)
        keep(at + 3 * BLOCK, section, 3 * BLOCK, ours);
        let missed = soft_view_totals()[0];
        // What is there, whole: mapped memory, then a view in the books.
        let mut out = vec![0u8; 2 * BLOCK];
        assert!(crate::host::read_into(at as *const u8, &mut out));
        assert!(out.iter().enumerate().all(|(i, &b)| b == pattern(i)));
        // Into the hole: not whole.
        let mut out = vec![0u8; 3 * BLOCK];
        assert!(!crate::host::read_into(at as *const u8, &mut out));
        // The copy stands the hole: zeros there and nowhere else.
        let mut out = vec![0xffu8; 4 * BLOCK];
        crate::host::copy_mapped(out.as_mut_ptr(), at as *const u8, out.len(), false);
        for (i, &b) in out.iter().enumerate() {
            let want = if (2 * BLOCK..3 * BLOCK).contains(&i) { 0 } else { pattern(i) };
            assert_eq!(b, want, "byte {i:#x}");
        }
        // A short one inside a view in the books, and one across the hole (the copy's way page by page).
        let mut out = vec![0u8; 1000];
        crate::host::copy_mapped(out.as_mut_ptr(), (at + 3 * BLOCK + 9) as *const u8, 1000, false);
        assert!(out.iter().enumerate().all(|(i, &b)| b == pattern(3 * BLOCK + 9 + i)));
        let mut out = vec![0xffu8; 1000];
        crate::host::copy_mapped(out.as_mut_ptr(), (at + 3 * BLOCK - 500) as *const u8, 1000, false);
        assert!(out[..500].iter().all(|&b| b == 0));
        assert!(out[500..].iter().enumerate().all(|(i, &b)| b == pattern(3 * BLOCK + i)));
        // How much is there: three blocks of four.
        assert_eq!(crate::texture::mapped_bytes(at as *const u8, 4 * BLOCK), 3 * BLOCK as u64);
        assert!(!crate::texture::committed(at as *const u8, 4 * BLOCK));
        assert!(crate::texture::committed((at + 3 * BLOCK) as *const u8, BLOCK));
        // The guards over the hole and the view after it: both told once; the hole noted absent, the view
        // guarded in the books.
        let first = at / BLOCK;
        assert_eq!(guard(at + 2 * BLOCK, at + 4 * BLOCK), Some(vec![first + 2, first + 3]));
        assert_eq!(guard(at + 2 * BLOCK, at + 4 * BLOCK), Some(Vec::new()));
        {
            let g = guards();
            assert!(g.absent.contains(&(first + 2)) && !g.absent.contains(&(first + 3)));
            assert!(g.protected.contains(&(first + 3)) && g.clean.contains(&(first + 3)));
        }
        // The views stayed in the books, and none was met unserved.
        assert!(soft_any(at + BLOCK, BLOCK) && soft_any(at + 3 * BLOCK, BLOCK));
        assert_eq!(soft_view_totals()[0], missed);
        let_go(at);
        let_go(at + BLOCK);
        let_go(at + 3 * BLOCK);
        title_memory_remapped(at + 2 * BLOCK, BLOCK);
        end(section, ours);
    }

    /// A write of ours into a view in the books (the kernel's, which faults into nothing) has the view made
    /// real first and lands: the copy-back's way, a block guarded in the books first, and a copy to a title
    /// destination.
    #[test]
    fn a_write_of_ours_into_a_view_in_the_books_lands() {
        books();
        let (section, ours, at) = scene(3);
        for k in 0..3 {
            keep(at + k * BLOCK, section, k * BLOCK, ours);
        }
        let bytes = [0xa1u8, 0xa2, 0xa3, 0xa4];
        // The copy-back's way: the guards opened, then the kernel's write.
        writing(at + 10, bytes.len());
        crate::host::write_mapped((at + 10) as *mut u8, bytes.as_ptr(), bytes.len());
        assert_eq!(held(ours, 10, 4), bytes);
        assert!(!soft_any(at, BLOCK) && writable(at));
        // Guarded in the books first: opened by `writing`, then made real read-write.
        assert_eq!(guard(at + BLOCK, at + 2 * BLOCK), Some(vec![at / BLOCK + 1]));
        writing(at + BLOCK + 10, bytes.len());
        crate::host::write_mapped((at + BLOCK + 10) as *mut u8, bytes.as_ptr(), bytes.len());
        assert_eq!(held(ours, BLOCK + 10, 4), bytes);
        assert_eq!(guard(at + BLOCK, at + 2 * BLOCK), Some(vec![at / BLOCK + 1]), "written since it was guarded");
        // A copy to a title destination (the title's own buffer copies), guarded in the books too.
        assert_eq!(guard(at + 2 * BLOCK, at + 3 * BLOCK), Some(vec![at / BLOCK + 2]));
        crate::host::copy_mapped((at + 2 * BLOCK + 10) as *mut u8, bytes.as_ptr(), bytes.len(), true);
        assert_eq!(held(ours, 2 * BLOCK + 10, 4), bytes);
        assert!(!soft_any(at, 3 * BLOCK));
        for k in 0..3 {
            let_go(at + k * BLOCK);
        }
        end(section, ours);
    }

    /// A view made real while another thread holds the guards' lock is made read-only, whoever holds its block;
    /// a write fault opens such a view that the guards do not hold, and so does a write of ours, whose kernel
    /// write would else be lost.
    #[test]
    fn a_view_made_real_with_the_guards_lock_busy_is_read_only_until_a_write() {
        books();
        let (section, ours, at) = scene(2);
        keep(at, section, 0, ours);
        keep(at + BLOCK, section, BLOCK, ours);
        let (locked, is_locked) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let g = guards();
            locked.send(()).expect("the test waits");
            let _ = released.recv();
            drop(g);
        });
        is_locked.recv().expect("the holder has the lock");
        // SAFETY: made real by the reads' faults, with the guards' lock busy.
        unsafe {
            assert_eq!((at as *const u8).add(3).read_volatile(), pattern(3));
            assert_eq!((at as *const u8).add(BLOCK + 3).read_volatile(), pattern(BLOCK + 3));
        }
        release.send(()).expect("the holder waits");
        holder.join().expect("the holder ends");
        // Read-only, though the guards do not hold them.
        assert!(mapped(at) && mapped(at + BLOCK) && !writable(at) && !writable(at + BLOCK));
        assert!(guards().protected.range(at / BLOCK..at / BLOCK + 2).next().is_none());
        // A write through the one faults and opens it;
        // SAFETY: read-write once the handler has opened it.
        unsafe { (at as *mut u8).add(4).write_volatile(0x44) };
        assert!(writable(at));
        assert_eq!(held(ours, 4, 1), [0x44]);
        // a write of ours (the kernel's) opens the other.
        let bytes = [0x77u8; 8];
        writing(at + BLOCK + 16, bytes.len());
        crate::host::write_mapped((at + BLOCK + 16) as *mut u8, bytes.as_ptr(), bytes.len());
        assert_eq!(held(ours, BLOCK + 16, 8), bytes);
        assert!(writable(at + BLOCK));
        let_go(at);
        let_go(at + BLOCK);
        end(section, ours);
    }

    /// A view in the books that is another view of a guarded page is guarded in the books too: made real it is
    /// read-only, and a write through it opens every view of the page, so that the copy of the guarded one
    /// hears of it.
    #[test]
    fn a_view_in_the_books_of_a_guarded_page_is_made_real_read_only() {
        books();
        let (section, ours, at) = scene(2);
        // The same page at two addresses: mapped for real at one (the title's pool view), in the books at the
        // other (the card's view of it).
        map_real(at, section, 0);
        keep(at + BLOCK, section, 0, ours);
        // A copy takes the mapped one: both views of the page are guarded, the one in the books there.
        assert_eq!(guard(at, at + BLOCK), Some(vec![at / BLOCK]));
        {
            let g = guards();
            assert!(g.protected.contains(&(at / BLOCK + 1)) && !g.clean.contains(&(at / BLOCK + 1)));
        }
        // Touched: real, and read-only as another view of a guarded page.
        // SAFETY: made real by the read's fault.
        assert_eq!(unsafe { ((at + BLOCK + 9) as *const u8).read_volatile() }, pattern(9));
        assert!(mapped(at + BLOCK) && !writable(at + BLOCK));
        // A write through it faults and opens both: the guarded view hears of it.
        // SAFETY: read-write once the handler has opened it.
        unsafe { ((at + BLOCK + 9) as *mut u8).write_volatile(0x99) };
        assert!(writable(at) && writable(at + BLOCK));
        assert_eq!(held(ours, 9, 1), [0x99]);
        assert_eq!(guard(at, at + BLOCK), Some(vec![at / BLOCK]));
        let_go(at);
        let_go(at + BLOCK);
        end(section, ours);
    }

    /// The copy in place (`crate::plaincopy`) over views in the books: its own handler would end the copy at
    /// the first byte ("a page that was not there"); the fault case is ahead of it, the views are made real
    /// under the copy and the copy goes on.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_copy_in_place_over_views_in_the_books_goes_on() {
        books();
        let (section, ours, at) = scene(2);
        keep(at, section, 0, ours);
        keep(at + BLOCK, section, BLOCK, ours);
        let mut out = vec![0u8; 2 * BLOCK];
        assert!(crate::plaincopy::guarded_for_tests(out.as_mut_ptr(), at as *const u8, out.len()));
        assert!(out.iter().enumerate().all(|(i, &b)| b == pattern(i)));
        assert!(!soft_any(at, 2 * BLOCK) && mapped(at) && mapped(at + BLOCK));
        let_go(at);
        let_go(at + BLOCK);
        end(section, ours);
    }

    /// (verify) A read of ours of a view that would be kept is compared with what the books would read: the
    /// same, and a page that is made to differ is counted; a write of ours there would have made the view real.
    #[test]
    fn verify_compares_what_the_books_would_read_and_counts_a_page_that_differs() {
        books();
        let (section, ours, at) = scene(2);
        map_real(at, section, 0);
        would_be().push((at, ours));
        soft_view_would(at, BLOCK, true);
        let before = (soft_view_totals()[1], SOFT_N[SN_SAME].load(Relaxed), SOFT_N[SN_WOULD_WRITES].load(Relaxed));
        let mut out = vec![0u8; 4096];
        assert!(crate::host::read_into((at + 64) as *const u8, &mut out));
        assert_eq!(SOFT_N[SN_SAME].load(Relaxed), before.1 + 1);
        assert_eq!(soft_view_totals()[1], before.0);
        // Made to differ: the books would read the section's other page.
        would_be().iter_mut().filter(|v| v.0 == at).for_each(|v| v.1 = ours + BLOCK);
        assert!(crate::host::read_into((at + 64) as *const u8, &mut out));
        assert_eq!(soft_view_totals()[1], before.0 + 1, "the page that differs is counted");
        // A write of ours there would have made the view real.
        let bytes = [1u8; 4];
        writing(at, bytes.len());
        crate::host::write_mapped(at as *mut u8, bytes.as_ptr(), bytes.len());
        assert_eq!(SOFT_N[SN_WOULD_WRITES].load(Relaxed), before.2 + 1);
        let_go(at);
        end(section, ours);
    }

    /// The bits' looks over ranges of any length.
    #[test]
    fn bits_tell_any_the_next_set_and_take() {
        static B: Bits = Bits::new();
        assert!(!B.any(0, usize::MAX) && B.next_set(0, usize::MAX).is_none());
        let far = 0x7ff0_0000_0000usize / BLOCK;
        for block in [5, 64, 4096 * 70, far] {
            B.set(block);
        }
        assert_eq!(B.next_set(0, usize::MAX), Some(5));
        assert_eq!(B.next_set(6, usize::MAX), Some(64));
        assert_eq!(B.next_set(65, usize::MAX), Some(4096 * 70));
        assert_eq!(B.next_set(4096 * 70 + 1, usize::MAX), Some(far));
        assert_eq!(B.next_set(far + 1, usize::MAX), None);
        assert!(B.any(5, 6) && !B.any(6, 64) && B.any(6, 65) && !B.any(0, 5));
        assert_eq!(B.next_set(0, 5), None);
        assert!(B.take(64) && !B.take(64) && !B.take(7));
        assert_eq!(B.next_set(6, usize::MAX), Some(4096 * 70));
        // Past the address space: nothing, and no long walk.
        assert!(!B.any(usize::MAX / BLOCK, usize::MAX));
    }
}
