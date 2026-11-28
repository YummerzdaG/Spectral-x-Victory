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

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;
/// The kernel pages of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of a page's parts, a bit each.
pub(crate) const WHOLE: u16 = u16::MAX;

/// Whether the kernel pages of a page that the kernel names written are
/// kept, and a refresh of a page taken before copies those 4 KiB parts and
/// not the whole 64 KiB (`VICTORY_PAGE_PARTS=1`; off by default). What is
/// tracked and checked stays the page. After avatarmanz/VIctory-7900XTX
/// 3ead56e175 (by hand, on our journal): there, 29 MB a frame written so
/// were most of 114 MB copied, and as much sent up and hashed again.
pub(crate) fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PAGE_PARTS").is_some_and(|v| v == "1");
        if on {
            tracing::info!("refreshes copy the 4 KiB parts of a page written since it was taken (VICTORY_PAGE_PARTS=1)");
        }
        on
    })
}

/// The kernel's answer `found` (addresses of written kernel pages) as pages
/// with their written parts, a bit each, in the order found.
fn by_page(found: &[usize]) -> Vec<(usize, u16)> {
    let mut pages: Vec<(usize, u16)> = Vec::with_capacity(found.len());
    for &at in found {
        let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
        match pages.last_mut() {
            Some((last, parts)) if *last == page => *parts |= part,
            _ => pages.push((page, part)),
        }
    }
    pages
}

/// Of pages of a copy found stale (page number, the asking it took the
/// page at): the parts written since, a bit each, in the same order
/// ([`WHOLE`] where the journal knows no parts of the page).
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    pages.iter().map(|&(page, taken)| j.parts_since(page, taken)).collect()
}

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
    /// With [`parts_on`]: of a page the kernel found written in part, the
    /// asking that last found each of its sixteen 4 KiB parts written. A
    /// page not here was written whole, as far as anyone knows.
    parts: BTreeMap<usize, [u64; PARTS]>,
}

impl Journal {
    /// Page `page` was found written by asking `now`, in the parts `parts`
    /// (a bit each; [`WHOLE`] for all, or where nobody can say). Returns
    /// the asking that had found it written before (0: never).
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        self.note_as(page, parts, now, parts_on())
    }

    fn note_as(&mut self, page: usize, parts: u16, now: u64, keep_parts: bool) -> u64 {
        let before = self.written.insert(page, now).unwrap_or(0);
        if parts == WHOLE || !keep_parts {
            if !self.parts.is_empty() {
                self.parts.remove(&page);
            }
            return before;
        }
        // The parts not named were last written when the page last was.
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = now;
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    asked: 0,
    resets: 0,
    written: BTreeMap::new(),
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
    parts: BTreeMap::new(),
});

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// `VICTORY_ASK_WIDE_MB=<n>` (unset or 0: [`AHEAD_GAP`] and [`AHEAD_MAX`], as
/// before): a submission's ranges are asked about together when they lie
/// within `n` MiB of one another, and one asking covers up to `n` MiB (at
/// least 1,024, at most 16,384). Each asking resets pages and with that has
/// every core drop its address cache: a reservation asked about whole is
/// one such call a submission. Ported by hand from Neptune VE 2026-11-25l
/// (watch.rs `ahead_limits`), credit to it.
fn ahead_limits() -> (usize, usize) {
    static WIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let mb = *WIDE.get_or_init(|| {
        let mb = std::env::var("VICTORY_ASK_WIDE_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0).min(16384);
        if mb > 0 {
            tracing::info!(mb, "a submission's ranges within this many MiB are asked about together (VICTORY_ASK_WIDE_MB)");
        }
        mb
    });
    if mb == 0 {
        (AHEAD_GAP, AHEAD_MAX)
    } else {
        ((mb << 20) / PAGE, (mb.max(1024) << 20) / PAGE)
    }
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // (`VICTORY_LIGHT_REFRESH`) Not view memory known by its bits: the kernel would
        // refuse the asking (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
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
    let (gap, most) = ahead_limits();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + gap
            && last.max(pieces[k].1) - first <= most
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
    ask_once_end();
    if quiet_frames() > 0 {
        ask_once_quiet(ranges);
        return;
    }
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
        // (Nor view memory known by its bits, `VICTORY_LIGHT_REFRESH`.)
        if start >= end || published(start, end) {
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
            heap_mark(first, last);
        }
    }
    j.kept = !j.ahead.is_empty();
}

/// `VICTORY_ASK_QUIET=<frames>` (0 or unset: off): memory in which nothing
/// was found written for that many frames is asked about once a frame, not
/// once a submission. Ported by hand from Neptune VE 2026-11-25l (watch.rs
/// `ask_once_quiet`, `ask_blocks`; its play.ps1 sets 8), credit to it, onto
/// our journal: guarded views (and heaps, `VICTORY_HEAP_GUARD`) are left out
/// as [`ask_once`] leaves them.
///
/// The kernel walks every page of a range it is asked about, and each of a
/// frame's submissions asked about the ranges its lists refresh, mostly the
/// same ones (11-26, nf1's set + ASYNC_PRESENT: some 2,200 askings a frame,
/// 16 ms, over 6.6 GB, 98% unchanged, 8.7 submissions). Title memory is taken
/// in blocks of 1 MiB, and a block is asked about whole. One in which a
/// written page was found within the last `frames` frames is asked about at
/// every submission that refreshes part of it, as before; any other at the
/// first such submission of a frame, and the journal answers for it until
/// the next frame. Blocks up to [`quiet_gap`] MiB apart are one asking.
///
/// What changes: a write into a quiet block that arrives after the frame's
/// first asking is seen by the next frame, so a list later in the same
/// frame draws from the bytes of before, once; from then on the block is
/// asked about at every submission.
fn quiet_frames() -> u64 {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| {
        let frames = std::env::var("VICTORY_ASK_QUIET").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        if frames > 0 {
            tracing::info!(frames, "memory found unwritten that many frames is asked about once a frame (VICTORY_ASK_QUIET)");
        }
        frames
    })
}

/// Blocks that may lie between two blocks of one asking
/// (`VICTORY_ASK_QUIET_GAP_MB`, 32: Neptune's measure, a clean page walked
/// is 4 nanoseconds, a call that resets pages some 50 microseconds).
fn quiet_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("VICTORY_ASK_QUIET_GAP_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(32))
}

/// Journal pages to a block of [`quiet_frames`].
const QUIET_BLOCK: usize = (1 << 20) / PAGE;

/// Of a block: the frame it was last asked about whole (`u64::MAX`: never),
/// the last frame a written page was found in it (`u64::MAX`: never), and
/// whether asking about it whole fails (it is not all inside one
/// write-watched reservation).
#[derive(Clone, Copy)]
struct Quiet {
    asked: u64,
    written: u64,
    partial: bool,
}

const NEVER: Quiet = Quiet {
    asked: u64::MAX,
    written: u64::MAX,
    partial: false,
};

struct Blocks {
    blocks: std::collections::HashMap<usize, Quiet>,
    /// Since the last line in the log: frames, blocks asked about because
    /// they were written lately, blocks asked about as the first of a
    /// frame, ranges answered by the journal alone, ranges asked about on
    /// their own.
    told: [u64; 5],
    frame: u64,
}

static BLOCKS: Mutex<Option<Blocks>> = Mutex::new(None);

/// [`ask_once`] with [`quiet_frames`].
fn ask_once_quiet(ranges: &[(usize, usize)]) {
    let frame = crate::frame::current();
    let keep = quiet_frames();
    // Guarded memory is answered by the guards, as in `ask_once`.
    let ranges: Vec<(usize, usize)> = ranges
        .iter()
        .copied()
        .filter(|&(start, end)| {
            let keep = start < end && !known_view(start);
            #[cfg(feature = "diagnostics")]
            if start < end && !keep {
                AHEAD_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            keep
        })
        .collect();
    let mut held = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let state = held.get_or_insert_with(|| Blocks {
        blocks: Default::default(),
        told: [0; 5],
        frame,
    });
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    if state.frame != frame {
        state.told[0] += frame.wrapping_sub(state.frame).min(1 << 20);
        state.frame = frame;
        if state.told[0] >= 512 {
            let n = state.told[0] as f64;
            tracing::info!(
                "title memory asked about per frame (VICTORY_ASK_QUIET={keep}): {:.0} blocks of 1 MiB written lately, {:.0} \
                 quiet ones as the first of a frame, {:.0} ranges answered from the journal, {:.0} ranges on their own; {} \
                 blocks known",
                state.told[1] as f64 / n,
                state.told[2] as f64 / n,
                state.told[3] as f64 / n,
                state.told[4] as f64 / n,
                state.blocks.len()
            );
            state.told = [0; 5];
        }
    }
    // The blocks to ask about now.
    let mut wanted: Vec<usize> = Vec::new();
    for &(start, end) in &ranges {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        for block in first / QUIET_BLOCK..=(last - 1) / QUIET_BLOCK {
            let q = *state.blocks.entry(block).or_insert(NEVER);
            if q.partial {
                continue;
            }
            let lately = q.written != u64::MAX && frame.wrapping_sub(q.written) <= keep;
            if q.asked != frame || lately {
                wanted.push(block);
            }
        }
    }
    wanted.sort_unstable();
    wanted.dedup();
    let mut i = 0;
    while i < wanted.len() {
        let mut k = i + 1;
        // Blocks close together are one asking: the kernel walks the pages
        // between them in less time than another call takes (and they count
        // as asked about).
        while k < wanted.len() && wanted[k] <= wanted[k - 1] + 1 + quiet_gap() && wanted[k] - wanted[i] < 4096 {
            k += 1;
        }
        let run = &wanted[i..k];
        let whole = ask_blocks(j, state, run[0], run[run.len() - 1] + 1, frame, keep);
        if !whole && run.len() > 1 {
            // One of them is not all write-watched memory: each on its own.
            for &block in run {
                if !ask_blocks(j, state, block, block + 1, frame, keep)
                    && let Some(q) = state.blocks.get_mut(&block)
                {
                    q.partial = true;
                }
            }
        } else if !whole && let Some(q) = state.blocks.get_mut(&run[0]) {
            q.partial = true;
        }
        i = k;
    }
    // What the journal now answers for: a range whose blocks were all asked
    // about this frame. Any other is asked about on its own, as without the
    // switch.
    for &(start, end) in &ranges {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let covered = (first / QUIET_BLOCK..=(last - 1) / QUIET_BLOCK)
            .all(|block| state.blocks.get(&block).is_some_and(|q| !q.partial && q.asked == frame));
        if covered {
            state.told[3] += 1;
            j.ahead.push((first, last));
        } else if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) && ask_kernel(j, first, last) {
            state.told[4] += 1;
            j.ahead.push((first, last));
            heap_mark(first, last);
        }
    }
    j.kept = !j.ahead.is_empty();
}

/// Asks about blocks `[first, last)` whole and notes the answer in them;
/// false if the kernel does not answer for all of it.
fn ask_blocks(j: &mut Journal, state: &mut Blocks, first: usize, last: usize, frame: u64, keep: u64) -> bool {
    let Some(count) = ask_kernel_found(j, first * QUIET_BLOCK, last * QUIET_BLOCK) else {
        return false;
    };
    for block in first..last {
        let q = state.blocks.entry(block).or_insert(NEVER);
        let lately = q.written != u64::MAX && frame.wrapping_sub(q.written) <= keep;
        state.told[if q.asked == frame || lately { 1 } else { 2 }] += 1;
        q.asked = frame;
    }
    for k in 0..count {
        let block = j.found[k] / PAGE / QUIET_BLOCK;
        if let Some(q) = state.blocks.get_mut(&block) {
            q.written = frame;
        }
    }
    true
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
        j.note(page, WHOLE, now);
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
    for (page, parts) in by_page(&found) {
        j.note(page, parts, now);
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
    let before = j.note(page, WHOLE, now);
    for &other in others {
        if other != page {
            j.note(other, WHOLE, now);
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
        // The ranges asked, not the pages between them.
        for &(a, b) in pieces {
            heap_mark(a, b);
        }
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
    ask_kernel_found(j, first, last).is_some()
}

/// [`ask_kernel`], with how many written kernel pages it found (their
/// addresses are the first entries of `j.found`).
fn ask_kernel_found(j: &mut Journal, first: usize, last: usize) -> Option<usize> {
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
        return None;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    for (page, parts) in by_page(&j.found[..count]) {
        j.note(page, parts, now);
    }
    Some(count)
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
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // (`VICTORY_LIGHT_REFRESH`) Read-only since an asking noted it: the bits say so, and the
    // journal holds every write from before (see [`PUBLISHED`]).
    let known = guarded && published(start, end);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    if known {
        LIGHT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        j.asked += 1;
        return Some((j.asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()));
    }
    // Asked ahead with the submission's other ranges: the journal has it.
    if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        return Some((
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        ));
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
    if !failed && guarded {
        heap_mark(first, last);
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
    }
    j.asked += 1;
    let now = j.asked;
    // The guards answer by blocks: those pages count as written whole.
    let mut pages = by_page(&j.found[..count]);
    pages.extend(guarded.into_iter().map(|page| (page, WHOLE)));
    for (page, parts) in pages {
        j.note(page, parts, now);
    }
    // (`VICTORY_LIGHT_REFRESH`) Noted, with the journal still held: what the guards hold
    // clean of the range is known by its bits from now on.
    if failed && light() {
        publish(first, last);
    }
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
    ))
}

/// Diagnostics: one in 2,048 of the askings the kernel's write watch
/// refused for memory the guards did not know (some 200 a frame in the
/// first rooms, each followed by a question to Windows about the memory):
/// what the memory is and what the guards hold of its first block.
#[cfg(feature = "diagnostics")]
fn failed_asking(start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 2048 != 0 {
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
    let g = guards();
    let first = start / BLOCK;
    g.protected.contains(&first)
        || g.absent.contains(&first)
        || (view_known() && g.viewed.contains(&first))
        || g.heap.contains(&first)
}

/// Whether the refreshes of host copies go the light way (`VICTORY_LIGHT_REFRESH=1`; off by
/// default, as before): view memory nothing wrote since it was last asked about is known by
/// its bits ([`PUBLISHED`]), a copy nothing of whose range changed is told so before any
/// asking or thread (`crate::host`'s batch, `Shadow::nothing_new`), and the pages a range
/// holds in part are not copied again at every refresh (`Shadow::copy_stale`).
///
/// Ported by hand from codec-d/cool_fox (f4b48ad7; the switch came in 2aa8134b59, on there
/// unless `=0`), which is avatarmanz/VIctory-7900XTX's tree (GPL-3.0-or-later, as this);
/// credit to both. Their run record-1: a frame asked about view memory some 1,500 times,
/// nearly all of it to hear nothing was written, each under the guards' one lock: 94 ms a
/// frame of all threads' time. Here every asking also holds the journal's lock throughout.
/// Not taken (yet): their guards kept as bits, put-beside and the write-site stubs.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_LIGHT_REFRESH").is_some_and(|v| v == "1");
        if on {
            tracing::info!("refreshes of host copies go the light way (VICTORY_LIGHT_REFRESH=1)");
        }
        on
    })
}

/// A bit per 64 KiB block of the address space, in pieces made when first needed and never
/// let go (cool_fox's `Bits`; read without a lock).
pub(crate) struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    pub(crate) const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    pub(crate) fn set(&self, block: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: ours alone, made just above; another thread's piece stands.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % Bits::WORDS].fetch_or(1 << (block % 64), Release);
        }
    }

    pub(crate) fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the writer tells of its
            // write.
            piece[word % Bits::WORDS].fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// [`Bits::clear`] of `[first, last)`, a word at a time.
    pub(crate) fn clear_range(&self, first: usize, last: usize) {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            if let Some(piece) = self.piece(word) {
                let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
                piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst);
            }
            block = until;
        }
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    pub(crate) fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks that are read-only by our hand, not written since, and of which the journal
/// holds every write from before that (`VICTORY_LIGHT_REFRESH`): for those, what [`writes`]
/// answers is in the journal, and neither the kernel, nor the guards' lock, nor `guard`'s
/// walk need be asked.
///
/// Why that is so (cool_fox's reasoning, held here): a block's bit is set under the guards'
/// lock while the block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found and with the journal still held ([`publish`]). It is cleared
/// under the guards' lock before the block becomes writable again (`open_here`, which every
/// opening goes through: faults, `writing`, other views, `views_mapped`) or is forgotten
/// ([`title_memory_remapped`]). Writes that open no guard (`wrote`, `wrote_own`) are noted
/// in the journal itself. So while the bit is set nothing can have written the block through
/// this address without the journal knowing; a write that comes while the bit is looked at
/// is no different from one that comes just after an asking.
static PUBLISHED: Bits = Bits::new();

/// An asking of the guards noted blocks `[first, last)` in the journal (which the caller
/// holds): those the guards hold clean are known by their bits from now on.
fn publish(first: usize, last: usize) {
    let g = guards();
    for &block in g.clean.range(first..last) {
        PUBLISHED.set(block);
    }
}

/// Whether nothing of `[start, end)` can have been written since an asking noted it in the
/// journal ([`PUBLISHED`]).
fn published(start: usize, end: usize) -> bool {
    light() && PUBLISHED.all(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether nothing of `[start, end)` was written that a copy with the stamps `copied` (the
/// asking after which each page from page `base` on was taken; `stale` says whether a stamp
/// is out of date for a write) and `ranged` (the asking after which a range holding this one
/// was taken whole, or 0) does not hold, as [`writes`] would answer with nothing asked: the
/// submission's asking covers the range, or its blocks are known by their bits. `false` if
/// something would have to be asked (`VICTORY_LIGHT_REFRESH`; cool_fox 2aa8134b59).
pub(crate) fn nothing_new(
    start: usize,
    end: usize,
    base: usize,
    copied: &[u64],
    ranged: u64,
    stale: impl Fn(u64, u64) -> bool,
) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let known = published(start, end);
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !known && !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        return false;
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    if ranged == 0 && taken.iter().any(|&at| at == 0) {
        return false;
    }
    j.written
        .range(first..last)
        .all(|(&page, &write)| !stale(taken[page - first], write) || (ranged != 0 && write <= ranged))
}

/// Since the last frame-rate line (`VICTORY_LIGHT_REFRESH`): askings answered by the bits,
/// refreshes known to copy nothing, bytes of range ends not copied again.
pub(crate) static LIGHT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: BTreeSet<usize>,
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
    /// With [`heap_rest`]: blocks of write-watched title memory (the
    /// title's heaps, private memory) that refreshes guard as they guard
    /// views, in place of asking the kernel's write watch.
    heap: BTreeSet<usize>,
    /// Of those, when a write last opened each ([`now_us`]).
    heap_opened: BTreeMap<usize, u64>,
    /// With [`known_holes`]: blocks of `absent` that lie in a placeholder
    /// reservation, which only a mapping of the runtime's fills (it tells,
    /// [`title_memory_remapped`]): no question to Windows at an asking.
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
    clean: BTreeSet::new(),
    absent: BTreeSet::new(),
    aliased: BTreeSet::new(),
    viewed: BTreeSet::new(),
    heap: BTreeSet::new(),
    heap_opened: BTreeMap::new(),
    holes: BTreeSet::new(),
});

/// Whether refreshes guard the title's write-watched memory (its heaps) as
/// they guard views, and for how long a block a write opened rests open
/// before it is guarded again, in microseconds (`VICTORY_HEAP_GUARD`: `1`
/// for 3,000, a number for that many; unset or `0`: off, the default).
///
/// Why: with the present behind the line (`VICTORY_ASYNC_PRESENT`) our
/// submitting thread is the frame's limit, and of its refreshes the
/// kernel's write watch was the most (11-26, nf1's set + ASYNC_PRESENT:
/// some 2,200 askings a frame, 16 ms, over 6.6 GB of which 98% was
/// unchanged: the same buffers asked again in each of 8.7 submissions).
/// A guarded block costs nothing until it is written: the write faults
/// once and opens it, and the next refresh takes it.
///
/// A range is taken over once the write watch has answered for it (so it
/// is write-watched memory of ours) at a refresh's asking: from then on
/// [`known_view`] is true for it, the submissions' askings ahead leave it
/// out, and [`guard`] answers for it, reporting every block not yet
/// guarded as written the first time. A block a write opened rests for
/// the time given, counted written at each asking (after
/// avatarmanz/VIctory-7900XTX 7bc7c074's VICTORY_GUARD_REST for views, as
/// Neptune VE 2026-11-25l carries it: a block guarded again while the
/// title still writes it faults at every refresh).
///
/// What it assumes: the title's heap pages keep their protection until
/// the runtime is told otherwise. The runtime's own commits and frees say
/// so ([`title_memory_committed`]); a decommit and commit the title makes
/// through the host's own calls would give a guarded block write access
/// back unseen. A system call writing into a guarded block fails, as for
/// views; the runtime's file and DirectStorage reads open them first
/// ([`writing`]).
pub(crate) fn heap_rest() -> Option<u64> {
    #[cfg(test)]
    {
        let forced = HEAP_TEST.load(std::sync::atomic::Ordering::Relaxed);
        if forced != u64::MAX {
            return Some(forced);
        }
    }
    static REST: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *REST.get_or_init(|| {
        let rest = match std::env::var("VICTORY_HEAP_GUARD").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            None | Some(0) => None,
            Some(1) => Some(3_000),
            Some(us) => Some(us),
        };
        if let Some(us) = rest {
            tracing::info!(
                rest_us = us,
                "refreshes guard the title's write-watched memory as they guard views (VICTORY_HEAP_GUARD)"
            );
        }
        rest
    })
}

/// Tests: [`heap_rest`]'s answer (`u64::MAX`: the switch's).
#[cfg(test)]
static HEAP_TEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Since the last frame line, with [`heap_rest`]: heap blocks guarded,
/// opened by a write, and found written and left open as they rest.
static HEAP_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`HEAP_STATS`], taken, and the heap blocks held now; `None` without
/// [`heap_rest`].
pub(crate) fn heap_stats() -> Option<[u64; 4]> {
    heap_rest()?;
    let [guarded, opened, rested] = HEAP_STATS.each_ref().map(|s| s.swap(0, std::sync::atomic::Ordering::Relaxed));
    Some([guarded, opened, rested, guards().heap.len() as u64])
}

/// With [`heap_rest`]: the write watch answered for pages `[first, last)`
/// at a refresh's asking, so they are write-watched memory: from now on
/// the guards answer for them.
fn heap_mark(first: usize, last: usize) {
    if heap_rest().is_none() || first >= last {
        return;
    }
    guards().heap.extend(first * PAGE / BLOCK..(last * PAGE).div_ceil(BLOCK));
}

/// Microseconds since the first call, and never 0.
fn now_us() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64 + 1
}

/// Whether holes of view memory in placeholders are known for what they
/// are (`VICTORY_KNOWN_HOLES=1`; off by default). Ported by hand from
/// codec-d/cool_fox (avatarmanz's tree; watch.rs `known_holes`,
/// `placeholder`, `look_at_holes`), credit to both.
///
/// Most view ranges asked about have holes: placeholders the title maps
/// its pages into as it streams. Such a range never took the guards' fast
/// way (every block clean): each asking put a question to Windows for its
/// holes (`uncommitted_end`), under the guards' lock (cool_fox's run
/// next1-1: 1,125 of a frame's 1,530 view ranges, 111 ms a frame of all
/// threads' time waiting for that lock; ours, 11-26 nwa: 'guards' 12.5 ms
/// a frame of the submitting thread). A hole in a placeholder can only be
/// filled by the runtime's mapping, which tells us first, so the guards
/// hold it: no question, and the fast way counts it unchanged. A
/// hundredth of the held holes is looked at once a frame
/// ([`look_at_holes`]) in case one was filled with nobody telling.
///
/// `VICTORY_KNOWN_HOLES=alt`: twenty seconds with, twenty without, in turn,
/// each change said in the log (holes are kept in both, so the phase with
/// finds them held), for measuring it in one scene.
fn known_holes() -> bool {
    match holes_mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "held holes of view memory are left alone from now (VICTORY_KNOWN_HOLES=alt): {}",
                    if on { "ON" } else { "off, asked about as usual" }
                );
            }
            on
        }
    }
}

/// [`known_holes`]: 0 off, 1 on, 2 in turn.
fn holes_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_KNOWN_HOLES").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("alt") => 2,
            _ => 0,
        };
        if mode > 0 {
            tracing::info!(mode, "holes of view memory in placeholders are held, not asked about (VICTORY_KNOWN_HOLES)");
        }
        mode
    })
}

/// Whether holes in placeholders are kept (both phases of `alt`).
fn holes_kept() -> bool {
    holes_mode() > 0
}

/// Whether `block` lies in a placeholder reservation: one whose pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do (the region's flags, class 7 of
/// `NtQueryVirtualMemory`, as cool_fox asks).
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION`.
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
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
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// Since the last frame line: the guards' questions to Windows about holes
/// (`uncommitted_end` at an asking) and their microseconds, held holes an
/// asking left alone ([`known_holes`]), and held holes found filled with
/// nobody telling.
static HOLE_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// [`HOLE_STATS`], taken, and the holes held now.
pub(crate) fn hole_stats() -> [u64; 5] {
    let [asked, us, skipped, filled] = HOLE_STATS.each_ref().map(|s| s.swap(0, std::sync::atomic::Ordering::Relaxed));
    [asked, us, skipped, filled, guards().holes.len() as u64]
}

/// Once a frame, with [`known_holes`]: a hundredth of the held holes are
/// looked at, in case one was filled with nobody telling (which no title we
/// know does).
pub(crate) fn look_at_holes() {
    const PARTS: usize = 100;
    if !holes_kept() {
        return;
    }
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let blocks: Vec<usize> = {
        let g = guards();
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.holes.range(from..).take(g.holes.len() / PARTS + 1).copied().collect();
        FROM.store(part.last().map_or(0, |b| b + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    let mut until = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
        }
        if block >= until {
            let mut g = guards();
            if g.holes.remove(&block) {
                g.absent.remove(&block);
                HOLE_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        address = format_args!("{:#x}", block * BLOCK),
                        "a held hole of view memory was filled with nobody telling (VICTORY_KNOWN_HOLES)"
                    );
                });
            }
        }
    }
}

/// The runtime committed, decommitted or freed title memory `[at, at +
/// len)` that is no view: what stands there has the protection it was
/// given, so the guards forget it (with [`heap_rest`]; the write watch
/// answers for it again until it is taken over anew).
pub fn title_memory_committed(at: usize, len: usize) {
    if (heap_rest().is_none() && !holes_kept()) || len == 0 {
        return;
    }
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let mut g = guards();
    let holes: Vec<usize> = g.holes.range(range.clone()).copied().collect();
    for block in holes {
        g.holes.remove(&block);
    }
    let held: Vec<usize> = g.heap.range(range).copied().collect();
    for block in held {
        g.heap.remove(&block);
        g.heap_opened.remove(&block);
        g.protected.remove(&block);
        g.clean.remove(&block);
    }
}

fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the block `page` is read-only by our hand and unwritten since a
/// copy took it (diagnostics of `VICTORY_BACK_OWN_CHECK`).
pub(crate) fn clean(page: usize) -> bool {
    guards().clean.contains(&page)
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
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
        g.protected.contains(&first)
            || g.absent.contains(&first)
            || (view_known() && g.viewed.contains(&first))
            || g.heap.contains(&first)
            || (guard_rest() > 0 && resting(first, guard_rest()))
    };
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    // With `heap_rest`: a heap block a write opened that long ago or less
    // stays open, written.
    let rest = heap_rest().filter(|&us| us > 0).map(|us| (us, now_us()));
    // With `guard_rest`: any view block a write opened rests.
    let rest_all = guard_rest();
    let mut g = guards();
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // The range's clean blocks, in order: read off the set in one pass,
    // not looked up one block at a time. A frame asks about some 10 GB of
    // view memory, 150,000 blocks, nearly all clean: the lookups were most
    // of the 60-90 ms a frame of "guards" (run 54). What the loop adds to
    // the set meanwhile is the block it stands at or ones before it.
    let clean: Vec<usize> = g.clean.range(first..last).copied().collect();
    if clean.len() == last - first {
        // Nothing written, mapped or new since the range was last taken.
        return Some(written);
    }
    // With `known_holes`: clean but for holes the guards hold (a hole is
    // never clean: its guard could not be set).
    let held_holes = known_holes();
    if held_holes && !g.holes.is_empty() {
        let holes = g.holes.range(first..last).count();
        if holes > 0 && clean.len() + holes == last - first {
            HOLE_STATS[2].fetch_add(holes as u64, std::sync::atomic::Ordering::Relaxed);
            return Some(written);
        }
    }
    let mut next_clean = 0;
    let mut uncommitted_until = first;
    for block in first..=last {
        while next_clean < clean.len() && clean[next_clean] < block {
            next_clean += 1;
        }
        let is_clean = next_clean < clean.len() && clean[next_clean] == block;
        let mut open = block < last && !is_clean;
        if open && held_holes && g.absent.contains(&block) && g.holes.contains(&block) {
            // A held hole (`known_holes`): only the runtime's mapping fills
            // it, and it tells.
            HOLE_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            open = false;
        } else if open && g.absent.contains(&block) {
            // Ordinary commits need no runtime mapping notification. Reuse
            // this asking's query for the following blocks in the same region.
            if block >= uncommitted_until {
                let asking = std::time::Instant::now();
                uncommitted_until = uncommitted_end(block);
                HOLE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                HOLE_STATS[1].fetch_add(asking.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            open = block >= uncommitted_until;
            if open {
                g.absent.remove(&block);
            }
        }
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if g.protected.contains(&block) {
                // Written through the runtime, still read-only.
                g.clean.insert(block);
            } else if rest.is_some_and(|(us, now)| {
                g.heap_opened.get(&block).is_some_and(|&at| now.saturating_sub(at) <= us)
            }) {
                // A heap block that rests: written, and not guarded yet.
                HEAP_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if rest_all > 0 && resting(block, rest_all) {
                // It rests (`guard_rest`): written, and not guarded yet.
                RESTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                run.get_or_insert(block);
                continue;
            }
        }
        if let Some(from) = run.take() {
            if g.heap.contains(&from) {
                HEAP_STATS[0].fetch_add((block - from) as u64, std::sync::atomic::Ordering::Relaxed);
            }
            protect(&mut g, from, block);
        }
    }
    Some(written)
}

/// How long a block the title has just opened by a write is left open by the guards
/// (`VICTORY_GUARD_REST=<microseconds>`; unset or `0`: guarded again at the next asking,
/// as before).
///
/// Ported by hand from avatarmanz/VIctory-7900XTX 7bc7c074 (GPL-3.0-or-later), as Neptune VE
/// 2026-11-25l carries it (watch.rs `guard_rest`, on there at 3,000), credit to both.
///
/// A refresh takes a block and makes it read-only while the title is still writing it: the
/// next write faults, opens it, and the next refresh guards it again, each a change of
/// protection behind the guards' one lock, where the recording threads stood a tenth of their
/// time (their run ve165). A block that rests counts as written at each asking, so nothing is
/// missed; it is guarded at the first asking after its rest. Not a block shown in other views
/// too: a write through this one would not open theirs.
fn guard_rest() -> u64 {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *US.get_or_init(|| {
        let us = std::env::var("VICTORY_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        if us > 0 {
            tracing::info!(us, "a block just written rests before it is guarded again (VICTORY_GUARD_REST)");
        }
        us
    })
}

/// Blocks to a part of [`REST`]: 4 GiB of addresses.
const REST_PART: usize = 1 << 16;

/// Block number -> when a write fault last opened it ([`now_us`]; 0: never), one part.
struct RestPart([std::sync::atomic::AtomicU64; REST_PART]);

/// The parts by `block / REST_PART`, made when a block of theirs first rests and kept for
/// good (after Neptune VE's `part_of`, read without the guards' lock).
static REST: [std::sync::atomic::AtomicPtr<RestPart>; 1 << 16] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; 1 << 16];

fn rest_part(block: usize, make: bool) -> Option<&'static RestPart> {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    let slot = REST.get(block / REST_PART)?;
    let mut at = slot.load(Acquire);
    if at.is_null() {
        if !make {
            return None;
        }
        let layout = std::alloc::Layout::new::<RestPart>();
        // SAFETY: a layout of non-zero size; zeroed memory is a valid `RestPart`.
        let fresh = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<RestPart>();
        if fresh.is_null() {
            return None;
        }
        match slot.compare_exchange(std::ptr::null_mut(), fresh, AcqRel, Acquire) {
            Ok(_) => at = fresh,
            Err(other) => {
                // SAFETY: ours alone, allocated with this layout just above.
                unsafe { std::alloc::dealloc(fresh.cast(), layout) };
                at = other;
            }
        }
    }
    // SAFETY: a part once made is never freed.
    Some(unsafe { &*at })
}

/// A write fault opened `block`, which no other view shows.
fn rest_note(block: usize) {
    if let Some(part) = rest_part(block, true) {
        part.0[block % REST_PART].store(now_us(), std::sync::atomic::Ordering::Release);
    }
}

/// Whether `block` was opened by a write fault within the last `rest` microseconds.
fn resting(block: usize, rest: u64) -> bool {
    let at = rest_part(block, false).map_or(0, |part| part.0[block % REST_PART].load(std::sync::atomic::Ordering::Acquire));
    at != 0 && now_us().wrapping_sub(at) <= rest
}

/// Blocks found written and left open as they rest, since the last line in the log.
static RESTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`RESTED`], taken; `None` without [`guard_rest`].
pub(crate) fn rested() -> Option<u64> {
    (guard_rest() > 0).then(|| RESTED.swap(0, std::sync::atomic::Ordering::Relaxed))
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
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.extend(from..to);
        g.clean.extend(from..to);
        if view_known() {
            g.viewed.extend(from..to);
        }
    };
    if set(from, to) {
        note(g, from, to);
        return;
    }
    for block in from..to {
        if set(block, block + 1) {
            note(g, block, block + 1);
        } else {
            #[cfg(feature = "diagnostics")]
            let error = std::io::Error::last_os_error();
            if block < uncommitted_end(block) {
                g.absent.insert(block);
                if holes_kept() && placeholder(block) {
                    g.holes.insert(block);
                }
            } else {
                // Diagnostics: a committed block that will not be made
                // read-only is reported written at every asking and never
                // known to the guards (one in 1,024 said).
                #[cfg(feature = "diagnostics")]
                {
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 1024 == 0 {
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
        // Before the block can be written (`VICTORY_LIGHT_REFRESH`).
        PUBLISHED.clear(block);
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        if g.heap.contains(&block) {
            g.heap_opened.insert(block, now_us());
            HEAP_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    !blocks.is_empty()
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    open(&mut guards(), at, at.saturating_add(len));
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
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
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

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
        if mode & 4 == 0 {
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

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    let whole = std::time::Instant::now();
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
    let mut g = remap_timed(8, guards);
    let working = std::time::Instant::now();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    if guard_rest() > 0 {
        // What is mapped there next does not rest.
        for block in range.clone() {
            if let Some(part) = rest_part(block, false) {
                part.0[block % REST_PART].store(0, std::sync::atomic::Ordering::Release);
            }
        }
    }
    let absent: Vec<usize> = g.absent.range(range.clone()).copied().collect();
    for block in absent {
        g.absent.remove(&block);
        g.holes.remove(&block);
    }
    let held: Vec<usize> = g.heap.range(range.clone()).copied().collect();
    for block in held {
        g.heap.remove(&block);
        g.heap_opened.remove(&block);
    }
    let blocks: Vec<usize> = g.protected.range(range.clone()).copied().collect();
    for block in blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
    }
    // What the range shows is new: not known by its bits (`VICTORY_LIGHT_REFRESH`).
    if light() {
        PUBLISHED.clear_range(range.start, range.end);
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
        drop(g);
        remap_part(9, working.elapsed().as_nanos() as u64);
        remap_part(4, whole.elapsed().as_nanos() as u64);
        return;
    }
    // What the range shows is new: no longer known to be a view.
    let viewed: Vec<usize> = g.viewed.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).copied().collect();
    for block in viewed {
        g.viewed.remove(&block);
    }
    drop(g);
    remap_part(9, working.elapsed().as_nanos() as u64);
    remap_part(4, whole.elapsed().as_nanos() as u64);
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
        // (Before the opening, which forgets the other views.)
        let alone = !g.aliased.contains(&(at / BLOCK));
        if open(&mut g, at, at + 1) {
            if alone && guard_rest() > 0 {
                rest_note(at / BLOCK);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            crate::framelog::add(crate::framelog::T::GuardFaults, 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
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
mod parts_tests {
    use super::*;

    fn journal() -> Journal {
        Journal {
            asked: 0,
            resets: 0,
            written: BTreeMap::new(),
            found: Vec::new(),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            parts: BTreeMap::new(),
        }
    }

    /// The parts of a page written since an asking (after avatarmanz
    /// 3ead56e175's test of its own journal).
    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = journal();
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note_as(7, WHOLE, 3, true), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: since 2 the whole page.
        assert_eq!(j.note_as(7, 0b10_0001, 4, true), 3);
        assert_eq!(j.note_as(7, 0b10_0000, 6, true), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        assert_eq!(j.written[&7], 6);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note_as(7, WHOLE, 8, true), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // Never written before: what was not named was never written.
        assert_eq!(j.note_as(9, 0b100, 9, true), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
        // Without the switch nothing is kept: the whole page, as before.
        assert_eq!(j.note_as(9, 0b1000, 10, false), 9);
        assert_eq!(j.parts_since(9, 9), WHOLE);
    }

    #[test]
    fn kernel_pages_fold_into_pages_with_their_parts() {
        let found = [PAGE * 3, PAGE * 3 + 5 * KERNEL_PAGE, PAGE * 4 + 15 * KERNEL_PAGE, PAGE * 6];
        assert_eq!(by_page(&found), [(3, 0b10_0001), (4, 1 << 15), (6, 1)]);
        assert!(by_page(&[]).is_empty());
    }
}

#[cfg(test)]
mod tests {
    /// `VICTORY_GUARD_REST`: a block a write fault opened rests for the time given, and not
    /// after; one the runtime remaps does not rest.
    #[test]
    fn a_block_rests_only_for_its_time() {
        use super::*;
        let block = (1usize << 40) / BLOCK + 7;
        assert!(!resting(block, 1_000_000));
        rest_note(block);
        assert!(resting(block, 1_000_000));
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(!resting(block, 1_000));
        if let Some(part) = rest_part(block, false) {
            part.0[block % REST_PART].store(0, std::sync::atomic::Ordering::Release);
        }
        assert!(!resting(block, 1_000_000));
    }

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
        // The journal outlives freed memory: an earlier test's pages at these addresses
        // (a placed heap of `records_copied_as_bytes_are_made_at_the_next_sync`, run in
        // one thread) are forgotten first.
        {
            let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
            let pages = start / PAGE..end / PAGE;
            j.written.retain(|page, _| !pages.contains(page));
            j.parts.retain(|page, _| !pages.contains(page));
        }
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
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

    /// `VICTORY_KNOWN_HOLES`: a placeholder reservation is told apart from an
    /// ordinary one by its region's flags.
    #[test]
    fn placeholders_are_told_apart_from_reservations() {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2};
        // SAFETY: a fresh placeholder of two blocks, freed at the end.
        let held = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        } as usize;
        assert_ne!(held, 0);
        // SAFETY: a fresh reservation, freed at the end.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(plain, 0);
        assert!(placeholder(held / BLOCK));
        assert!(placeholder(held / BLOCK + 1));
        assert!(!placeholder(plain / BLOCK));
        // SAFETY: our reservations.
        unsafe {
            VirtualFree(held as *mut _, 0, MEM_RELEASE);
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
        }
    }

    /// `VICTORY_HEAP_GUARD`: a write-watched range the write watch answered
    /// for is guarded from its next asking on (every block reported
    /// written once), a write faults and opens its block, which the next
    /// asking reports and guards again; a block that rests stays open and
    /// written; the runtime's commit gives the range back to the write
    /// watch.
    #[test]
    fn heap_ranges_are_guarded_once_the_write_watch_answered() {
        use std::sync::atomic::Ordering::Relaxed;
        HEAP_TEST.store(0, Relaxed);
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let block = |k: usize| p / PAGE + k;
        let pages = |w: &[(usize, u64)], now: u64| w.iter().filter(|&&(_, at)| at == now).map(|&(page, _)| page).collect::<Vec<_>>();
        // The write watch answers: taken over.
        let _ = writes(start, end, true).expect("watched");
        assert!(known_view(start));
        // The guards' first answer: every block, now guarded.
        let (now, w) = writes(start, end, true).expect("guarded");
        assert_eq!(pages(&w, now), [block(0), block(1), block(2), block(3)]);
        let (now, w) = writes(start, end, true).expect("guarded");
        assert!(pages(&w, now).is_empty());
        // A write faults, opens its block, and the next asking reports it.
        // SAFETY: committed pages of ours, made read-only by the guards.
        unsafe { ((p + 2 * PAGE + 8) as *mut u8).write_volatile(7) };
        assert_eq!(unsafe { ((p + 2 * PAGE + 8) as *const u8).read_volatile() }, 7);
        let (now, w) = writes(start, end, true).expect("guarded");
        assert_eq!(pages(&w, now), [block(2)]);
        let (now, w) = writes(start, end, true).expect("guarded");
        assert!(pages(&w, now).is_empty());
        // Resting: an opened block stays open and written at each asking.
        HEAP_TEST.store(60_000_000, Relaxed);
        // SAFETY: as above.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        for _ in 0..2 {
            let (now, w) = writes(start, end, true).expect("guarded");
            assert_eq!(pages(&w, now), [block(1)]);
        }
        HEAP_TEST.store(0, Relaxed);
        let (now, w) = writes(start, end, true).expect("guarded");
        assert_eq!(pages(&w, now), [block(1)]);
        let (now, w) = writes(start, end, true).expect("guarded");
        assert!(pages(&w, now).is_empty());
        // The runtime's commit: forgotten, back to the write watch.
        title_memory_committed(start, 4 * PAGE);
        assert!(!known_view(start));
        HEAP_TEST.store(u64::MAX, Relaxed);
        // The journal forgets these pages: the next test's allocation may
        // land at the same addresses.
        {
            let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
            j.written.retain(|&page, _| !(block(0)..=block(3)).contains(&page));
            j.parts.retain(|&page, _| !(block(0)..=block(3)).contains(&page));
        }
        // SAFETY: our allocation, write access back first.
        unsafe {
            let mut old = 0;
            windows_sys::Win32::System::Memory::VirtualProtect(p as *const _, 4 * PAGE, PAGE_READWRITE, &mut old);
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
        }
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
        // The guards forget the view BEFORE it goes: told after, a test mapping a view at the
        // freed address in between had its guard entries dropped, unprotected, and its next
        // write faulted with nobody to open it (rare 0xc0000005 of the parallel suite; found by
        // hub A's read of the cpu-rec diff, 11-26).
        title_memory_remapped(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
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
        // The guards forget the blocks before they go (as `kernel_reads_into_guarded_blocks_after_opening`).
        title_memory_remapped(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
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
        // The guards forget the blocks before they go (as `kernel_reads_into_guarded_blocks_after_opening`).
        title_memory_remapped(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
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

    /// (`VICTORY_LIGHT_REFRESH`, from codec-d/cool_fox 2aa8134b59) What the bits answer misses
    /// no write to view memory, however often blocks are opened and guarded again between,
    /// written through either view of the pages, on many threads. Without the switch it holds
    /// as well (the bits then answer nothing).
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        let (section, at, other) = two_views(PAGES * PAGE);
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let by_bits = &by_bits;
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        if next(4) != 0 {
                            let view = if next(5) == 0 { other } else { at };
                            let word = view + page * PAGE + t * 8;
                            if next(4) == 0 {
                                writing(word, 8);
                            }
                            // SAFETY: our view; the handler opens a guarded block.
                            unsafe { (word as *mut u64).write_volatile(1) };
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0 || !light(), "the bits answered none");
        drop_views(section, &[at, other], PAGES * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them (cool_fox's test).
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
        BITS.clear_range(320, 400);
        assert!(BITS.all(300, 320) && !BITS.all(320, 321) && !BITS.all(399, 400) && BITS.all(400, 511));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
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
