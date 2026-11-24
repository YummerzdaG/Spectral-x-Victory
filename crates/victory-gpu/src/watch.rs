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
//! unmapped are not asked about again until it maps them: view memory
//! comes from placeholders, which only the runtime's mapping fills.
//! shortcut: so memory committed otherwise into such a block (a range
//! reaching from a view into a plain reservation) is not seen.
//!
//! shortcut: writes into physical pages through another view (xmem's
//! `write_physical`, DirectStorage's page destinations) are not seen at
//! the guarded addresses; they go to the texture pool, whose textures are
//! hashed, not guarded. A system call writing into a guarded block fails
//! (none is known to).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    /// Page ranges the submission being prepared asked about at its start
    /// ([`ask_once`]), and that asking: `writes` answers for a range inside
    /// one from the journal, until [`ask_once_end`].
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
}

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
});

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call.
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Whether a submission's one asking stands ([`ask_once`]): read by
/// [`writing`], which the runtime calls from the title's threads too,
/// without taking the journal (held through each kernel asking).
static AHEAD_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Kernel askings since [`kernel_askings`] was last read (diagnostics),
/// and of them the ones a submission made at once ([`ask_once`]).
#[cfg(feature = "diagnostics")]
static ASKINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static BULK_ASKINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`ASKINGS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn kernel_askings() -> u64 {
    ASKINGS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Whether a submission asks the kernel once, when it starts, about every
/// range its lists refresh (on; `VICTORY_ASK_ONCE=0` asks per flush, as
/// before). Ported from fxceless/victory-port (GPL-3.0).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies and work that writes title memory (each flushes the
/// refreshes recorded before it), and every group asked the kernel again:
/// thousands of askings a world frame, each ~1 ms in title memory. With
/// this the journal answers them from one asking made at the start.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing go through [`writing`], which
/// tells the journal; work that may write title memory anywhere ends the
/// asking ([`ask_once_end`]).
///
/// Diagnostics: `VICTORY_ASK_ONCE_ALTERNATE=<seconds>` turns it on and off
/// by turns, logging each turn with the askings and submissions since the
/// last, for an A/B within one run.
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(feature = "diagnostics")]
    if let Some(on) = alternate() {
        return on;
    }
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

#[cfg(feature = "diagnostics")]
fn alternate() -> Option<bool> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static EVERY: std::sync::OnceLock<Option<(std::time::Instant, u64)>> = std::sync::OnceLock::new();
    static TURN: AtomicU64 = AtomicU64::new(u64::MAX);
    static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
    let (since, every) = (*EVERY.get_or_init(|| {
        let s: u64 = std::env::var("VICTORY_ASK_ONCE_ALTERNATE").ok()?.parse().ok()?;
        (s > 0).then(|| (std::time::Instant::now(), s))
    }))?;
    let turn = since.elapsed().as_secs() / every;
    let was = TURN.swap(turn, Relaxed);
    if was != turn {
        let bulk = BULK_ASKINGS.swap(0, Relaxed);
        tracing::info!(
            "VICTORY_ASK_ONCE_ALTERNATE: asking once {} (the last turn: {} kernel askings, {} submissions; {} of the askings at a submission's start or after its title copies)",
            if turn % 2 == 0 { "on" } else { "off" },
            kernel_askings(),
            SUBMISSIONS.swap(0, Relaxed),
            bulk
        );
    }
    SUBMISSIONS.fetch_add(1, Relaxed);
    Some(turn % 2 == 0)
}

/// With [`once`]: asks about `ranges` (per buffer copy, the span of what a
/// submission's lists refresh) before its first refresh, ranges close
/// together in one kernel call, and lets that asking stand until
/// [`ask_once_end`]. View memory (not write-watched) is left to `writes`.
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = {
        let g = guards();
        ranges
            .iter()
            .filter(|r| r.0 < r.1)
            .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
            .filter(|&(first, _)| !g.views.contains(&first) && !g.protected.contains(&first))
            .collect()
    };
    pieces.sort_unstable();
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    j.ahead.clear();
    j.asked += 1;
    j.ahead_asked = j.asked;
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
    AHEAD_ON.store(!j.ahead.is_empty(), std::sync::atomic::Ordering::Release);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written where the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    j.ahead.clear();
    AHEAD_ON.store(false, std::sync::atomic::Ordering::Release);
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece that fails alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    let Some(&(first, _)) = pieces.first() else {
        return;
    };
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    if pieces.len() > 1 {
        let (a, b) = pieces.split_at(pieces.len() / 2);
        ask_run(j, a);
        ask_run(j, b);
    }
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the submission's asking; false (and nothing
/// changed) if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    {
        ASKINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        BULK_ASKINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(test)]
    tests::KERNEL_ASKED.with(|n| n.set(n.get() + 1));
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
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    let Journal { found, written, .. } = j;
    let mut previous = None;
    for page in found[..count].iter().map(|&at| at / PAGE) {
        if previous.replace(page) != Some(page) {
            written.insert(page, now);
        }
    }
    true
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
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // Asked when the submission started ([`ask_once`]): the journal has it.
    if first < last && j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        return Some((
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        ));
    }
    // Guarded blocks all still clean: nothing was written there, and the
    // answer is the journal's. Asking the kernel would fail (views are not
    // write-watched) and `guard`'s query walks the view's pages; for a big
    // clean view both cost more than the copy they decide. Blocks are
    // pages, so `first..last` are the blocks. `JOURNAL` is taken before
    // `GUARDS` here as in `guard`; nothing takes them the other way round.
    // Blocks known unmapped (`Guards::absent`) are not reported either.
    if guarded && first < last && {
        let g = guards();
        g.clean.range(first..last).count() == last - first
            || (first..last).all(|b| g.clean.contains(&b) || g.absent.contains(&b))
    } {
        j.asked += 1;
        return Some((
            j.asked,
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
    #[cfg(feature = "diagnostics")]
    ASKINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    tests::KERNEL_ASKED.with(|n| n.set(n.get() + 1));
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
    let guarded = if failed {
        count = 0;
        if !guarded {
            return None;
        }
        guard(first * PAGE, last * PAGE)?
    } else {
        Vec::new()
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
    }
    j.asked += 1;
    let now = j.asked;
    let Journal { found, written, .. } = j;
    // Several 4 KiB dirty addresses can refer to the same 64 KiB page.
    // Repeated entries outside a run are harmless even if the kernel's
    // list is not sorted.
    let mut previous = None;
    for page in found[..count].iter().map(|&at| at / PAGE).chain(guarded) {
        if previous.replace(page) != Some(page) {
            written.insert(page, now);
        }
    }
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
    ))
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;
// `writes` reads blocks as pages.
const _: () = assert!(BLOCK == PAGE);

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: BTreeSet<usize>,
    /// Blocks found unmapped (not committed) when a copy took them: the
    /// copy holds their zeros until the runtime maps them
    /// ([`title_memory_remapped`]). Without this, every asking found them
    /// "written" again (they cannot be made read-only) and the copy read
    /// them page by page through the kernel's failing reads, hundreds of
    /// MB per world frame.
    absent: BTreeSet<usize>,
    /// Blocks found to be in a view when an asking began there, until the
    /// runtime remaps them. Asking the system each time (`VirtualQuery`)
    /// cost 100-230 ms per world frame, more than the rest of the guard.
    views: BTreeSet<usize>,
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BTreeSet::new(),
    clean: BTreeSet::new(),
    absent: BTreeSet::new(),
    views: BTreeSet::new(),
});

fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    install();
    let mut g = guards();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // Asked under the lock: a remap in between would leave a stale view.
    if !g.views.contains(&first) {
        if !view(start, end) {
            return None;
        }
        g.views.insert(first);
    }
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    for block in first..=last {
        let open = block < last && !g.clean.contains(&block) && !g.absent.contains(&block);
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if g.protected.contains(&block) {
                // Written through the runtime, still read-only.
                g.clean.insert(block);
            } else {
                run.get_or_insert(block);
                continue;
            }
        }
        if let Some(from) = run.take() {
            protect(&mut g, from, block);
        }
    }
    Some(written)
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent.
fn protect(g: &mut Guards, from: usize, to: usize) {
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
    };
    if set(from, to) {
        note(g, from, to);
        return;
    }
    for block in from..to {
        if set(block, block + 1) {
            note(g, block, block + 1);
        } else if unmapped(block * BLOCK) {
            g.absent.insert(block);
        }
    }
}

/// Whether `[start, end)` is view memory (of a section). The title's views
/// lie in placeholders, mapped and unmapped block by block as it streams,
/// so a range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide, and a range with nothing
/// there counts as a view (its blocks are noted absent, and looked at again
/// when the runtime maps them). Ported from fxceless/victory-port
/// (GPL-3.0), `VICTORY_GUARD_HOLES`.
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (fxceless measured 570 MB a frame).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    #[cfg(test)]
    tests::QUERIED.with(|n| n.set(n.get() + 1));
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
        // A hole (a placeholder, reserved or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Whether nothing is committed at `at` (a placeholder between views).
fn unmapped(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State != MEM_COMMIT
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded.
fn open(g: &mut Guards, start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let blocks: Vec<usize> = g
        .protected
        .range(start / BLOCK..end.div_ceil(BLOCK))
        .copied()
        .collect();
    for &block in &blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
    }
    !blocks.is_empty()
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    open(&mut guards(), at, at + len);
    // While a submission's one asking stands ([`ask_once`]): its pages count
    // as written after that asking, so the refreshes that follow copy them.
    if len == 0 || !AHEAD_ON.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.ahead.is_empty() {
        j.asked += 1;
        let now = j.asked;
        for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
            j.written.insert(page, now);
        }
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    let mut g = guards();
    let range = at / BLOCK..(at + len).div_ceil(BLOCK);
    let absent: Vec<usize> = g.absent.range(range.clone()).copied().collect();
    for block in absent {
        g.absent.remove(&block);
    }
    let views: Vec<usize> = g.views.range(range.clone()).copied().collect();
    for block in views {
        g.views.remove(&block);
    }
    let blocks: Vec<usize> = g.protected.range(range).copied().collect();
    for block in blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
    }
    drop(g);
    crate::resource::evict_placed_textures(at, len);
    crate::shadow::evict_loose(at, len);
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
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    thread_local! {
        /// The view queries `guard` made on this thread (each test runs on
        /// its own).
        pub(super) static QUERIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn queried() -> usize {
        QUERIED.with(|n| n.get())
    }

    /// A view is asked about once per block an asking starts in, again
    /// only after the runtime remapped it; other memory every time.
    #[test]
    fn views_are_queried_once_until_remapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            UnmapViewOfFile,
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
        let at = queried();
        assert!(guard(view, view + 2 * BLOCK).is_some());
        assert!(guard(view + 8, view + BLOCK).is_some());
        assert_eq!(queried(), at + 1);
        // Another start block is asked about once.
        assert!(guard(view + BLOCK, view + 2 * BLOCK).is_some());
        assert!(guard(view + BLOCK, view + 2 * BLOCK).is_some());
        assert_eq!(queried(), at + 2);
        // The runtime remapped the first block: asked again.
        title_memory_remapped(view, BLOCK);
        assert!(guard(view, view + 2 * BLOCK).is_some());
        assert_eq!(queried(), at + 3);
        // Private memory is not a view, however often asked.
        let plain = vec![0u8; 2 * BLOCK];
        let p = plain.as_ptr() as usize;
        assert!(guard(p, p + 16).is_none());
        assert!(guard(p, p + 16).is_none());
        assert_eq!(queried(), at + 5);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: view as *mut _,
            })
        };
        title_memory_remapped(view, 2 * BLOCK);
    }


    thread_local! {
        /// The kernel askings `writes` made on this thread (each test runs
        /// on its own).
        pub(super) static KERNEL_ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn kernel_asked() -> usize {
        KERNEL_ASKED.with(|n| n.get())
    }

    /// A pagefile section of `blocks` blocks, mapped read-write.
    fn view(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        // SAFETY: a fresh section; the view is ours.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (blocks * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, blocks * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        view
    }

    /// Unmaps a view from [`view`], first forgetting its pages' journal
    /// entries: the next allocation there is not written.
    fn unmap(view: usize, blocks: usize) {
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        let pages = view / PAGE..(view + blocks * BLOCK) / PAGE;
        JOURNAL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .written
            .retain(|p, _| !pages.contains(p));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
        title_memory_remapped(view, blocks * BLOCK);
    }

    /// A clean guarded view is answered from the journal, without the
    /// kernel; a write to it (by the title, or announced) is still seen.
    #[test]
    fn clean_guarded_views_are_answered_from_the_journal() {
        let v = view(4);
        let (start, end) = (v, v + 4 * BLOCK);
        let first = v / PAGE;
        let asked = kernel_asked();
        // The first asking guards every block: all are written as far as
        // anyone knows.
        let (taken, all) = writes(start, end, true).expect("a view");
        assert_eq!(kernel_asked(), asked + 1);
        assert_eq!(all, (first..first + 4).map(|p| (p, taken)).collect::<Vec<_>>());
        // Clean since: the kernel is not asked, the journal answers as before.
        for _ in 0..3 {
            let (now, same) = writes(start, end, true).expect("a view");
            assert!(now > taken);
            assert_eq!(same, all);
        }
        let (_, part) = writes(v + BLOCK + 10, v + 2 * BLOCK - 10, true).expect("a view");
        assert_eq!(part, [(first + 1, taken)]);
        assert_eq!(kernel_asked(), asked + 1);

        // The title writes block 2: the handler opens it; the kernel is asked.
        // SAFETY: our view, guarded read-only; the handler gives write access.
        unsafe { ((v + 2 * BLOCK + 8) as *mut u8).write(7) };
        let (written, after) = writes(start, end, true).expect("a view");
        assert_eq!(kernel_asked(), asked + 2);
        assert_eq!(after[2], (first + 2, written));
        assert_eq!(after.iter().filter(|&&(_, w)| w == written).count(), 1);
        // SAFETY: as above, readable.
        assert_eq!(unsafe { ((v + 2 * BLOCK + 8) as *const u8).read() }, 7);
        // Guarded again, and clean.
        let (_, again) = writes(start, end, true).expect("a view");
        assert_eq!(again, after);
        assert_eq!(kernel_asked(), asked + 2);

        // Our own write through the kernel, announced.
        writing(v + 3 * BLOCK, 1);
        let (announced, after) = writes(start, end, true).expect("a view");
        assert_eq!(kernel_asked(), asked + 3);
        assert_eq!(after[3], (first + 3, announced));

        // The runtime remapped block 0.
        title_memory_remapped(v, BLOCK);
        let (remapped, after) = writes(start, end, true).expect("a view");
        assert_eq!(kernel_asked(), asked + 4);
        assert_eq!(after[0], (first, remapped));
        let (_, settled) = writes(start, end, true).expect("a view");
        assert_eq!(settled, after);
        assert_eq!(kernel_asked(), asked + 4);

        // An empty range is not answered from the guards.
        let _ = writes(v, v, true);
        assert_eq!(kernel_asked(), asked + 5);
        unmap(v, 4);
    }

    /// A range only partly guarded and clean asks the kernel.
    #[test]
    fn partly_clean_ranges_ask_the_kernel() {
        let v = view(2);
        let asked = kernel_asked();
        // Only block 0 is guarded.
        let _ = writes(v, v + BLOCK, true).expect("a view");
        assert_eq!(kernel_asked(), asked + 1);
        let (now, both) = writes(v, v + 2 * BLOCK, true).expect("a view");
        assert_eq!(kernel_asked(), asked + 2);
        assert_eq!(both.last(), Some(&(v / PAGE + 1, now)));
        // Both guarded and clean now.
        let _ = writes(v, v + 2 * BLOCK, true).expect("a view");
        assert_eq!(kernel_asked(), asked + 2);
        // Not guarded askers (texture hashes) never take the journal's word.
        assert!(writes(v, v + 2 * BLOCK, false).is_none());
        assert_eq!(kernel_asked(), asked + 3);
        unmap(v, 2);
    }

    /// The submission's asking is one for the process: tests that make one
    /// take turns.
    static ONE_ASKING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A range that begins in a hole is judged by what follows the hole:
    /// committed private memory is no view.
    #[test]
    fn a_range_from_a_hole_into_private_memory_is_no_view() {
        // SAFETY: a fresh reservation of ours, its second block committed.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 2 * BLOCK, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        // SAFETY: as above.
        let q = unsafe { VirtualAlloc((p + BLOCK) as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_eq!(q, p + BLOCK);
        assert!(!super::view(p, p + 2 * BLOCK));
        // SAFETY: our reservation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A submission's one asking answers every range inside it without the
    /// kernel; our own writes announced meanwhile count as written after
    /// it; once it ends, the kernel is asked again and sees the rest.
    #[test]
    fn one_asking_answers_a_submissions_ranges() {
        let _one = ONE_ASKING.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                8 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let page = |n: usize| p / PAGE + n;
        // SAFETY: committed pages of ours.
        unsafe {
            ((p + PAGE + 8) as *mut u8).write(1);
            ((p + 6 * PAGE) as *mut u8).write(2);
        }
        let asked = kernel_asked();
        // Two ranges a few pages apart: one kernel asking.
        ask_once(&[(p + 5 * PAGE, p + 7 * PAGE), (p + PAGE, p + 2 * PAGE)]);
        assert_eq!(kernel_asked(), asked + 1);
        let (now, a) = writes(p + PAGE, p + 2 * PAGE, true).expect("watched");
        assert_eq!(a, [(page(1), now)]);
        let (same, b) = writes(p + 5 * PAGE, p + 7 * PAGE, true).expect("watched");
        assert_eq!((same, b), (now, vec![(page(6), now)]));
        // Pages between the two lie in the asking too.
        let (_, c) = writes(p + 3 * PAGE, p + 4 * PAGE, true).expect("watched");
        assert!(c.is_empty());
        assert_eq!(kernel_asked(), asked + 1);
        // The title writes page 3 now: this submission does not see it. Our
        // own write into page 4, announced, it does.
        // SAFETY: as above.
        unsafe { ((p + 3 * PAGE) as *mut u8).write(3) };
        writing(p + 4 * PAGE + 16, 4);
        let (_, d) = writes(p + 3 * PAGE, p + 5 * PAGE, true).expect("watched");
        assert_eq!(d.iter().map(|w| w.0).collect::<Vec<_>>(), [page(4)]);
        assert!(d[0].1 > now);
        assert_eq!(kernel_asked(), asked + 1);
        // Outside the asking: the kernel, as before.
        let _ = writes(p, p + PAGE, true).expect("watched");
        assert_eq!(kernel_asked(), asked + 2);
        ask_once_end();
        let (later, e) = writes(p + 3 * PAGE, p + 5 * PAGE, true).expect("watched");
        assert_eq!(kernel_asked(), asked + 3);
        assert_eq!(e.iter().map(|w| w.0).collect::<Vec<_>>(), [page(3), page(4)]);
        assert_eq!(e[0].1, later);
        // The journal forgets the pages first: the next allocation there is
        // not written.
        JOURNAL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .written
            .retain(|n, _| !(page(0)..page(8)).contains(n));
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Memory that is not write-watched is left out of the asking: its
    /// ranges ask as before.
    #[test]
    fn a_submissions_asking_leaves_unwatched_memory_to_writes() {
        let _one = ONE_ASKING.lock().unwrap_or_else(|e| e.into_inner());
        let plain = vec![0u8; 2 * PAGE];
        let at = plain.as_ptr() as usize;
        let asked = kernel_asked();
        ask_once(&[(at, at + PAGE)]);
        assert_eq!(kernel_asked(), asked + 1);
        assert!(writes(at, at + PAGE, false).is_none());
        assert_eq!(kernel_asked(), asked + 2);
        ask_once_end();
    }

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
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // Two kernel pages fall within the same title page.
        // SAFETY: committed pages of ours.
        unsafe {
            ((p + PAGE + 8) as *mut u8).write(1);
            ((p + PAGE + KERNEL_PAGE + 8) as *mut u8).write(2);
        }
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
}
