//! `VICTORY_SKIP_WC_BACK=1` and `VICTORY_SKIP_WC_COMPARE=1`, an EXPERIMENT,
//! both off by default. Ported by hand from fxceless/victory-fork #868
//! (Chipsraine, 4e34eb04): what shaders write to card copies of title memory
//! that the title reserved write-combining (memory the console's CPU writes
//! and does not read back) is not fetched back into title memory; with the
//! compare switch (it implies the other) those copies are not hashed or
//! compared on the card either. The CPU's changes are still sent up, and the
//! landing still closes the flights' declared writes, so nothing waits
//! forever.
//!
//! Wrong if the title's CPU reads such memory after the card wrote it (at
//! that address or at another view of the same physical pages), or writes
//! part of a page the card wrote (the next upload sends stale bytes there).
//!
//! Unlike #868: a range or piece is judged by its own title addresses (all
//! of it inside one write-combining reservation), not by where its copy
//! starts, since a window copy may cross reservations; #868's census is not
//! ported; a left-out range whose physical pages also show at an address
//! outside write-combining memory is logged (the first time it is seen).
//!
//! `VICTORY_WC_TRAP=1` (diagnostic, with `VICTORY_SKIP_WC_BACK=1`): the host
//! pages of every piece left on the card are guarded, and the first touch of
//! each afterwards is counted by kind (a read or a write of bytes the card
//! wrote and we left there, or a touch of the page outside them) and by the
//! code that touched it, so a CPU read of stale bytes shows by name. It sees
//! only a page's first touch after a leave (a write there first hides a
//! later read), and the faults cost time: a correctness arm, not a timing
//! one.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The console's `PAGE_WRITECOMBINE` (the host's value too).
const WRITE_COMBINE: u32 = 0x400;

/// Reservations at an address of the runtime's choice, by start: bytes and
/// the protection the title asked for (before the runtime cleans it).
static RESERVATIONS: Mutex<BTreeMap<usize, (usize, u32)>> = Mutex::new(BTreeMap::new());

/// Pieces left on the card (count, bytes), and declared ranges left out of
/// the compare.
pub(crate) static LEFT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Declared ranges already looked at for other views, and how many showed
/// pages outside write-combining memory.
static LOOKED: Mutex<Option<HashSet<(usize, usize)>>> = Mutex::new(None);
pub(crate) static ELSEWHERE: AtomicU64 = AtomicU64::new(0);

/// The runtime reserved `[at, at + len)` for the title (`XMemVirtualAlloc`
/// at an address of its choice) with the title's own `protect`. Kept only
/// with a switch on.
pub fn title_memory_reserved(at: usize, len: usize, protect: u32) {
    if !skip_back() || at == 0 || len == 0 {
        return;
    }
    if len >= 8 << 20 {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 128 {
            tracing::info!(
                "VICTORY_SKIP_WC: title reservation {at:#x}..{:#x} ({} MB), protect {protect:#x}{}",
                at + len,
                len >> 20,
                if protect & WRITE_COMBINE != 0 { " (write-combining)" } else { "" }
            );
        }
    }
    RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, (len, protect));
}

/// `VICTORY_SKIP_WC_BACK=1` (or the compare switch): pieces of write-combining
/// title memory the card wrote are not fetched back.
pub(crate) fn skip_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = skip_compare() || std::env::var_os("VICTORY_SKIP_WC_BACK").is_some_and(|v| v == "1");
        if on {
            tracing::warn!(
                "VICTORY_SKIP_WC_BACK=1: shader writes to write-combining title memory are NOT copied back (experiment, #868)"
            );
        }
        on
    })
}

/// `VICTORY_SKIP_WC_COMPARE=1`: declared writes to write-combining title
/// memory are not hashed or compared on the card either.
pub(crate) fn skip_compare() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SKIP_WC_COMPARE").is_some_and(|v| v == "1");
        if on {
            tracing::warn!(
                "VICTORY_SKIP_WC_COMPARE=1: copies of write-combining title memory are not hashed or compared on the card (experiment, #868)"
            );
        }
        on
    })
}

/// Whether title memory `[lo, hi)` lies inside one reservation the title
/// asked write-combining.
fn inside_wc(lo: usize, hi: usize) -> bool {
    RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=lo)
        .next_back()
        .is_some_and(|(&base, &(len, protect))| protect & WRITE_COMBINE != 0 && hi <= base.saturating_add(len))
}

/// With [`skip_back`]: whether a piece the card wrote, title memory
/// `[lo, hi)`, stays on the card (counted).
pub(crate) fn leave_piece(lo: usize, hi: usize) -> bool {
    if !skip_back() || !inside_wc(lo, hi) {
        return false;
    }
    let n = LEFT[0].fetch_add(1, Ordering::Relaxed) + 1;
    let b = LEFT[1].fetch_add((hi - lo) as u64, Ordering::Relaxed) + (hi - lo) as u64;
    if n.is_power_of_two() {
        tracing::info!("VICTORY_SKIP_WC_BACK: {n} pieces ({} MB) of write-combining memory left on the card so far", b >> 20);
    }
    if trapping() {
        guard(lo, hi);
    }
    true
}

/// `VICTORY_WC_TRAP=1`: pages of pieces left on the card are guarded and
/// their first touches counted (with [`skip_back`] only).
pub(crate) fn trapping() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = skip_back() && std::env::var_os("VICTORY_WC_TRAP").is_some_and(|v| v == "1");
        if on {
            tracing::warn!("VICTORY_WC_TRAP=1: pages left on the card are guarded and their first touches counted (diagnostic)");
        }
        on
    })
}

const PAGE: usize = 4096;
const GUARD_PAGE_VIOLATION: i32 = 0x8000_0001_u32 as i32;

/// Guarded pages (start) and the bytes the card wrote there that were left
/// on the card; touches of those bytes by the code that touched them (its
/// address, the access: 0 read, 1 write, 8 execute); the first few touches.
#[derive(Default)]
struct Trap {
    pages: HashMap<usize, Vec<(usize, usize)>>,
    by_code: HashMap<(usize, usize), u64>,
    first: Vec<(usize, usize, usize)>,
    said: usize,
}
static TRAP: Mutex<Option<Trap>> = Mutex::new(None);

/// Pages guarded, pages that could not be, first touches that read bytes the
/// card wrote, that wrote them, that read such a page elsewhere, that wrote
/// it elsewhere (the next upload of the page sends the stale bytes up too).
pub(crate) static TRAPPED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Guards the host pages of `[lo, hi)` (those not guarded already by
/// someone else) and notes the bytes.
fn guard(lo: usize, hi: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualProtect, VirtualQuery,
    };
    if lo >= hi {
        return;
    }
    install_trap();
    let mut g = TRAP.lock().unwrap_or_else(|e| e.into_inner());
    let t = g.get_or_insert_with(Trap::default);
    let (start, end) = (lo & !(PAGE - 1), hi.next_multiple_of(PAGE));
    let mut at = start;
    while at < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            TRAPPED[1].fetch_add(((end - at) / PAGE) as u64, Ordering::Relaxed);
            return;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).clamp(at + PAGE, end);
        let ours = if info.State != MEM_COMMIT || info.Protect == 0 || info.Protect & PAGE_NOACCESS != 0 {
            false
        } else if info.Protect & PAGE_GUARD != 0 {
            (at..next).step_by(PAGE).all(|p| t.pages.contains_key(&p))
        } else {
            let mut old = 0;
            // SAFETY: committed pages of title memory; only the guard bit is added.
            let done = unsafe { VirtualProtect(at as *const _, next - at, info.Protect | PAGE_GUARD, &mut old) } != 0;
            let slot = if done { 0 } else { 1 };
            TRAPPED[slot].fetch_add(((next - at) / PAGE) as u64, Ordering::Relaxed);
            done
        };
        if ours {
            for p in (at..next).step_by(PAGE) {
                let bytes = t.pages.entry(p).or_default();
                bytes.push((lo.max(p), hi.min(p + PAGE)));
                if bytes.len() > 8 {
                    let (a, b) = bytes.iter().fold((usize::MAX, 0), |(a, b), &(x, y)| (a.min(x), b.max(y)));
                    *bytes = vec![(a, b)];
                }
            }
        }
        at = next;
    }
}

/// Registers the handler that takes touches of pages [`guard`] guarded,
/// once, ahead of the others.
fn install_trap() {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_guard(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let (r, c) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
        if r.ExceptionCode != GUARD_PAGE_VIOLATION || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (access, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        let mut g = TRAP.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = g.as_mut() else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        // The system took the guard off as it raised this; not ours if we
        // never guarded the page.
        let Some(bytes) = t.pages.remove(&(at & !(PAGE - 1))) else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        let card = bytes.iter().any(|&(a, b)| a <= at && at < b);
        let slot = match (card, access) {
            (true, 0) => 2,
            (true, _) => 3,
            (false, 0) => 4,
            _ => 5,
        };
        TRAPPED[slot].fetch_add(1, Ordering::Relaxed);
        if card {
            let code = c.Rip as usize;
            *t.by_code.entry((code, access)).or_default() += 1;
            if t.first.len() < 32 {
                t.first.push((at, code, access));
            }
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches the trap's state.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_guard));
    });
}

/// `module+offset` for code at `at`, or the bare address.
fn locate(at: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: looks up the module holding `at`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            at as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return format!("{at:#x}");
    }
    let mut path = [0u16; 260];
    // SAFETY: a loaded module; the buffer's length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    format!("{}+{:#x}", path.rsplit('\\').next().unwrap_or(&path), at - module as usize)
}

/// The meter's line for [`trapping`]: this window's counts per frame, the
/// first touches of card-written bytes not yet told, and the code that
/// touched them most since the start.
pub(crate) fn trap_report(frames: f64) {
    let n = TRAPPED.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let (fresh, top, guarded) = {
        let mut g = TRAP.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = g.as_mut() else {
            return;
        };
        let fresh = t.first[t.said..].to_vec();
        t.said = t.first.len();
        let mut top: Vec<((usize, usize), u64)> = t.by_code.iter().map(|(&k, &v)| (k, v)).collect();
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        top.truncate(8);
        (fresh, top, t.pages.len())
    };
    tracing::info!(
        "VICTORY_WC_TRAP per frame: {:.0} pages guarded ({:.0} could not be), first touches: {:.1} reads of bytes the \
         card wrote and we left there, {:.1} writes into them; elsewhere on those pages {:.0} reads, {:.1} writes; \
         {} pages wait",
        n[0] as f64 / frames,
        n[1] as f64 / frames,
        n[2] as f64 / frames,
        n[3] as f64 / frames,
        n[4] as f64 / frames,
        n[5] as f64 / frames,
        guarded
    );
    let kind = |a: usize| match a {
        0 => "read",
        1 => "write",
        _ => "execute",
    };
    for (at, code, access) in fresh {
        tracing::warn!("VICTORY_WC_TRAP: {} of card-written byte {at:#x} by {}", kind(access), locate(code));
    }
    if !top.is_empty() {
        let list: Vec<String> =
            top.iter().map(|&((code, access), k)| format!("{} {} x{k}", kind(access), locate(code))).collect();
        tracing::info!("VICTORY_WC_TRAP since the start, by code: {}", list.join(", "));
    }
}

/// With [`skip_compare`]: whether a declared write, title memory `[lo, hi)`,
/// is left out of the compare (counted; the first time, its physical pages'
/// other views are looked at and any outside write-combining memory logged).
pub(crate) fn leave_range(lo: usize, hi: usize) -> bool {
    if !skip_compare() || lo >= hi || !inside_wc(lo, hi) {
        return false;
    }
    let n = LEFT[2].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!("VICTORY_SKIP_WC_COMPARE: {n} declared ranges of write-combining memory left out of the compare so far");
    }
    let first = LOOKED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashSet::new).insert((lo, hi));
    if first {
        let outside: Vec<usize> =
            crate::inplace::other_views(lo, hi - lo).into_iter().filter(|&a| !inside_wc(a, a + 1)).collect();
        if let Some(&at) = outside.first() {
            let k = ELSEWHERE.fetch_add(1, Ordering::Relaxed) + 1;
            if k <= 32 {
                tracing::warn!(
                    "VICTORY_SKIP_WC_COMPARE: left-out range {lo:#x}..{hi:#x} shows pages also at {} address(es) outside \
                     write-combining memory (first {at:#x}); a CPU read there would see stale bytes",
                    outside.len()
                );
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    fn counts() -> [u64; 6] {
        TRAPPED.each_ref().map(|c| c.load(Ordering::Relaxed))
    }

    #[test]
    fn guarded_pages_tell_their_first_touch_by_kind_and_code() {
        // SAFETY: a fresh allocation, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        let start = counts();
        // The card wrote bytes 64..128 of page 1 and the first 16 of page 2.
        guard(p + PAGE + 64, p + PAGE + 128);
        guard(p + 2 * PAGE, p + 2 * PAGE + 16);
        assert_eq!(counts()[0] - start[0], 2);
        // SAFETY: committed pages of ours throughout.
        unsafe {
            // A read of card-written bytes; the page is open after it, so a
            // second read there is not seen.
            assert_eq!(((p + PAGE + 80) as *const u8).read_volatile(), 0);
            assert_eq!(((p + PAGE + 90) as *const u8).read_volatile(), 0);
            // A write elsewhere on page 2.
            ((p + 2 * PAGE + 100) as *mut u8).write_volatile(7);
            // Page 0 was never guarded.
            (p as *mut u8).write_volatile(1);
        }
        let d: Vec<u64> = counts().iter().zip(start).map(|(a, b)| a - b).collect();
        assert_eq!(d[2..], [1, 0, 0, 1]);
        // Guarded again, then a write into card-written bytes.
        guard(p + PAGE + 64, p + PAGE + 128);
        // SAFETY: as above.
        unsafe { ((p + PAGE + 64) as *mut u8).write_volatile(3) };
        let d: Vec<u64> = counts().iter().zip(start).map(|(a, b)| a - b).collect();
        assert_eq!(d[0], 3);
        assert_eq!(d[2..], [1, 1, 0, 1]);
        {
            let g = TRAP.lock().unwrap();
            let t = g.as_ref().unwrap();
            let read = t.first.iter().find(|f| f.0 == p + PAGE + 80).expect("the read is told");
            let write = t.first.iter().find(|f| f.0 == p + PAGE + 64).expect("the write is told");
            assert_eq!((read.2, write.2), (0, 1));
            assert!(locate(read.1).contains('+'), "code in a module: {}", locate(read.1));
            assert!(t.pages.keys().all(|&k| k < p || k >= p + 4 * PAGE), "every guarded page of ours was touched");
        }
        // SAFETY: the allocation made above.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }
}
