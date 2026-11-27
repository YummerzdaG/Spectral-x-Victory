//! Title memory committed when first touched (`VICTORY_XMEM_LAZY_COMMIT=1`,
//! off by default; `=check` adds the checks below).
//!
//! The title commits its big blocks whole (`XMemVirtualAlloc` with
//! `MEM_COMMIT`), and much of them is never written: upstream VIctory #3435
//! counted 1,185 of 1,547 MiB never written in 75 s. Every committed byte
//! counts against the PC's commit limit, written or not, and on a 32 GB PC
//! with another big program open the game's 30-35 GB reached 95-99% of it
//! (11-26). With this switch, writable blocks of [`LEAST`] or more are only
//! reserved, and each 64 KiB piece (the guards' block, [`crate::watch`]) is
//! committed at its first touch, in [`on_fault`]. Upstream #3438
//! (Luislariosss) has the idea; this is ours, fitted to how our GPU side
//! reads title memory:
//!
//! - Reads of title memory by our GPU side that find a piece uncommitted
//!   take zeros (`host::read_sparse`, the guards' "absent" blocks), which is
//!   what an untouched committed piece holds: they commit nothing.
//! - Our own writes (copy-backs) fault like the title's and commit here; a
//!   copy that asks Windows first ([`commit`] from `host::writable`)
//!   commits the range before it asks.
//! - Windows' own reads and writes into title memory (`ReadFile`, `fread`,
//!   DirectStorage reads, `WriteFile`, `fwrite`) fail on a reserved page
//!   instead of faulting: the runtime commits their ranges first
//!   (`kernel_will_write`, [`kernel_will_read`]).
//! - A piece committed here is title memory the runtime committed late, as
//!   when the title commits part of a reservation: the guards' notes that it
//!   was uncommitted go ([`crate::watch::title_memory_committed`]).
//!
//! `=check` also takes each fault's region from Windows and counts a fault
//! in a block that is no longer the one recorded (the title freed it with
//! its own `VirtualFree`, which the runtime does not see, and something
//! else was made there): such a fault is left to the other handlers, as
//! without the switch. The counts are in the frame log's line ([`line`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// The least block whose commit waits for the first touch.
const LEAST: usize = 4 << 20;
/// What one fault commits: the guards' block.
const PIECE: usize = 64 << 10;

/// 0 off, 1 on, 2 on with checks.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_XMEM_LAZY_COMMIT").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

/// A block whose commit waits: where its reservation starts (Windows'
/// `AllocationBase`), where it ends, and the protection it was asked with.
#[derive(Clone, Copy)]
struct Block {
    base: usize,
    end: usize,
    protect: u32,
}

/// Blocks by their first byte.
static BLOCKS: RwLock<BTreeMap<usize, Block>> = RwLock::new(BTreeMap::new());

/// Bytes asked for and only reserved; bytes committed since by a touch;
/// faults that committed (title or our own code), ranges Windows was to
/// read or write that committed, copies that asked first and committed,
/// commits that failed, faults in a block no longer the one recorded
/// (`=check`).
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const RESERVED: usize = 0;
const COMMITTED: usize = 1;
const FAULTS: usize = 2;
const KERNEL: usize = 3;
const ASKED: usize = 4;
const FAILED: usize = 5;
const STALE: usize = 6;

/// What `XMemVirtualAlloc` should do with a commit of `size` bytes at
/// protection `protect`: true, reserve only (the caller then calls
/// [`title_memory_lazy`] with where it landed).
pub fn title_memory_lazy_wanted(size: usize, protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, PAGE_READWRITE};
    mode() != 0 && size >= LEAST && protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0
}

/// The title's `[at, at + len)` is reserved where it asked for a commit:
/// committed piece by piece when touched. `base` is the reservation's
/// start (`at` itself for a new one).
pub fn title_memory_lazy(base: usize, at: usize, len: usize, protect: u32) {
    if len == 0 {
        return;
    }
    install();
    let end = at.saturating_add(len);
    let mut blocks = BLOCKS.write().unwrap_or_else(|e| e.into_inner());
    drop_overlaps(&mut blocks, at, end);
    blocks.insert(at, Block { base, end, protect });
    STATS[RESERVED].fetch_add(len as u64, Ordering::Relaxed);
}

/// A new reservation `[at, at + len)`: blocks recorded there before were
/// freed by the title (with its own `VirtualFree`), and are forgotten.
pub fn title_memory_reserving(at: usize, len: usize) {
    if mode() == 0 || at == 0 {
        return;
    }
    let mut blocks = BLOCKS.write().unwrap_or_else(|e| e.into_inner());
    drop_overlaps(&mut blocks, at, at.saturating_add(len));
}

fn drop_overlaps(blocks: &mut BTreeMap<usize, Block>, at: usize, end: usize) {
    let gone: Vec<usize> = blocks
        .range(..end)
        .rev()
        .take_while(|(_, b)| b.end > at)
        .map(|(&start, _)| start)
        .collect();
    for start in gone {
        blocks.remove(&start);
    }
}

/// The block that holds `at`, as recorded.
fn block_at(at: usize) -> Option<(usize, Block)> {
    let blocks = BLOCKS.read().unwrap_or_else(|e| e.into_inner());
    blocks.range(..=at).next_back().filter(|(_, b)| at < b.end).map(|(&s, &b)| (s, b))
}

/// Commits the reserved pieces of waiting blocks in `[at, at + len)`.
/// Returns whether anything was committed.
pub(crate) fn commit(at: usize, len: usize) -> bool {
    if mode() == 0 || len == 0 {
        return false;
    }
    let end = at.saturating_add(len);
    let mut any = false;
    let mut p = at;
    while p < end {
        let Some((start, block)) = block_at(p) else {
            // The next recorded block after `p`, if one starts before `end`.
            let next = BLOCKS.read().unwrap_or_else(|e| e.into_inner()).range(p..end).next().map(|(&s, _)| s);
            match next {
                Some(s) => {
                    p = s;
                    continue;
                }
                None => break,
            }
        };
        let to = end.min(block.end);
        let mut piece = (p / PIECE * PIECE).max(start);
        while piece < to {
            let piece_end = ((piece / PIECE + 1) * PIECE).min(block.end);
            if commit_piece(piece, piece_end, block) == Some(true) {
                any = true;
            }
            piece = piece_end;
        }
        p = to;
    }
    any
}

/// Commits `[from, to)` if Windows says it is reserved in `block`'s
/// reservation: Some(true) committed now, Some(false) already committed,
/// None not ours (another reservation is there) or the commit failed.
fn commit_piece(from: usize, to: usize, block: Block) -> Option<bool> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualAlloc, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(from as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.AllocationBase as usize != block.base {
        STATS[STALE].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if info.State == MEM_COMMIT {
        return Some(false);
    }
    if info.State != MEM_RESERVE {
        STATS[STALE].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let len = to - from;
    // SAFETY: pages of a reservation the title asked us to commit.
    let at = unsafe { VirtualAlloc(from as *const _, len, MEM_COMMIT, block.protect) };
    if at.is_null() {
        STATS[FAILED].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    STATS[COMMITTED].fetch_add(len as u64, Ordering::Relaxed);
    crate::watch::title_memory_committed(from, len);
    Some(true)
}

/// Before Windows reads title memory `[at, at + len)` (a `WriteFile` from
/// it): its waiting pieces are committed, as Windows does not fault into
/// [`on_fault`].
pub fn kernel_will_read(at: usize, len: usize) {
    if commit(at, len) {
        STATS[KERNEL].fetch_add(1, Ordering::Relaxed);
    }
}

/// [`crate::watch::writing`]'s half for waiting blocks.
pub(crate) fn kernel_will_write(at: usize, len: usize) {
    kernel_will_read(at, len);
}

/// Before a copy asks Windows whether `[at, at + len)` is writable.
pub(crate) fn before_asking(at: usize, len: usize) {
    if commit(at, len) {
        STATS[ASKED].fetch_add(1, Ordering::Relaxed);
    }
}

/// Puts [`on_fault`] first in the line of handlers, once.
fn install() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    static ONCE: std::sync::Once = std::sync::Once::new();
    // The switches the handler's path reads, read here: reading the
    // environment allocates, and a fault may come in the middle of an
    // allocation.
    crate::watch::absent_mode();
    // SAFETY: the handler reads the record it is given, our table and
    // Windows' page states, and commits pages of our blocks.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    });
}

/// A fault on a reserved piece of a waiting block commits that piece and
/// runs the instruction again. A read by the GPU side's guarded copy is
/// left to its handler (it takes zeros; nothing is committed).
unsafe extern "system" fn on_fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH};
    // SAFETY: the system passes the exception being dispatched.
    let (r, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    const READ: usize = 0;
    if r.ExceptionInformation[0] == READ && crate::plaincopy::guarded_rip(context.Rip) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let at = r.ExceptionInformation[1];
    let Some((start, block)) = block_at(at) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let from = (at / PIECE * PIECE).max(start);
    let to = ((at / PIECE + 1) * PIECE).min(block.end);
    match commit_piece(from, to, block) {
        Some(true) => {
            STATS[FAULTS].fetch_add(1, Ordering::Relaxed);
            EXCEPTION_CONTINUE_EXECUTION
        }
        // Committed by another thread since this one faulted: again, when
        // the page has the block's protection (a guard of ours is another
        // handler's to open).
        Some(false) if writable_as(at, block.protect) => EXCEPTION_CONTINUE_EXECUTION,
        _ => EXCEPTION_CONTINUE_SEARCH,
    }
}

fn writable_as(at: usize, protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == protect
}

/// Whether the title's `XMemVirtualQuery` should say a reserved range at
/// `at` is committed: it is part of a waiting block (the title committed
/// it), with the protection it asked for.
pub fn title_memory_query(at: usize) -> Option<u32> {
    if mode() == 0 {
        return None;
    }
    block_at(at).map(|(_, b)| b.protect)
}

/// The frame log's line: what waits, what touches committed and why.
pub(crate) fn line() {
    if mode() == 0 {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|v| v.load(Ordering::Relaxed)).collect();
    if s[RESERVED] == 0 {
        return;
    }
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    tracing::info!(
        "title memory committed at first touch (VICTORY_XMEM_LAZY_COMMIT): {:.0} MB asked for in blocks of 4 MiB or more, {:.0} MB of it committed so far ({:.1}%), {:.0} MB never touched; faults that committed {}, Windows reads and writes that committed first {}, copies that committed before asking {}, commits that failed {}, faults in a block no longer recorded {}",
        mb(s[RESERVED]),
        mb(s[COMMITTED]),
        if s[RESERVED] > 0 { 100.0 * s[COMMITTED] as f64 / s[RESERVED] as f64 } else { 0.0 },
        mb(s[RESERVED].saturating_sub(s[COMMITTED])),
        s[FAULTS],
        s[KERNEL],
        s[ASKED],
        s[FAILED],
        s[STALE],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualQuery,
    };

    fn state(at: usize) -> u32 {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        info.State
    }

    /// Only the touched pieces get committed; they read zero; a block
    /// freed and made again elsewhere is not committed by a stale record.
    #[test]
    fn touched_pieces_commit() {
        // Run with VICTORY_XMEM_LAZY_COMMIT=check (the switch is read once).
        if mode() == 0 {
            eprintln!("skipped: VICTORY_XMEM_LAZY_COMMIT is not set");
            return;
        }
        let len = 8 << 20;
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        title_memory_lazy(at, at, len, PAGE_READWRITE);
        let p = (at + 3 * PIECE + 100) as *mut u8;
        unsafe {
            assert_eq!(p.read_volatile(), 0);
            p.write_volatile(7);
            assert_eq!(p.read_volatile(), 7);
        }
        assert_eq!(state(at + 3 * PIECE), MEM_COMMIT);
        assert_eq!(state(at + 4 * PIECE), MEM_RESERVE);
        assert_eq!(state(at), MEM_RESERVE);
        // Windows' writes: committed first.
        kernel_will_read(at + 10 * PIECE + 5, 2 * PIECE);
        for k in 10..13 {
            assert_eq!(state(at + k * PIECE), MEM_COMMIT, "{k}");
        }
        assert_eq!(state(at + 13 * PIECE), MEM_RESERVE);
        assert_eq!(title_memory_query(at + 20 * PIECE), Some(PAGE_READWRITE));
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        // Gone: a stale record commits nothing.
        assert!(!commit(at, PIECE));
        title_memory_reserving(at, len);
        assert_eq!(title_memory_query(at + PIECE), None);
    }
}
