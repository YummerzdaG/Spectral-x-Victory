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

use std::collections::{BTreeMap, HashSet};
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
    // The write sites census keeps the title's reservations for its tables.
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::sites::reserved(at, len, protect);
    if !skip_back() || at == 0 || len == 0 {
        return;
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
    true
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
