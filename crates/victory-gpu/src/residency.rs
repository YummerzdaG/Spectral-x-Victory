//! Room in the PC's commit for the texture pass (`VICTORY_LOW_COMMIT=1`; off
//! by default; after codec-d/cool_fox ab75ac3e02, "back off refused GPU pool
//! growth and defer uploads under low commit").
//!
//! On a PC near its commit limit (16-32 GB of RAM, or a big run beside other
//! work) the pass that uploads textures picked by index kept asking for
//! upload memory: each refused allocation came back as E_OUTOFMEMORY, and the
//! next texture asked again at once. With the switch the pass leaves some
//! commit for the title's own allocations and the submissions in flight: it
//! does not start, or stops between textures, while less than
//! [`RESERVE`] is left to commit (asked at most every 32 ms), and for half a
//! second after an upload buffer was refused for want of memory. The slots
//! it leaves stay due and are taken up by a later pass.

use std::sync::atomic::{AtomicU64, Ordering};

const GIB: u64 = 1 << 30;

/// What the pass leaves to commit for others.
const RESERVE: u64 = 4 * GIB;

/// The next time the commit left is asked, and what it was.
static NEXT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE: AtomicU64 = AtomicU64::new(u64::MAX);
/// Until when uploads wait after a refusal.
static RETRY_AT: AtomicU64 = AtomicU64::new(0);
/// Passes and textures held back, for the frame-rate line.
pub(crate) static HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `VICTORY_LOW_COMMIT=1`.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LOW_COMMIT").is_ok_and(|v| v.trim() == "1"))
}

/// What is left to commit (bytes), if Windows says.
fn commit_left() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPageFile)
}

/// An allocation for an upload failed with `error`: for want of memory, the
/// pass waits half a second.
pub(crate) fn allocation_error(error: &windows::core::Error) {
    if on() && error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_AT.fetch_max(crate::host::now_ms().saturating_add(500), Ordering::Relaxed);
    }
}

/// Whether the texture pass may upload now (always, without the switch).
pub(crate) fn admit_texture_pass() -> bool {
    if !on() {
        return true;
    }
    let now = crate::host::now_ms();
    if now < RETRY_AT.load(Ordering::Relaxed) {
        return false;
    }
    let next = NEXT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_SAMPLE.compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed).is_ok()
        && let Some(left) = commit_left()
    {
        AVAILABLE.store(left, Ordering::Relaxed);
    }
    has_reserve(AVAILABLE.load(Ordering::Relaxed))
}

fn has_reserve(left: u64) -> bool {
    left >= RESERVE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pass_leaves_four_gigabytes_to_commit() {
        assert!(!has_reserve(277 << 20));
        assert!(!has_reserve(4 * GIB - 1));
        assert!(has_reserve(4 * GIB));
        assert!(commit_left().is_some_and(|left| left > 0));
    }
}
