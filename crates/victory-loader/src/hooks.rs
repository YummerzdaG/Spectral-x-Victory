//! Opt-in compatibility hooks for known title builds.
//!
//! Only per-build offsets and short byte signatures live here (asset policy:
//! nothing of the title itself). Every hook checks the build's hash and the
//! exact bytes it replaces, and does nothing otherwise.

use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// First 16 hex digits of the BLAKE3 of the Series X 1.0.2.1 executable.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// One code patch: `rva` must hold exactly `expect` before `new` is written.
struct Patch {
    what: &'static str,
    rva: usize,
    expect: &'static [u8],
    new: &'static [u8],
}

/// The title picks its upscaler by type: 6 is its own temporal AA pass, 7
/// AMD FidelityFX. The function answering "which type" returns 7 only on a
/// Series S (console kind 6) whose capability word has bit 0x40. Answering 7
/// always gives a Series X the FidelityFX path at Series X sizes, which the
/// FidelityFX shim can hand to DLSS.
const FSR_PATH: &[Patch] = &[Patch {
    what: "upscaler type: always AMD FidelityFX (7)",
    rva: 0x7e93f0,
    // sub rsp, 0x28; cmp byte ptr [rip + disp32], ... (first 6 bytes)
    expect: &[0x48, 0x83, 0xEC, 0x28, 0x80, 0x3D],
    // mov eax, 7; ret
    new: &[0xB8, 0x07, 0x00, 0x00, 0x00, 0xC3],
}];

static WANT_FSR_PATH: AtomicBool = AtomicBool::new(false);

/// Ask for [`FSR_PATH`] in the next image mapped (the title's executable).
pub fn use_fsr_path(on: bool) {
    WANT_FSR_PATH.store(on, Ordering::Relaxed);
}

pub(crate) fn fsr_path_wanted() -> bool {
    WANT_FSR_PATH.load(Ordering::Relaxed)
}

/// Applies [`FSR_PATH`] if the build and bytes match.
///
/// # Safety
/// `base` is the mapped image whose original BLAKE3 is `hash`, and no title
/// code is running yet.
pub(crate) unsafe fn force_fsr_path(base: usize, hash: &blake3::Hash) -> bool {
    hash.to_hex().starts_with(BUILD_1_0_2_1)
        // SAFETY: forwarded from this function's contract.
        && FSR_PATH.iter().all(|p| unsafe { apply(base, p) })
}

/// # Safety
/// See `force_fsr_path`.
unsafe fn apply(base: usize, p: &Patch) -> bool {
    let at = (base + p.rva) as *mut u8;
    // SAFETY: the offset is inside the mapped .text of this exact build.
    let now = unsafe { std::slice::from_raw_parts(at, p.expect.len()) };
    if now != p.expect || p.new.len() != p.expect.len() {
        tracing::warn!(what = p.what, "hook skipped: the bytes are not the expected ones");
        return false;
    }
    let mut old = 0;
    // SAFETY: changing the protection of those bytes only, restored below.
    if unsafe { VirtualProtect(at as _, p.new.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return false;
    }
    // SAFETY: writable now; the bytes are the ones checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(p.new.as_ptr(), at, p.new.len());
        VirtualProtect(at as _, p.new.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, p.new.len());
    }
    tracing::info!(what = p.what, "hook applied");
    true
}
