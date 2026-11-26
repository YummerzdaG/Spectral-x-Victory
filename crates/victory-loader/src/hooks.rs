//! Opt-in code patches for one known title build, both off by default:
//! `VICTORY_SERIES_S_QUALITY=1` and `VICTORY_OWN_UPSCALER=1`.
//!
//! Written in by hand after xeno756/vey-love-you-all 9967d6aaf6 and its
//! `crates/victory-loader/src/hooks.rs` (author "fatal (PROJECT ONE)",
//! 11-25), GPL-3.0-or-later as this tree. Only per-build offsets and short
//! byte signatures live here, nothing of the title itself. Every patch
//! checks the build's hash and the exact bytes it replaces, and does nothing
//! otherwise.

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// First 16 hex digits of the BLAKE3 of the Series X 1.0.2.1 executable (the
/// image this PC's runs map as `victory-image-b99f876b74d4a77f.dll`).
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// Gives the title its own Series S choices while the console stays a
/// Series X for everything else.
pub(crate) const SERIES_S_QUALITY_ENV: &str = "VICTORY_SERIES_S_QUALITY";

/// Makes the title use its own temporal upscaler on every console profile
/// (with its Series S choices it would pick FSR at two thirds of the size).
pub(crate) const OWN_UPSCALER_ENV: &str = "VICTORY_OWN_UPSCALER";

/// One code patch: `rva` must hold exactly `expect` before `new` is written.
struct Patch {
    what: &'static str,
    rva: usize,
    expect: &'static [u8],
    new: &'static [u8],
}

/// The title asks the console's type once and keeps "this is a Series S" in
/// a flag that some 70 places of its code read to pick the lower of two
/// settings (the function at 0x75140: `call XSystemGetDeviceType; cmp eax, 6;
/// sete flag`). Compared with 7 instead, a Series X answers yes: those places
/// take the Series S setting (models' detail, shadows, effects), and whatever
/// else asks for the type itself still gets a Series X. xeno756's one run
/// (303 s of world, its PC): 440 ms a frame against 506-515, 14.9 GB committed
/// against ~18.5, card memory 3.3 GB against 3.6; its picture not checked.
const SERIES_S_QUALITY: Patch = Patch {
    what: "quality: the title's Series S choices on a Series X",
    rva: 0x7518a,
    // cmp eax, 6
    expect: &[0x83, 0xF8, 0x06],
    // cmp eax, 7
    new: &[0x83, 0xF8, 0x07],
};

/// The upscaler choice: `mov eax, 6` (the title's own) then `cmovne eax, ecx`
/// (FSR when the profile asks for it). A NOP in place of the cmovne keeps 6.
const OWN_UPSCALER: Patch = Patch {
    what: "upscaler: always the title's own",
    rva: 0x7e9426,
    expect: &[0x0F, 0x45, 0xC1],
    new: &[0x0F, 0x1F, 0x00],
};

fn asked(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

/// Applies the patches the environment asks for, on build 1.0.2.1 only.
/// Returns what applied.
///
/// # Safety
/// `base` is the mapped image whose original BLAKE3 is `hash`, and no title
/// code is running yet.
pub(crate) unsafe fn apply_asked(base: usize, hash: &blake3::Hash) -> Vec<&'static str> {
    let mut applied = Vec::new();
    let wanted = [(SERIES_S_QUALITY_ENV, &SERIES_S_QUALITY), (OWN_UPSCALER_ENV, &OWN_UPSCALER)];
    if !wanted.iter().any(|(name, _)| asked(name)) {
        return applied;
    }
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        tracing::warn!("{SERIES_S_QUALITY_ENV} / {OWN_UPSCALER_ENV}: another build of the title; nothing patched");
        return applied;
    }
    for (name, patch) in wanted {
        // SAFETY: forwarded from this function's contract.
        if asked(name) && unsafe { apply(base, patch) } {
            applied.push(patch.what);
        }
    }
    applied
}

/// # Safety
/// As [`apply_asked`]; `p.rva` lies in that build's mapped code.
unsafe fn apply(base: usize, p: &Patch) -> bool {
    let at = (base + p.rva) as *mut u8;
    // SAFETY: the offset is inside the mapped code of this exact build.
    let now = unsafe { std::slice::from_raw_parts(at, p.expect.len()) };
    if now != p.expect || p.new.len() != p.expect.len() {
        tracing::warn!(what = p.what, "patch skipped: the bytes are not the expected ones");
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
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_keep_their_length() {
        for p in [&SERIES_S_QUALITY, &OWN_UPSCALER] {
            assert_eq!(p.expect.len(), p.new.len(), "{}", p.what);
        }
    }

    #[test]
    fn patches_only_matching_bytes() {
        let mut code = vec![0x90u8; 0x7f0000];
        code[0x7518a..0x7518d].copy_from_slice(&[0x83, 0xF8, 0x06]);
        code[0x7e9426..0x7e9429].copy_from_slice(&[0x0F, 0x45, 0xC2]);
        let base = code.as_mut_ptr() as usize;
        // SAFETY: the test's own buffer stands in for the image.
        assert!(unsafe { apply(base, &SERIES_S_QUALITY) });
        assert_eq!(&code[0x7518a..0x7518d], &[0x83, 0xF8, 0x07]);
        // Not the expected bytes: left alone.
        // SAFETY: as above.
        assert!(!unsafe { apply(base, &OWN_UPSCALER) });
        assert_eq!(&code[0x7e9426..0x7e9429], &[0x0F, 0x45, 0xC2]);
    }
}
