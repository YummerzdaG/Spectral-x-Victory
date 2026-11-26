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

/// Pins the title's internal render scale (`0.2..=1.0` of the output
/// size). After trustno1-coder/VIctory-NVIDIA afd84de12f ("taken from the
/// victory-perf patches", ScarlettPort/victory-perf), the same lineage as
/// xeno756's file; off by default.
pub(crate) const RENDER_SCALE_ENV: &str = "VICTORY_RENDER_SCALE";

/// A patch whose bytes are worked out at load time.
struct Made {
    what: &'static str,
    rva: usize,
    expect: Vec<u8>,
    new: Vec<u8>,
}

/// Read-only float constants of this build usable as the FSR scale: value, RVA.
const FSR_SCALES: [(f32, usize); 4] = [(0.5, 0x5fc6edc), (0.4, 0x5fc6f90), (1.0 / 3.0, 0x615a240), (0.75, 0x6159b04)];

/// The render-scale patches for `scale`, with the image at `base`:
/// - the own upscaler's least scale (an immediate, 2/3 by default) set to
///   `scale` and its most made the least (`vmaxss` -> `vmovss`), so the scale
///   is fixed;
/// - with `fsr`, FSR's scale (a load of 2/3 on Series S) pointed at a
///   constant equal to `scale` when this build has one, and its largest size
///   made the scaled size (vtable slot 11 -> slot 10's function).
fn render_scale_patches(base: usize, scale: f32, fsr: bool) -> Vec<Made> {
    let mut patches = vec![
        Made {
            what: "render scale: own upscaler least",
            rva: 0x28f1e7e,
            expect: vec![0xAB, 0xAA, 0x2A, 0x3F],
            new: scale.to_le_bytes().to_vec(),
        },
        Made {
            what: "render scale: own upscaler most = least",
            rva: 0x28f1e87,
            expect: vec![0xC5, 0xFA, 0x5F, 0x86, 0x90, 0, 0, 0],
            new: vec![0xC5, 0xFA, 0x10, 0x86, 0x90, 0, 0, 0],
        },
    ];
    if !fsr {
        return patches;
    }
    match FSR_SCALES.iter().find(|(v, _)| (v - scale).abs() < 1e-3) {
        Some(&(_, constant)) => {
            // vmovss xmm0, [rip + disp32]; the next instruction is at +8.
            const LOAD: usize = 0x28ef6b2;
            let disp = (constant as i64 - (LOAD as i64 + 8)) as i32;
            let mut new = vec![0xC5, 0xFA, 0x10, 0x05];
            new.extend_from_slice(&disp.to_le_bytes());
            patches.push(Made {
                what: "render scale: FSR scale",
                rva: LOAD,
                expect: vec![0xC5, 0xFA, 0x10, 0x05, 0xA2, 0xE2, 0x86, 0x03],
                new,
            });
            patches.push(Made {
                what: "render scale: FSR largest size = scaled size",
                rva: 0x6300ba8,
                expect: ((base + 0x28ef6f0) as u64).to_le_bytes().to_vec(),
                new: ((base + 0x28ef680) as u64).to_le_bytes().to_vec(),
            });
        }
        None => tracing::warn!(
            scale,
            "no FSR constant for this scale (0.5, 0.4, 1/3, 0.75); FSR keeps its own (use {OWN_UPSCALER_ENV}=1)"
        ),
    }
    patches
}

/// The scale `VICTORY_RENDER_SCALE` asks for, if valid.
fn parse_scale(text: &str) -> Option<f32> {
    let v: f32 = text.trim().parse().ok()?;
    (0.2..=1.0).contains(&v).then_some(v)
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
    let scale = std::env::var(RENDER_SCALE_ENV).ok().filter(|v| !v.trim().is_empty());
    if !wanted.iter().any(|(name, _)| asked(name)) && scale.is_none() {
        return applied;
    }
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        tracing::warn!("{SERIES_S_QUALITY_ENV} / {OWN_UPSCALER_ENV} / {RENDER_SCALE_ENV}: another build of the title; nothing patched");
        return applied;
    }
    for (name, patch) in wanted {
        // SAFETY: forwarded from this function's contract.
        if asked(name) && unsafe { apply(base, patch) } {
            applied.push(patch.what);
        }
    }
    if let Some(text) = scale {
        match parse_scale(&text) {
            // With the own upscaler forced, FSR is left as it is.
            Some(scale) => {
                for p in render_scale_patches(base, scale, !asked(OWN_UPSCALER_ENV)) {
                    // SAFETY: forwarded from this function's contract.
                    if unsafe { apply_bytes(base, p.what, p.rva, &p.expect, &p.new) } {
                        applied.push(p.what);
                    }
                }
            }
            None => tracing::warn!(text, "{RENDER_SCALE_ENV} wants a number in 0.2..=1.0"),
        }
    }
    applied
}

/// # Safety
/// As [`apply_asked`]; `p.rva` lies in that build's mapped image.
unsafe fn apply(base: usize, p: &Patch) -> bool {
    // SAFETY: forwarded from this function's contract.
    unsafe { apply_bytes(base, p.what, p.rva, p.expect, p.new) }
}

/// # Safety
/// As [`apply_asked`]; `rva` lies in that build's mapped image.
unsafe fn apply_bytes(base: usize, what: &'static str, rva: usize, expect: &[u8], new: &[u8]) -> bool {
    let at = (base + rva) as *mut u8;
    // SAFETY: the offset is inside the mapped image of this exact build.
    let now = unsafe { std::slice::from_raw_parts(at, expect.len()) };
    if now != expect || new.len() != expect.len() {
        tracing::warn!(what, "patch skipped: the bytes are not the expected ones");
        return false;
    }
    let mut old = 0;
    // SAFETY: changing the protection of those bytes only, restored below.
    if unsafe { VirtualProtect(at as _, new.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return false;
    }
    // SAFETY: writable now; the bytes are the ones checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(new.as_ptr(), at, new.len());
        VirtualProtect(at as _, new.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, new.len());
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

    #[test]
    fn scales_outside_the_floor_are_refused() {
        assert_eq!(parse_scale("0.5"), Some(0.5));
        assert_eq!(parse_scale(" 1 "), Some(1.0));
        assert_eq!(parse_scale("0.1"), None);
        assert_eq!(parse_scale("1.5"), None);
        assert_eq!(parse_scale("half"), None);
    }

    #[test]
    fn half_scale_patches_both_upscalers() {
        let base = 0x7ff0_0000_0000;
        let p = render_scale_patches(base, 0.5, true);
        assert_eq!(p.len(), 4);
        assert!(p.iter().all(|p| p.expect.len() == p.new.len()));
        assert_eq!(p[0].new, 0.5f32.to_le_bytes());
        // The FSR load reads 0.5 at 0x5fc6edc, counted from the next instruction.
        let disp = i32::from_le_bytes(p[2].new[4..8].try_into().unwrap());
        assert_eq!(0x28ef6b2 + 8 + i64::from(disp), 0x5fc6edc);
        // The vtable slot points at slot 10's function.
        assert_eq!(p[3].new, ((base + 0x28ef680) as u64).to_le_bytes());
        // A scale with no FSR constant, or with the own upscaler forced: its two patches alone.
        assert_eq!(render_scale_patches(base, 0.6, true).len(), 2);
        assert_eq!(render_scale_patches(base, 0.5, false).len(), 2);
    }
}
