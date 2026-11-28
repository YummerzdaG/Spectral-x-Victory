//! Opt-in code patches for one known title build, all off by default:
//! `VICTORY_SERIES_S_QUALITY=1`, `VICTORY_OWN_UPSCALER=1`,
//! `VICTORY_RENDER_SCALE=<0.2..1.0>`, `VICTORY_OUTPUT=<width>x<height>` and,
//! with a smaller output, `VICTORY_UI_VIEWBOX=1`.
//!
//! Written in by hand after xeno756/vey-love-you-all 9967d6aaf6 and its
//! `crates/victory-loader/src/hooks.rs` (author "fatal (PROJECT ONE)",
//! 11-25), GPL-3.0-or-later as this tree. The render scale after
//! trustno1-coder/VIctory-NVIDIA afd84de12f; the output size after
//! Belobug/VIctory-Belobug-AMD e151e71f and 45cad4c5
//! (`crates/victory-loader/src/resolution.rs`, 11-26, GPL-3.0); the
//! interface fit after UwUCammie's avatarmanz/VIctory-7900XTX pull request
//! 295 (4f0d1c9, `resolution/viewbox.rs`, 11-26, 720p only) and
//! TaynanGT/Vice-Tay 9e2d88b (any size but 4K), both GPL-3.0. Only
//! per-build offsets and short byte signatures live here, nothing of the
//! title itself. Every patch checks the build's hash and the exact bytes it
//! replaces, and does nothing otherwise.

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

/// Pins the title's internal render scale (`0.2..=1.0` of the output
/// size). After trustno1-coder/VIctory-NVIDIA afd84de12f ("taken from the
/// victory-perf patches", ScarlettPort/victory-perf), the same lineage as
/// xeno756's file; off by default.
pub(crate) const RENDER_SCALE_ENV: &str = "VICTORY_RENDER_SCALE";

/// The size the title renders its output at, one of its own display modes
/// (`VICTORY_OUTPUT=2560x1440`); off by default, when its settings decide
/// (3840x2160 as a Series X writes them). The render size follows: with the
/// title's own upscaler it is 2/3 of the output (2560x1440 under 3840x2160,
/// 1280x720 under 1920x1080), so the native 2560x1440 picture under a
/// 2560x1440 output also needs `VICTORY_RENDER_SCALE=1`.
pub(crate) const OUTPUT_ENV: &str = "VICTORY_OUTPUT";

/// With `VICTORY_OUTPUT` at a size other than 3840x2160: the title's
/// interface panels scaled to that size too (see [`VIEWBOX`]); off by
/// default, and nothing without a smaller output.
pub(crate) const UI_VIEWBOX_ENV: &str = "VICTORY_UI_VIEWBOX";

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

/// The title's own display modes (its table at 0x615c0c0, all 60 Hz). It
/// matches its settings' size against these, not against the display's
/// modes, which is why `VICTORY_DISPLAY_MODE` leaves its output at 3840x2160.
const MODES: [(u32, u32); 5] = [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)];

/// Where the title hands its settings' output size (`+0x204` / `+0x208` of
/// the live settings, in `rsi`) to the screen: 0x224352b..0x2243568, inside
/// 0x22434a0. The same width: the setter alone; another width: the setter,
/// then 0xd8c3a0 if the height changed too. The back buffers, the device's
/// parameters and the render size all follow the screen size.
const OUTPUT_AT: usize = 0x224352b;
const OUTPUT_EXPECT: [u8; 61] = [
    0x8B, 0x0D, 0x9B, 0x03, 0x70, 0x08, // mov ecx, [screen width]
    0x8B, 0x86, 0x04, 0x02, 0x00, 0x00, // mov eax, [rsi+204h]
    0x39, 0xC1, 0x75, 0x0D, // cmp ecx, eax ; jne (another width)
    0x8B, 0x96, 0x08, 0x02, 0x00, 0x00, // mov edx, [rsi+208h]
    0xE8, 0xEA, 0x4B, 0x23, 0x00, 0xEB, 0x20, // call the setter ; jmp the end
    0x8B, 0xBE, 0x08, 0x02, 0x00, 0x00, // mov edi, [rsi+208h]
    0x8B, 0x2D, 0x7C, 0x03, 0x70, 0x08, // mov ebp, [screen height]
    0x89, 0xC1, 0x89, 0xFA, // mov ecx, eax ; mov edx, edi
    0xE8, 0xD3, 0x4B, 0x23, 0x00, // call the setter
    0x39, 0xFD, 0x74, 0x07, 0xB1, 0x01, // cmp ebp, edi ; je the end ; mov cl, 1
    0xE8, 0x38, 0x8E, 0xB4, 0xFE, // call 0xd8c3a0
];

/// The screen size setter (it writes the width and height at 0xa9438cc and
/// [`SCREEN_HEIGHT`]), and what the block calls when the height changed.
const SET_SCREEN_SIZE: usize = 0x2478130;
const SCREEN_HEIGHT: usize = 0xa9438d0;
const HEIGHT_CHANGED: usize = 0xd8c3a0;

const OUTPUT_WHAT: &str = "output size: the size asked for written into the title's settings";

/// After making its back buffers in their pool (sized for 3840x2160), the
/// title stops on an `int3` unless less than 2 MB of the pool is left over;
/// at 1920x1080 49 MB are (Belobug's run res-1). For any other output size
/// the check is jumped over; the pool keeps its size.
const POOL_CHECK: Patch = Patch {
    what: "output size: the back buffer pool's left-over check jumped over",
    rva: 0x247af25,
    // cmp rax, 1FFFFFh ; jbe over the int3
    expect: &[0x48, 0x3D, 0xFF, 0xFF, 0x1F, 0x00, 0x76, 0x01],
    // cmp rax, 1FFFFFh ; jmp over the int3
    new: &[0x48, 0x3D, 0xFF, 0xFF, 0x1F, 0x00, 0xEB, 0x01],
};

/// The stretch modes the title's interface layouts name, in the table its
/// layout reader looks them up in (0x630ff1c, read-only data): per mode the
/// Jenkins one-at-a-time hash of the name (as written, case kept), its value
/// (1 to 4) and seven bytes of flags (none set).
const STRETCH_NAMES: [&[u8]; 4] =
    [b"STRETCH_TYPE_FILL", b"STRETCH_TYPE_UNIFORM", b"STRETCH_TYPE_UNIFORM_TO_FILL", b"STRETCH_TYPE_DYNAMIC"];
const STRETCH_AT: usize = 0x630ff1c;
const STRETCH_ENTRY: usize = 12;
/// The value of `STRETCH_TYPE_UNIFORM`.
const STRETCH_UNIFORM: u8 = 2;

const fn name_hash(name: &[u8]) -> u32 {
    let mut hash = 0u32;
    let mut i = 0;
    while i < name.len() {
        hash = hash.wrapping_add(name[i] as u32);
        hash = hash.wrapping_add(hash << 10);
        hash ^= hash >> 6;
        i += 1;
    }
    hash = hash.wrapping_add(hash << 3);
    hash ^= hash >> 11;
    hash.wrapping_add(hash << 15)
}

/// The table with `dynamic` as the last mode's value.
const fn stretch_table(dynamic: u8) -> [u8; STRETCH_ENTRY * 4] {
    let mut table = [0; STRETCH_ENTRY * 4];
    let mut i = 0;
    while i < 4 {
        let hash = name_hash(STRETCH_NAMES[i]).to_le_bytes();
        let mut j = 0;
        while j < 4 {
            table[i * STRETCH_ENTRY + j] = hash[j];
            j += 1;
        }
        table[i * STRETCH_ENTRY + 4] = if i == 3 { dynamic } else { i as u8 + 1 };
        i += 1;
    }
    table
}

const STRETCH_EXPECT: [u8; STRETCH_ENTRY * 4] = stretch_table(4);
const STRETCH_FITTED: [u8; STRETCH_ENTRY * 4] = stretch_table(STRETCH_UNIFORM);

/// A panel in the DYNAMIC mode keeps the pixel size it has under a
/// 3840x2160 output whatever the output is: at 2560x1440 the start screen's
/// prompts take half as much of the screen again as they do at 4K
/// (rres out1p, 11-27), and the pull request's 720p runs had oversized
/// subtitles and prompts. Given UNIFORM's value, DYNAMIC panels scale with
/// the output as UNIFORM ones do. The whole table is checked, the other
/// three modes included.
const VIEWBOX: Patch = Patch {
    what: "interface: DYNAMIC panels scaled to the output (UNIFORM's value)",
    rva: STRETCH_AT,
    expect: &STRETCH_EXPECT,
    new: &STRETCH_FITTED,
};

fn asked(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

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

/// The size `VICTORY_OUTPUT` asks for: `<width>x<height>`, one of [`MODES`].
fn parse_output(text: &str) -> Option<(u32, u32)> {
    let (w, h) = text.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    MODES.contains(&size).then_some(size)
}

/// `rel32` from the end of an instruction (image offset `next`) to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What replaces [`OUTPUT_EXPECT`] for `width` x `height`, as long as it:
/// the size written into the settings, then the title's own path for another
/// width (the setter, and 0xd8c3a0 if the height changed), so everything that
/// reads the settings later sees the same size.
fn output_code(width: u32, height: u32) -> Vec<u8> {
    let at = OUTPUT_AT;
    let end = OUTPUT_EXPECT.len();
    let mut c = Vec::with_capacity(end);
    c.push(0xB8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
    c.push(0xBF); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xBE, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
    c.extend([0x8B, 0x2D]); // mov ebp, [screen height]
    let to_height = rel(SCREEN_HEIGHT, at + c.len() + 4);
    c.extend(to_height);
    c.extend([0x89, 0xC1, 0x89, 0xFA]); // mov ecx, eax ; mov edx, edi
    c.push(0xE8); // call the setter
    let to_setter = rel(SET_SCREEN_SIZE, at + c.len() + 4);
    c.extend(to_setter);
    let past = (end - (c.len() + 4)) as u8;
    c.extend([0x39, 0xFD, 0x74, past]); // cmp ebp, edi ; je the end
    c.extend([0xB1, 0x01, 0xE8]); // mov cl, 1 ; call
    let to_changed = rel(HEIGHT_CHANGED, at + c.len() + 4);
    c.extend(to_changed);
    let over = (end - (c.len() + 2)) as u8;
    c.extend([0xEB, over]); // jmp the end
    c.resize(end, 0xCC);
    c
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
    let value = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    let scale = value(RENDER_SCALE_ENV);
    let output = value(OUTPUT_ENV);
    if !wanted.iter().any(|(name, _)| asked(name)) && scale.is_none() && output.is_none() {
        return applied;
    }
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        tracing::warn!(
            "{SERIES_S_QUALITY_ENV} / {OWN_UPSCALER_ENV} / {RENDER_SCALE_ENV} / {OUTPUT_ENV}: another build of the title; nothing patched"
        );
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
    if let Some(text) = output {
        match parse_output(&text) {
            // SAFETY: forwarded from this function's contract.
            Some(size) => applied.extend(unsafe { apply_output(base, size, asked(UI_VIEWBOX_ENV)) }),
            None => tracing::warn!(
                text,
                "{OUTPUT_ENV} wants one of the title's own modes: 1280x720, 1664x936, 1920x1080, 2560x1440 or 3840x2160"
            ),
        }
    }
    applied
}

/// Applies the output size: for any size but 3840x2160 the pool check
/// first, and the settings' block only once that holds (a smaller output
/// with the check in place stops the title); then, with `viewbox`, the
/// interface fit, for a size other than 3840x2160 whose block applied.
///
/// # Safety
/// As [`apply_asked`].
unsafe fn apply_output(base: usize, (width, height): (u32, u32), viewbox: bool) -> Vec<&'static str> {
    let mut applied = Vec::new();
    if (width, height) != (3840, 2160) {
        // SAFETY: forwarded from this function's contract.
        if !unsafe { apply(base, &POOL_CHECK) } {
            tracing::warn!(width, height, "{OUTPUT_ENV}: the pool check was not jumped over; the output stays as the settings say");
            return applied;
        }
        applied.push(POOL_CHECK.what);
    }
    // SAFETY: forwarded from this function's contract.
    if unsafe { apply_bytes(base, OUTPUT_WHAT, OUTPUT_AT, &OUTPUT_EXPECT, &output_code(width, height)) } {
        tracing::info!(width, height, "{OUTPUT_ENV}: the title renders its output at this size");
        applied.push(OUTPUT_WHAT);
        // SAFETY: forwarded from this function's contract.
        if viewbox && (width, height) != (3840, 2160) && unsafe { apply(base, &VIEWBOX) } {
            applied.push(VIEWBOX.what);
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
        for p in [&SERIES_S_QUALITY, &OWN_UPSCALER, &POOL_CHECK, &VIEWBOX] {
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

    #[test]
    fn full_scale_fixes_the_own_upscaler_at_one() {
        let p = render_scale_patches(0x7ff0_0000_0000, 1.0, false);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].new, 1.0f32.to_le_bytes());
        assert_eq!(p[1].new, [0xC5, 0xFA, 0x10, 0x86, 0x90, 0, 0, 0]);
    }

    #[test]
    fn outputs_are_the_titles_modes() {
        assert_eq!(parse_output("2560x1440"), Some((2560, 1440)));
        assert_eq!(parse_output(" 1920X1080 "), Some((1920, 1080)));
        assert_eq!(parse_output("1600x900"), None);
        assert_eq!(parse_output("1440p"), None);
        assert_eq!(parse_output("2560x"), None);
    }

    /// The block's own calls and loads, read from its bytes, are the ones the
    /// replacement keeps.
    #[test]
    fn the_output_block_is_the_titles() {
        let b = &OUTPUT_EXPECT;
        let target = |end: usize| (OUTPUT_AT + end) as i64 + i64::from(i32::from_le_bytes(b[end - 4..end].try_into().unwrap()));
        assert_eq!(target(6), (SCREEN_HEIGHT - 4) as i64, "the width, just before the height");
        assert_eq!(target(27), SET_SCREEN_SIZE as i64);
        assert_eq!(target(41), SCREEN_HEIGHT as i64);
        assert_eq!(target(50), SET_SCREEN_SIZE as i64);
        assert_eq!(target(61), HEIGHT_CHANGED as i64);
        // jne to the other width's path at 29; jmp and je to the end.
        assert_eq!((b[14], 16 + b[15] as usize), (0x75, 29));
        assert_eq!((b[27], 29 + b[28] as usize), (0xEB, 61));
        assert_eq!((b[52], 54 + b[53] as usize), (0x74, 61));
    }

    #[test]
    fn the_output_code_takes_the_titles_own_path() {
        let c = output_code(2560, 1440);
        assert_eq!(c.len(), OUTPUT_EXPECT.len());
        assert_eq!(c[..5], [0xB8, 0x00, 0x0A, 0x00, 0x00]);
        assert_eq!(c[5..11], [0x89, 0x86, 0x04, 0x02, 0x00, 0x00]);
        assert_eq!(c[11..16], [0xBF, 0xA0, 0x05, 0x00, 0x00]);
        assert_eq!(c[16..22], [0x89, 0xBE, 0x08, 0x02, 0x00, 0x00]);
        let target = |end: usize| (OUTPUT_AT + end) as i64 + i64::from(i32::from_le_bytes(c[end - 4..end].try_into().unwrap()));
        assert_eq!(c[22..24], [0x8B, 0x2D]);
        assert_eq!(target(28), SCREEN_HEIGHT as i64);
        assert_eq!(c[28..33], [0x89, 0xC1, 0x89, 0xFA, 0xE8]);
        assert_eq!(target(37), SET_SCREEN_SIZE as i64);
        assert_eq!(c[37..40], [0x39, 0xFD, 0x74]);
        assert_eq!(41 + c[40] as usize, 61, "je lands at the end");
        assert_eq!(c[41..44], [0xB1, 0x01, 0xE8]);
        assert_eq!(target(48), HEIGHT_CHANGED as i64);
        assert_eq!(c[48], 0xEB);
        assert_eq!(50 + c[49] as usize, 61, "jmp lands at the end");
        assert!(c[50..].iter().all(|&x| x == 0xCC));
    }

    #[test]
    fn an_output_is_written_only_over_the_titles_bytes() {
        let mut code = vec![0x90u8; 0x2480000];
        code[OUTPUT_AT..OUTPUT_AT + 61].copy_from_slice(&OUTPUT_EXPECT);
        code[0x247af25..0x247af2d].copy_from_slice(POOL_CHECK.expect);
        let base = code.as_mut_ptr() as usize;
        // SAFETY: the test's own buffer stands in for the image.
        let applied = unsafe { apply_output(base, (2560, 1440), false) };
        assert_eq!(applied, [POOL_CHECK.what, OUTPUT_WHAT]);
        assert_eq!(code[OUTPUT_AT..OUTPUT_AT + 61], output_code(2560, 1440)[..]);
        assert_eq!(code[0x247af2b], 0xEB);
        // Applied already: the bytes differ now and nothing is written again.
        // SAFETY: as above.
        assert!(unsafe { apply_output(base, (1920, 1080), false) }.is_empty());
        assert_eq!(code[OUTPUT_AT..OUTPUT_AT + 61], output_code(2560, 1440)[..]);
    }

    /// The table as build 1.0.2.1 has it at 0x630ff1c (read from its mapped
    /// image, 11-27), and the fit changes the DYNAMIC value alone.
    #[test]
    fn the_stretch_table_is_the_titles() {
        let title: [u8; 48] = [
            0xFC, 0x6E, 0xCB, 0xBA, 1, 0, 0, 0, 0, 0, 0, 0, //
            0x11, 0x19, 0x06, 0xAF, 2, 0, 0, 0, 0, 0, 0, 0, //
            0xF3, 0x81, 0x8A, 0x76, 3, 0, 0, 0, 0, 0, 0, 0, //
            0xDD, 0x03, 0x06, 0xFE, 4, 0, 0, 0, 0, 0, 0, 0, //
        ];
        assert_eq!(STRETCH_EXPECT, title);
        let mut fitted = title;
        fitted[3 * STRETCH_ENTRY + 4] = STRETCH_UNIFORM;
        assert_eq!(STRETCH_FITTED, fitted);
    }

    /// The fit comes only with a smaller output whose block applied.
    #[test]
    fn the_interface_fit_needs_a_smaller_output() {
        let mut code = vec![0u8; STRETCH_AT + 0x100];
        let reset = |code: &mut [u8]| {
            code[OUTPUT_AT..OUTPUT_AT + 61].copy_from_slice(&OUTPUT_EXPECT);
            code[0x247af25..0x247af2d].copy_from_slice(POOL_CHECK.expect);
            code[STRETCH_AT..STRETCH_AT + 48].copy_from_slice(&STRETCH_EXPECT);
        };
        reset(&mut code);
        let base = code.as_mut_ptr() as usize;
        // SAFETY: the test's own buffer stands in for the image.
        assert_eq!(unsafe { apply_output(base, (3840, 2160), true) }, [OUTPUT_WHAT]);
        assert_eq!(code[STRETCH_AT..STRETCH_AT + 48], STRETCH_EXPECT);
        reset(&mut code);
        let base = code.as_mut_ptr() as usize;
        // SAFETY: as above.
        assert_eq!(unsafe { apply_output(base, (2560, 1440), false) }, [POOL_CHECK.what, OUTPUT_WHAT]);
        assert_eq!(code[STRETCH_AT..STRETCH_AT + 48], STRETCH_EXPECT);
        reset(&mut code);
        let base = code.as_mut_ptr() as usize;
        // SAFETY: as above.
        assert_eq!(unsafe { apply_output(base, (2560, 1440), true) }, [POOL_CHECK.what, OUTPUT_WHAT, VIEWBOX.what]);
        assert_eq!(code[STRETCH_AT..STRETCH_AT + 48], STRETCH_FITTED);
        // Another build's table (a mode's value differs): left alone.
        reset(&mut code);
        code[STRETCH_AT + STRETCH_ENTRY + 4] = 5;
        let base = code.as_mut_ptr() as usize;
        // SAFETY: as above.
        assert_eq!(unsafe { apply_output(base, (2560, 1440), true) }, [POOL_CHECK.what, OUTPUT_WHAT]);
        assert_eq!(code[STRETCH_AT + 3 * STRETCH_ENTRY + 4], 4);
    }
}
