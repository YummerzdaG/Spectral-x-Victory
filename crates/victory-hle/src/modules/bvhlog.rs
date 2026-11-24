//! `VICTORY_BVH_LOG=1`: what the title asks of the Xbox BVH builder.
//!
//! the title imports seven functions of the `XboxBvhBuilder` class
//! straight from the `XboxBvhBuilder.dll` it ships (not through the command
//! list's `BuildRaytracingAccelerationStructure`). With the switch on, the
//! executable's imports of them bind to thunks here that log each call and
//! then call the DLL's own function with the same arguments, so behaviour is
//! unchanged. The log answers how many acceleration structures the title
//! builds, rehydrates and copies, of which kinds and sizes, and where in
//! title memory they live (PORTPort/DESIGN_raytracing.md, stage 0).
//!
//! The DLL reports bad arguments by throwing C++ exceptions, so the thunks
//! use the unwinding ABI: an exception passes through them to the title.
//!
//! With the BVH window on (victory-gpu `bvh_window`, the default), the
//! thunks are bound without the log too (logging stays off unless
//! `VICTORY_BVH_LOG=1`): builds, rehydrations and copies go to victory-gpu's
//! `bvh_build`, which writes the structures in the console's layout at
//! submission (PORTPort/DESIGN_raytracing.md, stage 3), instead of the DLL's
//! GPU work, which does not translate. The DLL's prebuild sizes still bound
//! what the builder may write. With `VICTORY_BVH_BUILD=0` the DLL runs as
//! before and each destination is registered with the window after it.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use victory_loader::resolve::{ImportResolver, Resolution};
use victory_pe::ImportSymbol;

/// The DLL the title imports the builder from.
pub const DLL: &str = "xboxbvhbuilder.dll";

const CTOR: &str = "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z";
const DTOR: &str = "??1XboxBvhBuilder@@QEAA@XZ";
const BUILD: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const COPY: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";
const REHYDRATE: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
const MORTON: &str = "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z";

const NAMES: [&str; 7] = [CTOR, DTOR, BUILD, COPY, PREBUILD, REHYDRATE, MORTON];

/// The DLL's own functions, by index into [`NAMES`].
static REAL: [AtomicUsize; 7] = [const { AtomicUsize::new(0) }; 7];

/// Calls of each function so far.
static CALLS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Calls logged one by one; after that, a summary every [`EVERY`] calls.
const DETAILED: u64 = 48;
const EVERY: u64 = 2048;

/// Size and placement totals of what the builds and rehydrations write.
#[derive(Default)]
struct Totals {
    /// (top level, bottom level) structures.
    builds: [u64; 2],
    updates: u64,
    rehydrated: u64,
    geometries: u64,
    triangles: u64,
    aabbs: u64,
    instances: u64,
    /// Lowest and highest destination address.
    lo: u64,
    hi: u64,
    /// Destinations per 256 MiB of address space.
    regions: BTreeMap<u64, u64>,
    /// Prebuild sizes asked for: largest result, sum of results, largest scratch.
    max_result: u64,
    sum_result: u64,
    max_scratch: u64,
    /// Distinct (geometry type, flags, vertex format, index format) seen.
    formats: BTreeMap<(u32, u32, u32, u32), u64>,
}

static TOTALS: Mutex<Option<Totals>> = Mutex::new(None);

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BVH_LOG").is_ok_and(|v| v == "1"))
}

/// Whether the thunks are bound: for the log or for the BVH window.
fn hooked() -> bool {
    enabled() || window()
}

fn window() -> bool {
    #[cfg(windows)]
    {
        victory_gpu::bvh_window::enabled()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// The window takes the structure at `va`, made in `list` (from `src`:
/// a copy).
fn register(list: *mut u8, va: u64, src: Option<u64>) -> bool {
    #[cfg(windows)]
    {
        match src {
            None => victory_gpu::bvh_window::made(list, va),
            Some(s) => victory_gpu::bvh_window::copied(list, va, s),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (list, va, src);
        false
    }
}

/// Our builder takes the build description at `d` (0x50 bytes), with the
/// room the DLL's prebuild sizes give it.
///
/// # Safety
/// `d` is the title's description.
unsafe fn ours_build(this: This, list: *mut u8, d: *const u8) -> bool {
    #[cfg(windows)]
    {
        if !victory_gpu::bvh_build::enabled() {
            return false;
        }
        let pre: extern "system-unwind" fn(This, *const u8, *const u8, *mut u8) = real(4);
        let mut sizes = [0u64; 3];
        pre(this, d.wrapping_add(8), d.wrapping_add(0x40), sizes.as_mut_ptr().cast());
        // SAFETY: the caller's.
        unsafe { victory_gpu::bvh_build::build(list, d, sizes[0]) }
    }
    #[cfg(not(windows))]
    {
        let _ = (this, list, d);
        false
    }
}

/// Our builder takes the rehydration description at `d` (0x30 bytes).
///
/// # Safety
/// `d` is the title's description.
unsafe fn ours_rehydrate(list: *mut u8, d: *const u8) -> bool {
    #[cfg(windows)]
    {
        // SAFETY: the caller's.
        unsafe { victory_gpu::bvh_build::rehydrate(list, d) }
    }
    #[cfg(not(windows))]
    {
        let _ = (list, d);
        false
    }
}

fn ours_copy(list: *mut u8, dst: u64, src: u64) -> bool {
    #[cfg(windows)]
    {
        victory_gpu::bvh_build::copy(list, dst, src)
    }
    #[cfg(not(windows))]
    {
        let _ = (list, dst, src);
        false
    }
}

/// Structures registered with the window, and those whose header was not
/// one (not built yet: the DLL's GPU work does not run).
static REGISTERED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn registered(ok: bool) {
    let n = REGISTERED[usize::from(!ok)].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 16 {
        tracing::info!(
            target: "bvh",
            registered = REGISTERED[0].load(Ordering::Relaxed),
            without_header = REGISTERED[1].load(Ordering::Relaxed),
            "BVH window: structures the builder made"
        );
    }
}

fn totals<R>(f: impl FnOnce(&mut Totals) -> R) -> R {
    let mut t = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    f(t.get_or_insert_with(|| Totals {
        lo: u64::MAX,
        ..Totals::default()
    }))
}

fn dest(t: &mut Totals, va: u64) {
    t.lo = t.lo.min(va);
    t.hi = t.hi.max(va);
    *t.regions.entry(va >> 28).or_default() += 1;
}

/// Counts a call of function `k`: whether to log it in detail.
fn count(k: usize) -> bool {
    if !enabled() {
        return false;
    }
    let n = CALLS[k].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(EVERY) || (n >= 16 && n.is_power_of_two()) {
        summary();
    }
    n <= DETAILED
}

/// Logs the counts and totals so far.
pub fn summary() {
    if !enabled() {
        return;
    }
    let calls = CALLS.each_ref().map(|c| c.load(Ordering::Relaxed));
    totals(|t| {
        let regions: Vec<String> = t
            .regions
            .iter()
            .map(|(r, n)| format!("{:#x}:{n}", r << 28))
            .collect();
        let formats: Vec<String> = t
            .formats
            .iter()
            .map(|((ty, fl, vf, ix), n)| format!("type{ty}/flags{fl:#x}/vf{vf}/if{ix}:{n}"))
            .collect();
        tracing::info!(
            target: "bvh",
            "bvh summary: calls ctor {} dtor {} build {} copy {} prebuild {} rehydrate {} morton {}; \
             built top {} bottom {} (updates {}), rehydrated {}; geometries {} triangles {} aabbs {} \
             instances {}; dest {:#x}..{:#x} per 256 MiB [{}]; prebuild result max {} sum {} scratch max {}; \
             formats [{}]",
            calls[0], calls[1], calls[2], calls[3], calls[4], calls[5], calls[6],
            t.builds[0], t.builds[1], t.updates, t.rehydrated, t.geometries, t.triangles, t.aabbs,
            t.instances, if t.lo == u64::MAX { 0 } else { t.lo }, t.hi, regions.join(" "),
            t.max_result, t.sum_result, t.max_scratch, formats.join(" ")
        );
    });
}

/// # Safety
/// `p` points at `n` readable bytes.
unsafe fn u32_at(p: *const u8, off: usize) -> u32 {
    // SAFETY: the caller's.
    unsafe { p.add(off).cast::<u32>().read_unaligned() }
}

/// # Safety
/// As [`u32_at`].
unsafe fn u64_at(p: *const u8, off: usize) -> u64 {
    // SAFETY: the caller's.
    unsafe { p.add(off).cast::<u64>().read_unaligned() }
}

/// The public `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` at `p`
/// (Type, Flags, NumDescs, DescsLayout, descs): counted into `t`; a short
/// description.
///
/// # Safety
/// `p` points at the 24-byte inputs, and a bottom level's geometry
/// descriptions are readable.
unsafe fn inputs(t: &mut Totals, p: *const u8) -> String {
    // SAFETY: the caller's.
    let (ty, flags, n, layout, descs) = unsafe {
        (
            u32_at(p, 0),
            u32_at(p, 4),
            u32_at(p, 8),
            u32_at(p, 12),
            u64_at(p, 16),
        )
    };
    if ty == 0 {
        t.instances += u64::from(n);
        return format!("top flags {flags:#x} instances {n} at {descs:#x}");
    }
    let mut tris = 0u64;
    let mut kinds = Vec::new();
    // `D3D12_RAYTRACING_GEOMETRY_DESC`: Type, Flags, then the triangles
    // (Transform3x4, IndexFormat, VertexFormat, IndexCount, VertexCount,
    // IndexBuffer, VertexBuffer start and stride) or the AABBs (AABBCount,
    // AABBs start and stride): 56 bytes.
    for g in 0..n.min(4096) as usize {
        let at = if layout == 0 {
            (descs as usize + 56 * g) as *const u8
        } else {
            // SAFETY: an array of pointers to descriptions.
            unsafe { (descs as *const u64).add(g).read_unaligned() as *const u8 }
        };
        if at.is_null() {
            continue;
        }
        // SAFETY: the caller's: the title's own description.
        let (gt, gf) = unsafe { (u32_at(at, 0), u32_at(at, 4)) };
        if gt == 0 {
            // SAFETY: as above.
            let (ixf, vf, ic, vc) = unsafe {
                (
                    u32_at(at, 16),
                    u32_at(at, 20),
                    u32_at(at, 24),
                    u32_at(at, 28),
                )
            };
            let count = if ixf == 0 { vc } else { ic } / 3;
            tris += u64::from(count);
            *t.formats.entry((gt, gf, vf, ixf)).or_default() += 1;
            if kinds.len() < 3 {
                // SAFETY: as above.
                let (xf, ib, vb, vs) = unsafe {
                    (
                        u64_at(at, 8),
                        u64_at(at, 32),
                        u64_at(at, 40),
                        u64_at(at, 48),
                    )
                };
                kinds.push(format!(
                    "tri flags {gf:#x} vf {vf} if {ixf} idx {ic} verts {vc} ib {ib:#x} vb {vb:#x}/{vs} xf {xf:#x}"
                ));
            }
        } else {
            // SAFETY: as above.
            let count = unsafe { u64_at(at, 8) };
            t.aabbs += count;
            *t.formats.entry((gt, gf, 0, 0)).or_default() += 1;
            if kinds.len() < 3 {
                kinds.push(format!("aabbs {count} flags {gf:#x}"));
            }
        }
    }
    t.geometries += u64::from(n);
    t.triangles += tris;
    format!(
        "bottom flags {flags:#x} geometries {n} (layout {layout}) triangles {tris} [{}]",
        kinds.join("; ")
    )
}

fn real<F: Copy>(k: usize) -> F {
    let p = REAL[k].load(Ordering::Relaxed);
    assert!(p != 0, "XboxBvhBuilder function {k} was never bound");
    assert_eq!(size_of::<F>(), size_of::<usize>());
    // SAFETY: a function pointer of the DLL's export `NAMES[k]`, whose
    // signature `F` is spelled out by its mangled name.
    unsafe { std::mem::transmute_copy(&p) }
}

type This = *mut u8;

extern "system-unwind" fn ctor(this: This, device: *mut u8, flag: bool) -> This {
    if count(0) {
        tracing::info!(target: "bvh", "bvh ctor this {this:?} device {device:?} flag {flag}");
    }
    let f: extern "system-unwind" fn(This, *mut u8, bool) -> This = real(0);
    f(this, device, flag)
}

extern "system-unwind" fn dtor(this: This) {
    if count(1) {
        tracing::info!(target: "bvh", "bvh dtor this {this:?}");
    }
    summary();
    let f: extern "system-unwind" fn(This) = real(1);
    f(this)
}

extern "system-unwind" fn build(this: This, list: *mut u8, n: u32, descs: *const u8) {
    let detail = count(2);
    let mut lines = Vec::new();
    let log = enabled();
    totals(|t| {
        if !log {
            return;
        }
        for k in 0..n as usize {
            // `BATCHED_DESC2`, 0x50 bytes: Dest, Inputs (0x08..0x20),
            // Source, Scratch, postbuild count and array, stream desc.
            let d = descs.wrapping_add(0x50 * k);
            // SAFETY: the title passes `n` descriptions.
            let (dst, src, scratch, post, stream) = unsafe {
                (
                    u64_at(d, 0),
                    u64_at(d, 0x20),
                    u64_at(d, 0x28),
                    u32_at(d, 0x30),
                    u64_at(d, 0x40),
                )
            };
            // SAFETY: as above.
            let (ty, flags) = unsafe { (u32_at(d, 8), u32_at(d, 12)) };
            t.builds[usize::from(ty != 0)] += 1;
            if flags & 0x20 != 0 {
                t.updates += 1;
            }
            dest(t, dst);
            // SAFETY: as above.
            let what = unsafe { inputs(t, d.wrapping_add(8)) };
            if detail && k < 8 {
                lines.push(format!(
                    "  [{k}] dest {dst:#x} source {src:#x} scratch {scratch:#x} postbuild {post} stream bytes {stream}: {what}"
                ));
            }
        }
    });
    if detail {
        tracing::info!(target: "bvh", "bvh build list {list:?} count {n}\n{}", lines.join("\n"));
    }
    // SAFETY: the title passes `n` descriptions of 0x50 bytes.
    let taken = (0..n as usize)
        .filter(|&k| unsafe { ours_build(this, list, descs.wrapping_add(0x50 * k)) })
        .count();
    if taken == n as usize {
        return;
    }
    let f: extern "system-unwind" fn(This, *mut u8, u32, *const u8) = real(2);
    f(this, list, n, descs);
    if window() {
        for k in 0..n as usize {
            // SAFETY: the title passes `n` descriptions; Dest first.
            let dst = unsafe { u64_at(descs.wrapping_add(0x50 * k), 0) };
            registered(register(list, dst, None));
        }
    }
}

extern "system-unwind" fn copy(this: This, list: *mut u8, dst: u64, src: u64, mode: u32) {
    if enabled() {
        totals(|t| dest(t, dst));
    }
    if count(3) {
        tracing::info!(target: "bvh", "bvh copy list {list:?} dest {dst:#x} source {src:#x} mode {mode}");
    }
    if ours_copy(list, dst, src) {
        return;
    }
    let f: extern "system-unwind" fn(This, *mut u8, u64, u64, u32) = real(3);
    f(this, list, dst, src, mode);
    if window() {
        registered(register(list, dst, Some(src)));
    }
}

extern "system-unwind" fn prebuild(this: This, inp: *const u8, stream: *const u8, out: *mut u8) {
    let f: extern "system-unwind" fn(This, *const u8, *const u8, *mut u8) = real(4);
    f(this, inp, stream, out);
    if !enabled() {
        return;
    }
    // SAFETY: the DLL filled the 24-byte prebuild info: result, scratch,
    // update scratch sizes.
    let (result, scratch, update) = unsafe { (u64_at(out, 0), u64_at(out, 8), u64_at(out, 16)) };
    let what = totals(|t| {
        t.max_result = t.max_result.max(result);
        t.sum_result += result;
        t.max_scratch = t.max_scratch.max(scratch);
        // The inputs again, without counting them as built.
        let mut scratch_totals = Totals::default();
        // SAFETY: the title's inputs.
        unsafe { inputs(&mut scratch_totals, inp) }
    });
    if count(4) {
        tracing::info!(
            target: "bvh",
            "bvh prebuild result {result} scratch {scratch} update {update} stream {stream:?}: {what}"
        );
    }
}

extern "system-unwind" fn rehydrate(
    this: This,
    list: *mut u8,
    n: u32,
    descs: *const u8,
    extra: *const u64,
) -> i32 {
    let detail = count(5);
    let mut lines = Vec::new();
    let log = enabled();
    totals(|t| {
        if !log {
            return;
        }
        for k in 0..n as usize {
            // The public 0x30-byte `BUILD_..._DESC`: Dest, Inputs, Source,
            // Scratch.
            let d = descs.wrapping_add(0x30 * k);
            // SAFETY: the title passes `n` descriptions.
            let (dst, ty, flags, nd, layout, ptr, src, scratch) = unsafe {
                (
                    u64_at(d, 0),
                    u32_at(d, 8),
                    u32_at(d, 12),
                    u32_at(d, 16),
                    u32_at(d, 20),
                    u64_at(d, 24),
                    u64_at(d, 0x20),
                    u64_at(d, 0x28),
                )
            };
            let x = if extra.is_null() {
                None
            } else {
                // SAFETY: one value per description.
                Some(unsafe { extra.add(k).read_unaligned() })
            };
            t.rehydrated += 1;
            dest(t, dst);
            if detail && k < 8 {
                lines.push(format!(
                    "  [{k}] dest {dst:#x} type {ty} flags {flags:#x} descs {nd} layout {layout} at {ptr:#x} \
                     source {src:#x} scratch {scratch:#x} extra {x:x?}"
                ));
            }
        }
    });
    // SAFETY: the title passes `n` descriptions of 0x30 bytes.
    let taken = (0..n as usize)
        .filter(|&k| unsafe { ours_rehydrate(list, descs.wrapping_add(0x30 * k)) })
        .count();
    if taken == n as usize {
        if detail {
            tracing::info!(target: "bvh", "bvh rehydrate list {list:?} count {n}: ours
{}", lines.join("
"));
        }
        return 0;
    }
    let f: extern "system-unwind" fn(This, *mut u8, u32, *const u8, *const u64) -> i32 = real(5);
    let hr = f(this, list, n, descs, extra);
    if window() {
        for k in 0..n as usize {
            // SAFETY: the title passes `n` descriptions; Dest first.
            let dst = unsafe { u64_at(descs.wrapping_add(0x30 * k), 0) };
            registered(register(list, dst, None));
        }
    }
    if detail {
        tracing::info!(
            target: "bvh",
            "bvh rehydrate list {list:?} count {n} -> {hr:#x}\n{}",
            lines.join("\n")
        );
    }
    hr
}

extern "system-unwind" fn morton(this: This, on: bool) {
    if count(6) {
        tracing::info!(target: "bvh", "bvh 64-bit morton codes {on}");
    }
    let f: extern "system-unwind" fn(This, bool) = real(6);
    f(this, on)
}

fn thunk(k: usize) -> usize {
    match k {
        0 => ctor as *const () as usize,
        1 => dtor as *const () as usize,
        2 => build as *const () as usize,
        3 => copy as *const () as usize,
        4 => prebuild as *const () as usize,
        5 => rehydrate as *const () as usize,
        _ => morton as *const () as usize,
    }
}

/// Resolves through `inner`; with `VICTORY_BVH_LOG=1`, the builder's seven
/// functions resolve to the logging thunks (which call what `inner` found).
pub struct Logged<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for Logged<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if !hooked() || !dll.eq_ignore_ascii_case(DLL) {
            return found;
        }
        let (
            ImportSymbol::Name { name, .. },
            Resolution::Found {
                address,
                provenance,
            },
        ) = (symbol, &found)
        else {
            return found;
        };
        let Some(k) = NAMES.iter().position(|n| n == name) else {
            return found;
        };
        REAL[k].store(*address, Ordering::Relaxed);
        tracing::info!(target: "bvh", "bvh thunk: {name} (real {address:#x}, {provenance:?})");
        Resolution::Found {
            address: thunk(k),
            provenance: *provenance,
        }
    }
}
