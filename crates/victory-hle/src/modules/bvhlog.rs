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

/// The device-less rehydration: runs on the CPU, reading and writing the
/// structures through their addresses (the state docs/bvh.md 4a). The title
/// does not import it; `VICTORY_BVH_CPU_REHYDRATE=1` calls it for every
/// structure of a batched rehydration.
const CPU_REHYDRATE: &str = "?RehydrateRaytracingAccelerationStructureX@XboxBvhBuilder@@QEAAJPEAUID3D12Device11@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z";

static CPU: AtomicUsize = AtomicUsize::new(0);
static DEVICE: AtomicUsize = AtomicUsize::new(0);
/// CPU rehydrations: succeeded, failed, header not dehydrated before,
/// skipped (a buffer not readable yet).
/// `VICTORY_BVH_DUMP=<dir>`: the first few rehydrated structures with packed
/// geometry (index format 53 / vertex format 16), written at submission for
/// offline decoding (PORTPort/DESIGN_raytracing.md, packed formats).
fn dump_dir() -> Option<&'static std::path::Path> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("VICTORY_BVH_DUMP").map(Into::into))
        .as_deref()
}

/// Structures dumped so far.
static DUMPED: AtomicU64 = AtomicU64::new(0);
const DUMP_MAX: u64 = 8;

/// `len` bytes at `at` if readable.
fn bytes(at: u64, len: u64) -> Option<Vec<u8>> {
    // SAFETY: checked readable.
    readable(at, len)
        .then(|| unsafe { std::slice::from_raw_parts(at as *const u8, len as usize) }.to_vec())
}

/// Writes one structure: a sequence of (tag u32, address u64, length u32,
/// bytes) records: tag 1 the 0x140 bytes from 0x100 before the header, 2 the
/// description, 3 the geometry descriptions, then per geometry 4 its index
/// region and 5 its vertex region from 32 bytes before the start.
///
/// # Safety
/// `d` is a 0x30-byte build description whose geometry descriptions are
/// readable (our copy).
unsafe fn dump(d: *const u8) {
    let Some(dir) = dump_dir() else { return };
    // SAFETY: the caller's.
    let (dst, n, descs) = unsafe { (u64_at(d, 0), u32_at(d, 16), u64_at(d, 24)) };
    let packed = (0..u64::from(n)).any(|g| {
        // SAFETY: the caller's.
        let (ixf, vf) = unsafe {
            (
                u32_at((descs + 56 * g) as *const u8, 16),
                u32_at((descs + 56 * g) as *const u8, 20),
            )
        };
        ixf == 53 || vf == 16
    });
    if !packed || DUMPED.load(Ordering::Relaxed) >= DUMP_MAX {
        return;
    }
    let k = DUMPED.fetch_add(1, Ordering::Relaxed);
    if k >= DUMP_MAX {
        return;
    }
    let mut out = Vec::new();
    let mut put = |tag: u32, at: u64, b: Option<Vec<u8>>| {
        let b = b.unwrap_or_default();
        out.extend(tag.to_le_bytes());
        out.extend(at.to_le_bytes());
        out.extend((b.len() as u32).to_le_bytes());
        out.extend(b);
    };
    put(1, dst - 0x100, bytes(dst - 0x100, 0x140));
    // SAFETY: the caller's.
    put(
        2,
        d as u64,
        Some(unsafe { std::slice::from_raw_parts(d, 0x30) }.to_vec()),
    );
    put(3, descs, bytes(descs, 56 * u64::from(n)));
    for g in 0..u64::from(n) {
        let at = (descs + 56 * g) as *const u8;
        // SAFETY: the caller's.
        let (ixf, ic, vc, ib, vb, vs) = unsafe {
            (
                u32_at(at, 16),
                u32_at(at, 24),
                u32_at(at, 28),
                u64_at(at, 32),
                u64_at(at, 40),
                u64_at(at, 48),
            )
        };
        let tris = u64::from(ic / 3);
        let ilen = match ixf {
            // Header, group records, one word per triangle, a pool of at
            // most 3 16-bit indices per triangle.
            53 => match bytes(ib, 12) {
                Some(h) => {
                    let groups =
                        u64::from(u32::from_le_bytes(h[0..4].try_into().unwrap()) & 0x1_FFFF);
                    12 + 16 * groups + 4 * tris + 6 * tris
                }
                None => 0,
            },
            42 => 4 * u64::from(ic),
            57 => 2 * u64::from(ic),
            _ => 0,
        };
        put(
            4,
            ib,
            if ilen == 0 {
                None
            } else {
                bytes(ib, ilen).or_else(|| bytes(ib, ilen.min(4096)))
            },
        );
        let vlen = 32 + (vs & 0x7FFF) * u64::from(vc) + 4096;
        put(
            5,
            vb - 32,
            bytes(vb - 32, vlen).or_else(|| bytes(vb - 32, 32 + (vs & 0x7FFF) * u64::from(vc))),
        );
    }
    let path = dir.join(format!("bvh_{k:02}_{dst:x}.bin"));
    let r = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&path, &out));
    tracing::info!(target: "bvh", "bvh dump {} ({} bytes): {r:?}", path.display(), out.len());
}

/// Geometries whose indices reach past their vertex count.
static PAST_COUNT: AtomicU64 = AtomicU64::new(0);

static CPU_RESULTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether `len` bytes at `at` are committed and readable now: title memory
/// can be reserved (placeholders) and mapped later, and the DLL's CPU path
/// faults on a page that is not.
fn readable(at: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    if at == 0 || len == 0 {
        return at != 0 || len == 0;
    }
    let end = at.saturating_add(len);
    let mut p = at;
    while p < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space into a local.
        let n = unsafe {
            VirtualQuery(
                p as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if n == 0
            || info.State != MEM_COMMIT
            || info.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
            || info.Protect == 0
        {
            return false;
        }
        let next = info.BaseAddress as u64 + info.RegionSize as u64;
        if next <= p {
            return false;
        }
        p = next;
    }
    true
}

/// The address ranges [`rehydrate_inputs_unreadable`] checks, as text.
///
/// # Safety
/// As there, and those ranges readable.
unsafe fn rehydrate_ranges(d: *const u8) -> String {
    // SAFETY: the caller's.
    let (dst, n, descs) = unsafe { (u64_at(d, 0), u32_at(d, 16), u64_at(d, 24)) };
    // SAFETY: as above.
    let units = u64::from(unsafe { u32_at(dst as *const u8, 4) });
    let mut out = format!("structure {dst:#x}+{:#x}", 64 * (units + 1));
    for g in 0..u64::from(n) {
        let at = (descs + 56 * g) as *const u8;
        // SAFETY: as above.
        let (ixf, vf, ic, vc, ib, vb, vs) = unsafe {
            (
                u32_at(at, 16),
                u32_at(at, 20),
                u32_at(at, 24),
                u32_at(at, 28),
                u64_at(at, 32),
                u64_at(at, 40),
                u64_at(at, 48),
            )
        };
        out += &format!("; g{g} if {ixf} ib {ib:#x} x{ic} vf {vf} vb {vb:#x} x{vc} stride {vs}");
    }
    out
}

/// What the CPU rehydration of the description at `d` reads, all readable:
/// None, or the name of the first buffer that is not.
///
/// # Safety
/// `d` is the title's 0x30-byte build description.
unsafe fn rehydrate_inputs_unreadable(d: *const u8) -> Option<&'static str> {
    // SAFETY: the caller's.
    let (dst, n, layout, descs) =
        unsafe { (u64_at(d, 0), u32_at(d, 16), u32_at(d, 20), u64_at(d, 24)) };
    // The 0x100 bytes in front of the header (the stream's descriptor and
    // the parent table run back from it), then the header.
    if !readable(dst.saturating_sub(0x100), 0x140) {
        return Some("structure header");
    }
    // SAFETY: just checked.
    let units = u64::from(unsafe { u32_at(dst as *const u8, 4) });
    if !readable(dst, 64 * (units + 1)) {
        return Some("structure");
    }
    if layout != 0 || !readable(descs, 56 * u64::from(n)) {
        return Some("geometry descriptions");
    }
    for g in 0..u64::from(n) {
        let at = (descs + 56 * g) as *const u8;
        // SAFETY: readable, checked above.
        let (ty, xf, ixf, ic, vc, ib, vb, vs) = unsafe {
            (
                u32_at(at, 0),
                u64_at(at, 8),
                u32_at(at, 16),
                u32_at(at, 24),
                u32_at(at, 28),
                u64_at(at, 32),
                u64_at(at, 40),
                u64_at(at, 48),
            )
        };
        if ty != 0 {
            continue;
        }
        // rt7: index format 53 holds packed records (a small count, 32768,
        // sizes, then repeated groups), not indices, and its vertex format
        // 16 (stride 8) quantized positions; the CPU path reads them as plain
        // 16-bit indices and builds garbage. Only standard formats here.
        // SAFETY: readable, checked above.
        let vf = unsafe { u32_at(at, 20) };
        if !matches!(ixf, 0 | 42 | 57) || !matches!(vf, 2 | 6 | 10 | 13) {
            return Some("a packed geometry format (index 53 / vertex 16)");
        }
        if xf != 0 && !readable(xf, 48) {
            return Some("transform");
        }
        let index = match ixf {
            0 => 0,
            42 => 4,
            _ => 2,
        };
        if index != 0 && !readable(ib, index * u64::from(ic)) {
            return Some("index buffer");
        }
        // The DLL reads the vertex every index names, past VertexCount if
        // an index is (rt5: index 145 of a 53-vertex buffer, into an
        // unmapped page): check the largest index's vertex, not the count.
        let mut top = u64::from(vc.max(1)) - 1;
        if index != 0 {
            let mut big = 0u64;
            for k in 0..u64::from(ic) {
                let at = (ib + index * k) as *const u8;
                // SAFETY: the index buffer is readable, checked above.
                let i = unsafe {
                    if index == 4 {
                        u64::from(u32_at(at, 0))
                    } else {
                        u64::from(at.cast::<u16>().read_unaligned())
                    }
                };
                big = big.max(i);
            }
            if big > top {
                let total = PAST_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                if total <= 8 {
                    // SAFETY: the index buffer is readable (checked above).
                    let first: Vec<u16> = (0..u64::from(ic).min(24))
                        .map(|k| unsafe { ((ib + 2 * k) as *const u16).read_unaligned() })
                        .collect();
                    let verts: Vec<String> = if readable(vb, 64) {
                        // SAFETY: just checked.
                        (0..8u64)
                            .map(|k| {
                                format!("{:08x}", unsafe {
                                    u32_at(vb as *const u8, 4 * k as usize)
                                })
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    tracing::info!(
                        target: "bvh",
                        "bvh rehydrate geometry {g} data: indices {first:?}; vertex dwords [{}]",
                        verts.join(" ")
                    );
                }
                if total <= 32 || total.is_power_of_two() {
                    tracing::info!(
                        target: "bvh",
                        "bvh rehydrate geometry {g}: largest index {big} past vertex count {vc}                          (format {ixf}, {ic} indices at {ib:#x}, vertices at {vb:#x} stride {vs}); {total} so far"
                    );
                }
                top = big;
            }
        }
        if !readable(vb, vs.max(1) * top + 12) {
            return Some("vertex buffer (as far as the indices reach)");
        }
    }
    None
}

fn cpu_rehydrate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BVH_CPU_REHYDRATE").is_ok_and(|v| v == "1"))
}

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
    let n = CALLS[k].fetch_add(1, Ordering::Relaxed) + 1;
    if n % EVERY == 0 || (n >= 16 && n.is_power_of_two()) {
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
    DEVICE.store(device as usize, Ordering::Relaxed);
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
    totals(|t| {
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
    let f: extern "system-unwind" fn(This, *mut u8, u32, *const u8) = real(2);
    f(this, list, n, descs)
}

extern "system-unwind" fn copy(this: This, list: *mut u8, dst: u64, src: u64, mode: u32) {
    totals(|t| dest(t, dst));
    if count(3) {
        tracing::info!(target: "bvh", "bvh copy list {list:?} dest {dst:#x} source {src:#x} mode {mode}");
    }
    let f: extern "system-unwind" fn(This, *mut u8, u64, u64, u32) = real(3);
    f(this, list, dst, src, mode)
}

extern "system-unwind" fn prebuild(this: This, inp: *const u8, stream: *const u8, out: *mut u8) {
    let f: extern "system-unwind" fn(This, *const u8, *const u8, *mut u8) = real(4);
    f(this, inp, stream, out);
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
    totals(|t| {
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
    let f: extern "system-unwind" fn(This, *mut u8, u32, *const u8, *const u64) -> i32 = real(5);
    let hr = f(this, list, n, descs, extra);
    let cpu = CPU.load(Ordering::Relaxed);
    if (cpu_rehydrate() || dump_dir().is_some()) && cpu != 0 {
        // The console does this on the GPU when the list runs: the source
        // may not be mapped yet now. Copy the descriptions (and the geometry
        // descriptions they point to, which the title may reuse) and run the
        // CPU rehydration at submission.
        let mut jobs: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(n as usize);
        for k in 0..n as usize {
            let d = descs.wrapping_add(0x30 * k);
            // SAFETY: the title passes `n` 0x30-byte descriptions.
            let mut desc = unsafe { std::slice::from_raw_parts(d, 0x30) }.to_vec();
            // SAFETY: as above.
            let (count, layout, ptr) = unsafe { (u32_at(d, 16), u32_at(d, 20), u64_at(d, 24)) };
            let mut geoms = Vec::with_capacity(56 * count as usize);
            let mut ok = readable(ptr, if layout == 0 { 56 } else { 8 } * u64::from(count));
            for g in 0..u64::from(count) {
                if !ok {
                    break;
                }
                let at = if layout == 0 {
                    ptr + 56 * g
                } else {
                    // SAFETY: readable, checked above.
                    unsafe { (ptr as *const u64).add(g as usize).read_unaligned() }
                };
                ok = readable(at, 56);
                if ok {
                    // SAFETY: just checked.
                    geoms.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(at as *const u8, 56)
                    });
                }
            }
            if !ok {
                CPU_RESULTS[3].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            desc[20..24].copy_from_slice(&0u32.to_le_bytes());
            jobs.push((desc, geoms));
        }
        let (builder, device) = (this as usize, DEVICE.load(Ordering::Relaxed));
        let work = move || {
            // SAFETY: the export's signature, spelled out by its mangled name.
            let g: extern "system-unwind" fn(This, *mut u8, *const u8) -> i32 =
                unsafe { std::mem::transmute(cpu) };
            for (desc, geoms) in &jobs {
                let mut d = desc.clone();
                d[24..32].copy_from_slice(&(geoms.as_ptr() as u64).to_le_bytes());
                let dst = u64::from_le_bytes(d[0..8].try_into().unwrap()) as *const u8;
                // SAFETY: our copy, its geometry descriptions owned here.
                unsafe { dump(d.as_ptr()) };
                if !cpu_rehydrate() {
                    continue;
                }
                // SAFETY: our copy of the title's description.
                let unreadable = unsafe { rehydrate_inputs_unreadable(d.as_ptr()) };
                let (slot, r, before, after) = match unreadable {
                    Some(_) => (3, 0, 0, 0),
                    None => {
                        // SAFETY: readable, checked above.
                        let before = unsafe { u32_at(dst, 0) };
                        if before & 0x0100_0000 == 0 {
                            // Already rehydrated (a list submitted again).
                            (2, 0, before, before)
                        } else {
                            static SHOWN: AtomicU64 = AtomicU64::new(0);
                            if SHOWN.fetch_add(1, Ordering::Relaxed) < 64 {
                                // SAFETY: our copy; its ranges were checked readable.
                                tracing::info!(target: "bvh", "bvh cpu rehydrate inputs: {}", unsafe {
                                    rehydrate_ranges(d.as_ptr())
                                });
                            }
                            let r = g(builder as This, device as *mut u8, d.as_ptr());
                            // SAFETY: as above.
                            let after = unsafe { u32_at(dst, 0) };
                            (usize::from(r < 0), r, before, after)
                        }
                    }
                };
                let total = CPU_RESULTS[slot].fetch_add(1, Ordering::Relaxed) + 1;
                if total <= 16 || total.is_power_of_two() {
                    tracing::info!(
                        target: "bvh",
                        "bvh cpu rehydrate at submission dest {dst:?} {}: {r:#x} flags {before:#x} -> {after:#x}; \
                         totals ok {} failed {} not dehydrated {} skipped {}",
                        unreadable.map_or("ran".to_owned(), |w| format!("skipped ({w} not readable)")),
                        CPU_RESULTS[0].load(Ordering::Relaxed),
                        CPU_RESULTS[1].load(Ordering::Relaxed),
                        CPU_RESULTS[2].load(Ordering::Relaxed),
                        CPU_RESULTS[3].load(Ordering::Relaxed)
                    );
                }
            }
        };
        if !victory_gpu::list::defer_on_submit(list.cast(), work) {
            tracing::info!(target: "bvh", "bvh cpu rehydrate: no host list, skipped");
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
        if !enabled() || !dll.eq_ignore_ascii_case(DLL) {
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
        if CPU.load(Ordering::Relaxed) == 0 {
            let cpu = ImportSymbol::Name {
                hint: 0,
                name: CPU_REHYDRATE.to_owned(),
            };
            if let Resolution::Found { address, .. } = self.inner.resolve(dll, &cpu) {
                CPU.store(address, Ordering::Relaxed);
            }
        }
        tracing::info!(target: "bvh", "bvh log: {name} -> thunk (real {address:#x}, {provenance:?})");
        Resolution::Found {
            address: thunk(k),
            provenance: *provenance,
        }
    }
}
