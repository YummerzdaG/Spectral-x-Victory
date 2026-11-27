//! Stage 3 of the ray-tracing design notes: the title's acceleration
//! structures, built on the CPU in the console's XDXR layout
//! (`victory_formats::xdxr`) at the title's destinations, so the translated
//! traversal programs read real structures (through title memory by
//! address, [`crate::memory`]).
//!
//! The builder thunks (victory-hle `bvhlog`) hand over each build,
//! rehydration and copy the title records instead of running
//! `XboxBvhBuilder.dll`'s GPU work (which does not translate). At record
//! time the descriptions are copied and the structure's size checked
//! against the room the title allocated (the DLL's own prebuild size, or
//! the dehydrated structure's); at submission, in order with the list's
//! other steps, the inputs are read from title memory, the structure is
//! built and written there (host copies of that memory take it as any
//! write of title memory: `watch`).
//!
//! - Bottom level: triangles of every geometry (standard index and vertex
//!   formats, the console's packed ones, geometry transforms), one per
//!   leaf. An update (`PERFORM_UPDATE`) is built anew.
//! - Top level: the instance descriptions, each with its structure's header
//!   as it is at submission (an instance whose structure is not built yet is
//!   never hit).
//! - Rehydration: the dehydrated structure turned into the runtime one in
//!   place, with its geometry (byte-exact with the state's model of the
//!   console's own).
//! - Postbuild sizes (compacted, current, serialization) written as the
//!   structure's size.
//!
//! shortcut: the work runs on the submitting thread; a large rehydration
//! burst while streaming costs milliseconds there. shortcut: AABB
//! geometries are not built (the title has none).
//!
//! It replaces the DLL's own GPU builder (`VICTORY_BVH_BUILDER`, whose
//! programs then never run). `VICTORY_BVH_BUILD=0` hands the calls back to
//! the DLL.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::host::HostList;

use victory_formats::geometry::{
    PACKED_INDICES, PACKED_VERTICES, VERTEX_PREFIX, packed_triangles, packed_vertex,
};
use victory_formats::xdxr::{self, BlasInfo, Header, Instance, Mesh, Triangle};

/// Whether the builder is on (`VICTORY_BVH_BUILD`, default on).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BVH_BUILD").map_or(true, |v| v != "0"))
}

/// Whether every ray of the title's ray-traced passes is to miss: a
/// ray-tracing view then gives the trace programs no structure address
/// (`descriptor::host::structure_address`), they start at address 0 where no
/// title memory is, and each traversal ends at its first node test. Shadow
/// rays see nothing in the way and bounce rays reach the sky.
///
/// On while the builder is off (the memory a top level names is then not a
/// scene a traversal can walk), and with `VICTORY_RT_MISS=1` whatever the
/// builder does; `VICTORY_RT_MISS=0` hands out the address in both cases.
///
/// The switch, and the rule "miss unless the structures are built", are from
/// GromX0/victory-fork 429e3e5a and df9ac61a (recipe from Xeltax/VIcky
/// 3fb7f967, after LooperSalty, upstream #841). There each node test answers
/// "no child" in the translated program; here the address does it, on the
/// host, so the shader cache stays valid.
pub fn rt_miss() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| miss(std::env::var("VICTORY_RT_MISS").ok().as_deref(), enabled()))
}

/// [`rt_miss`] from the switch's value and whether the builder is on.
fn miss(switch: Option<&str>, builder: bool) -> bool {
    match switch {
        Some("1") => true,
        Some("0") => false,
        _ => !builder,
    }
}

/// Counters: what the builder did, for the log.
#[derive(Clone, Copy)]
enum C {
    Bottom,
    Top,
    Rehydrated,
    Copied,
    TooBig,
    Unsupported,
    Failed,
    Instances,
    InstancesWithout,
    Triangles,
    Micros,
    BottomUs,
    TopUs,
    RehydrateUs,
    LongestUs,
    Updates,
    SameInput,
    Reused,
    ReadUs,
    StoreUs,
    StoredBytes,
    SameDest,
    SameCount,
    InOrder,
    InOrderTriangles,
    InOrderUs,
    SortedUs,
}

const NAMES: [&str; 27] = [
    "bottom",
    "top",
    "rehydrated",
    "copied",
    "too_big",
    "unsupported",
    "failed",
    "instances",
    "instances_without_structure",
    "triangles",
    "cpu_us",
    "bottom_us",
    "top_us",
    "rehydrate_us",
    "longest_us",
    "updates",
    "same_input",
    "reused",
    "read_us",
    "store_us",
    "stored_bytes",
    "same_dest",
    "same_count",
    "in_order",
    "in_order_triangles",
    "in_order_us",
    "sorted_us",
];

static COUNTS: [AtomicU64; 27] = [const { AtomicU64::new(0) }; 27];

/// `VICTORY_BVH_REUSE=1`: a bottom level built again at the same destination
/// from the same triangles is not built and written again, while the header
/// there is still the one written last time (the title's per-frame rebuilds
/// of meshes that did not move). Off by default.
fn reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_REUSE").is_some_and(|v| v == "1"))
}

/// `VICTORY_BVH_ORDER=0`: every bottom level sorts its triangles into its
/// tree, as before. Otherwise a mesh built a third time (the title's
/// per-frame rebuilds of meshes that move) is built in the order of the tree
/// its last sorted build made: the same triangles under the same nodes,
/// every box that of the triangles as they are now. Sorting is most of a
/// build's time.
fn keeps_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_ORDER").is_none_or(|v| v != "0"))
}

/// Trees' orders by what their bottom levels are built from ([`topology`]),
/// kept from a mesh's second build on.
#[derive(Default)]
struct Orders {
    /// Meshes built once.
    once: std::collections::HashSet<u64>,
    /// Meshes built more often: the order of the last sorted build, and the
    /// builds since the first.
    kept: std::collections::HashMap<u64, (Arc<xdxr::Order>, u32)>,
    /// Elements in all kept orders.
    elements: usize,
}

static ORDERS: Mutex<Option<Orders>> = Mutex::new(None);

/// Builds of a mesh between two that sort it: a mesh far from the pose its
/// order is of has a looser tree (rays cost more, none goes wrong).
const SORT_EVERY: u32 = 64;
/// Elements in kept orders (four bytes each) past which all are dropped.
const ORDERS_MOST: usize = 16 << 20;

/// What a bottom level is built from, apart from where its vertices lie and
/// what they hold: a mesh built again in another pose has the same.
fn topology(geoms: &[Geometry]) -> u64 {
    fnv(geoms.iter().flat_map(|g| {
        [
            u64::from(g.index_format) | u64::from(g.vertex_format) << 32,
            u64::from(g.index_count) | u64::from(g.vertex_count) << 32,
            g.indices,
            u64::from(g.flags),
        ]
    }))
}

/// The kept order for a mesh of `count` triangles, unless it is this
/// build's turn to sort (each mesh at its own count, so the meshes of a
/// frame do not all sort in one).
fn order_for(key: u64, count: usize) -> Option<Arc<xdxr::Order>> {
    if !keeps_order() {
        return None;
    }
    let mut orders = ORDERS.lock().unwrap_or_else(|e| e.into_inner());
    let (order, builds) = orders.as_mut()?.kept.get_mut(&key)?;
    if order.len() != count {
        return None;
    }
    *builds = builds.wrapping_add(1);
    (builds.wrapping_add(key as u32) % SORT_EVERY != 0).then(|| order.clone())
}

/// A sorted build's order: kept if the mesh was built before.
fn order_keep(key: u64, order: xdxr::Order) {
    if !keeps_order() {
        return;
    }
    let mut orders = ORDERS.lock().unwrap_or_else(|e| e.into_inner());
    let orders = orders.get_or_insert_with(Default::default);
    if let Some((kept, _)) = orders.kept.get_mut(&key) {
        orders.elements = orders.elements - kept.len() + order.len();
        *kept = Arc::new(order);
        return;
    }
    if orders.once.len() >= 1 << 20 {
        orders.once.clear();
    }
    if orders.once.insert(key) {
        return;
    }
    if orders.elements + order.len() > ORDERS_MOST {
        orders.kept.clear();
        orders.elements = 0;
    }
    orders.elements += order.len();
    orders.kept.insert(key, (Arc::new(order), 0));
}

/// Buffers of stored structures, to build the next ones into: fresh memory
/// of a large structure's size costs its build a page fault every four
/// kilobytes.
static SPARE: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// A spare buffer, of `len` bytes or more if there is one.
fn spare(len: usize) -> Vec<u8> {
    let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let at = all
        .iter()
        .enumerate()
        .filter(|(_, b)| b.capacity() >= len)
        .min_by_key(|(_, b)| b.capacity())
        .map(|(i, _)| i);
    match at {
        Some(i) => all.swap_remove(i),
        None => all.pop().unwrap_or_default(),
    }
}

/// `b` is no longer needed: kept as a spare unless enough are.
fn spared(b: Vec<u8>) {
    const MOST: usize = 64;
    const MOST_BYTES: usize = 96 << 20;
    let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let held: usize = all.iter().map(Vec::capacity).sum();
    if all.len() < MOST && b.capacity() <= 16 << 20 && held + b.capacity() <= MOST_BYTES {
        all.push(b);
    }
}

/// Per bottom-level destination: the hash of the triangles last built
/// there, of the header written, and the triangle count.
static LAST: Mutex<Option<std::collections::HashMap<u64, (u64, u64, usize)>>> = Mutex::new(None);

/// FNV-1a over 64-bit words.
fn fnv(words: impl IntoIterator<Item = u64>) -> u64 {
    words.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, w| (h ^ w).wrapping_mul(0x100_0000_01b3))
}

fn triangles_hash(tris: &[Triangle]) -> u64 {
    fnv(tris.iter().flat_map(|t| {
        let v = t.v.as_flattened();
        let mut w = [0u64; 6];
        for (i, pair) in v.chunks(2).enumerate() {
            w[i] = u64::from(pair[0].to_bits()) | pair.get(1).map_or(0, |f| u64::from(f.to_bits()) << 32);
        }
        w[5] = u64::from(t.geometry) | u64::from(t.flags) << 32 ^ u64::from(t.primitive) << 40;
        w
    }))
}

fn header_hash(b: &[u8]) -> u64 {
    fnv(b.iter().take(64).map(|&x| u64::from(x)))
}

fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// Logs the counters when the count of built structures is a power of two,
/// and every ten seconds while structures are built.
fn built(c: C) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LOGGED_MS: AtomicU64 = AtomicU64::new(0);
    add(c, 1);
    let n: u64 = [C::Bottom, C::Top, C::Rehydrated, C::Copied]
        .iter()
        .map(|&c| COUNTS[c as usize].load(Ordering::Relaxed))
        .sum();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LOGGED_MS.load(Ordering::Relaxed);
    let due = now >= last + 10_000
        && LOGGED_MS.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok();
    if (n.is_power_of_two() && n >= 16) || due {
        let all: Vec<String> = NAMES
            .iter()
            .zip(&COUNTS)
            .map(|(name, c)| format!("{name} {}", c.load(Ordering::Relaxed)))
            .collect();
        tracing::info!(
            target: "bvh",
            "BVH builder: {}, waited_us {}, threads {}",
            all.join(", "),
            WAIT_US.load(Ordering::Relaxed),
            threads()
        );
    }
}

/// Structures of each kind checked so far, and those with problems.
static CHECKED: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];
const CHECK_FIRST: u64 = 32;

/// Checks the first few structures of each kind (0 bottom, 1 top, 2
/// rehydrated, 3 bottom in a kept order) with `xdxr::validate_runtime` and
/// logs what it finds. A
/// rehydrated box may be tighter than its child's (the console's stored
/// overrides), so that report does not count there. Whether it found some.
fn check(kind: usize, out: &[u8]) -> bool {
    let n = CHECKED[kind][0].fetch_add(1, Ordering::Relaxed);
    if n >= CHECK_FIRST {
        return false;
    }
    let problems: Vec<String> = xdxr::validate_runtime(out)
        .into_iter()
        .filter(|p| kind != 2 || !p.contains("outside its parent's box"))
        .collect();
    let bad = CHECKED[kind][1].fetch_add(u64::from(!problems.is_empty()), Ordering::Relaxed)
        + u64::from(!problems.is_empty());
    if !problems.is_empty() || n + 1 == CHECK_FIRST {
        tracing::info!(
            target: "bvh",
            kind = ["bottom", "top", "rehydrated", "bottom in a kept order"][kind],
            checked = n + 1,
            with_problems = bad,
            bytes = out.len(),
            "BVH builder check: {} problems{}",
            problems.len(),
            problems.first().map(|p| format!(", first: {p}")).unwrap_or_default()
        );
    }
    !problems.is_empty()
}

/// The first two rehydrations the check finds problems in, written to the
/// capture folder (`VICTORY_CAPTURE`) to be replayed outside the game: the
/// dehydrated structure as the title gave it and what we made of it
/// (`bvh-rehydrated-<address>-src.bin`, `-out.bin`). Only in builds with
/// diagnostics.
#[cfg(not(feature = "diagnostics"))]
fn dump_rehydration(_dest: u64, _src: &[u8], _out: &[u8]) {}

#[cfg(feature = "diagnostics")]
fn dump_rehydration(dest: u64, src: &[u8], out: &[u8]) {
    static DUMPED: AtomicU64 = AtomicU64::new(0);
    let Some(folder) = crate::capture::folder() else {
        return;
    };
    if DUMPED.fetch_add(1, Ordering::Relaxed) >= 2 {
        return;
    }
    let written = [("src", src), ("out", out)]
        .iter()
        .all(|(what, bytes)| std::fs::write(folder.join(format!("bvh-rehydrated-{dest:x}-{what}.bin")), bytes).is_ok());
    let h = Header::read(src);
    tracing::info!(
        target: "bvh",
        dest = format_args!("{dest:#x}"),
        bytes = src.len(),
        written,
        header = ?h.map(|h| (h.flags, h.units, h.elements, h.nodes_off, h.prim_remap, h.root, h.elements_off, h.parents_off, h.compression)),
        "BVH builder check: a rehydration with problems, dumped"
    );
}

/// Logs a failure, the first few in full.
fn failed(c: C, what: impl FnOnce() -> String) {
    let n = COUNTS[c as usize].fetch_add(1, Ordering::Relaxed);
    if n < 16 || n.is_power_of_two() {
        tracing::warn!(target: "bvh", count = n + 1, "BVH builder: {}", what());
    }
}

/// A copy of `len` bytes of title memory at `at`, if all of it is mapped.
/// Read through the kernel, as submission copies are: `VirtualQuery` costs
/// milliseconds a call in the title's big pools (host.rs `copy_mapped`),
/// and the builder reads thousands of small ranges a frame.
fn title(at: u64, len: usize) -> Option<Vec<u8>> {
    if at == 0 || at >> 47 != 0 || len > 1 << 30 {
        return None;
    }
    let mut b = vec![0u8; len];
    crate::host::read_into(at as *const u8, &mut b).then_some(b)
}

/// Writes `b` over title memory at `at` (pages that are not mapped are
/// left alone).
fn store(at: u64, b: &[u8]) {
    let started = std::time::Instant::now();
    crate::watch::writing(at as usize, b.len());
    crate::host::write_mapped(at as *mut u8, b.as_ptr(), b.len());
    add(C::StoreUs, started.elapsed().as_micros() as u64);
    add(C::StoredBytes, b.len() as u64);
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// A `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes) of triangles.
#[derive(Clone, Copy, Debug)]
struct Geometry {
    kind: u32,
    flags: u32,
    transform: u64,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    indices: u64,
    vertices: u64,
    stride: u64,
}

impl Geometry {
    fn read(b: &[u8]) -> Geometry {
        Geometry {
            kind: u32_at(b, 0),
            flags: u32_at(b, 4),
            transform: u64_at(b, 8),
            index_format: u32_at(b, 16),
            vertex_format: u32_at(b, 20),
            index_count: u32_at(b, 24),
            vertex_count: u32_at(b, 28),
            indices: u64_at(b, 32),
            vertices: u64_at(b, 40),
            stride: u64_at(b, 48),
        }
    }

    fn triangles(&self) -> u32 {
        if self.index_format == 0 {
            self.vertex_count / 3
        } else {
            self.index_count / 3
        }
    }
}

/// The geometry descriptions of bottom-level inputs (layout 0: an array,
/// 1: an array of pointers), copied.
fn geometries(n: u32, layout: u32, at: u64) -> Option<Vec<Geometry>> {
    let n = n as usize;
    if n == 0 {
        return Some(Vec::new());
    }
    if layout == 0 {
        let b = title(at, 56 * n)?;
        return Some(b.chunks_exact(56).map(Geometry::read).collect());
    }
    let ptrs = title(at, 8 * n)?;
    (0..n)
        .map(|g| title(u64_at(&ptrs, 8 * g), 56).map(|b| Geometry::read(&b)))
        .collect()
}

/// A geometry's triangles and vertices in title memory.
struct TitleMesh {
    tris: Option<Vec<[u32; 3]>>,
    index16: Option<Vec<u8>>,
    index32: Option<Vec<u8>>,
    vertices: Vec<u8>,
    stride: usize,
    count: u32,
    format: u32,
    prefix: [u8; VERTEX_PREFIX],
    transform: Option<[f32; 12]>,
}

/// DXGI formats of positions the builder reads.
const R32G32B32A32_FLOAT: u32 = 2;
const R32G32B32_FLOAT: u32 = 6;
const R16G16B16A16_FLOAT: u32 = 10;
const R16G16B16A16_SNORM: u32 = 13;
const R32_UINT: u32 = 42;
const R16_UINT: u32 = 57;

impl TitleMesh {
    fn new(g: &Geometry) -> Result<TitleMesh, String> {
        if g.kind != 0 {
            return Err("AABB geometry".into());
        }
        let (stride, flip) = victory_formats::geometry::stride(g.stride);
        let stride = stride as usize;
        let need = match g.vertex_format {
            R32G32B32_FLOAT => 12,
            R32G32B32A32_FLOAT => 16,
            R16G16B16A16_FLOAT | R16G16B16A16_SNORM | PACKED_VERTICES => 8,
            f => return Err(format!("vertex format {f}")),
        };
        if stride < need && g.vertex_count > 1 {
            return Err(format!(
                "stride {stride} for vertex format {}",
                g.vertex_format
            ));
        }
        let vlen = if g.vertex_count == 0 {
            0
        } else {
            stride * (g.vertex_count as usize - 1) + need
        };
        let vertices = if vlen == 0 {
            Vec::new()
        } else {
            title(g.vertices, vlen).ok_or("vertices not mapped")?
        };
        let mut prefix = [0u8; VERTEX_PREFIX];
        if g.vertex_format == PACKED_VERTICES {
            prefix.copy_from_slice(
                &title(g.vertices - VERTEX_PREFIX as u64, VERTEX_PREFIX)
                    .ok_or("prefix not mapped")?,
            );
        }
        let tris = g.triangles() as usize;
        let (mut out, mut index16, mut index32) = (None, None, None);
        match g.index_format {
            0 => {}
            R16_UINT => index16 = Some(title(g.indices, 6 * tris).ok_or("indices not mapped")?),
            R32_UINT => index32 = Some(title(g.indices, 12 * tris).ok_or("indices not mapped")?),
            PACKED_INDICES => {
                // The header, then the group records and triangle words,
                // which say how far the pool reaches.
                let head = title(g.indices, 12).ok_or("indices not mapped")?;
                let groups = (u32_at(&head, 0) & 0x1_FFFF) as usize;
                let words = 12 + 16 * groups + 4 * u32_at(&head, 4) as usize;
                let front = title(g.indices, words).ok_or("indices not mapped")?;
                let len = victory_formats::geometry::packed_len(&front).map_err(String::from)?;
                let b = title(g.indices, len).ok_or("indices not mapped")?;
                out = Some(packed_triangles(&b, flip).map_err(String::from)?);
            }
            f => return Err(format!("index format {f}")),
        }
        let transform = if g.transform == 0 {
            None
        } else {
            let m = title(g.transform, 48).ok_or("transform not mapped")?;
            Some(std::array::from_fn(|k| f32::from_bits(u32_at(&m, 4 * k))))
        };
        Ok(TitleMesh {
            tris: out,
            index16,
            index32,
            vertices,
            stride,
            count: g.vertex_count,
            format: g.vertex_format,
            prefix,
            transform,
        })
    }
}

fn half(h: u16) -> f32 {
    xdxr::from_half(h)
}

impl Mesh for TitleMesh {
    fn triangle(&self, prim: u32) -> Option<[u32; 3]> {
        let p = prim as usize;
        if let Some(t) = &self.tris {
            return t.get(p).copied();
        }
        if let Some(b) = &self.index16 {
            let at = 6 * p;
            let i = |k: usize| u32::from(u16::from_le_bytes([b[at + 2 * k], b[at + 2 * k + 1]]));
            return (at + 6 <= b.len()).then(|| [i(0), i(1), i(2)]);
        }
        if let Some(b) = &self.index32 {
            let at = 12 * p;
            return (at + 12 <= b.len())
                .then(|| [u32_at(b, at), u32_at(b, at + 4), u32_at(b, at + 8)]);
        }
        (3 * prim + 2 < self.count).then(|| [3 * prim, 3 * prim + 1, 3 * prim + 2])
    }

    fn vertex(&self, index: u32) -> Option<[f32; 3]> {
        if index >= self.count {
            return None;
        }
        let at = self.stride * index as usize;
        let b = &self.vertices;
        let f = |k: usize| f32::from_bits(u32_at(b, at + 4 * k));
        let h = |k: usize| u16::from_le_bytes([b[at + 2 * k], b[at + 2 * k + 1]]);
        let v = match self.format {
            R32G32B32_FLOAT | R32G32B32A32_FLOAT => [f(0), f(1), f(2)],
            R16G16B16A16_FLOAT => [half(h(0)), half(h(1)), half(h(2))],
            R16G16B16A16_SNORM => {
                std::array::from_fn(|k| (f32::from(h(k) as i16) / 32767.0).max(-1.0))
            }
            PACKED_VERTICES => packed_vertex(&self.prefix, b[at..at + 8].try_into().ok()?),
            _ => return None,
        };
        Some(match &self.transform {
            None => v,
            Some(m) => xdxr::transform_point_rounded(m, v),
        })
    }
}

/// The title ranges `[from, to)` a bottom level's geometries are read from,
/// as [`TitleMesh::new`] reads them: v positions (with the packed prefix),
/// i indices, t the transform (`crate::bvh_trace`).
#[cfg(feature = "diagnostics")]
fn input_ranges(geoms: &[Geometry]) -> Vec<(usize, usize, char)> {
    let mut out = Vec::new();
    for g in geoms {
        let (stride, _) = victory_formats::geometry::stride(g.stride);
        let need = match g.vertex_format {
            R32G32B32_FLOAT => 12,
            R32G32B32A32_FLOAT => 16,
            _ => 8,
        };
        if g.vertex_count > 0 {
            let len = stride as usize * (g.vertex_count as usize - 1) + need;
            let prefix = if g.vertex_format == PACKED_VERTICES { VERTEX_PREFIX } else { 0 };
            out.push(((g.vertices as usize).saturating_sub(prefix), g.vertices as usize + len, 'v'));
        }
        let tris = g.triangles() as usize;
        let len = match g.index_format {
            R16_UINT => 6 * tris,
            R32_UINT => 12 * tris,
            PACKED_INDICES => title(g.indices, 12)
                .and_then(|head| {
                    let groups = (u32_at(&head, 0) & 0x1_FFFF) as usize;
                    let words = 12 + 16 * groups + 4 * u32_at(&head, 4) as usize;
                    victory_formats::geometry::packed_len(&title(g.indices, words)?).ok()
                })
                .unwrap_or(12),
            _ => 0,
        };
        if len > 0 {
            out.push((g.indices as usize, g.indices as usize + len, 'i'));
        }
        if g.transform != 0 {
            out.push((g.transform as usize, g.transform as usize + 48, 't'));
        }
    }
    out
}

/// The triangles of a bottom-level build's geometries; vertices past their
/// geometry make the triangle inactive.
fn triangles(geoms: &[Geometry]) -> Result<Vec<Triangle>, String> {
    let mut out = Vec::with_capacity(geoms.iter().map(|g| g.triangles() as usize).sum());
    for (gi, g) in geoms.iter().enumerate() {
        let mesh = TitleMesh::new(g).map_err(|e| format!("geometry {gi}: {e}"))?;
        for prim in 0..g.triangles() {
            let v = mesh
                .triangle(prim)
                .and_then(|ix| {
                    let p = ix.map(|i| mesh.vertex(i));
                    Some([p[0]?, p[1]?, p[2]?])
                })
                .unwrap_or([[f32::NAN; 3]; 3]);
            out.push(Triangle {
                v,
                geometry: gi as u32,
                flags: g.flags as u8,
                primitive: prim,
            });
        }
    }
    Ok(out)
}

/// The instance descriptions of a top-level build and, for each, its
/// structure's header as it is now.
fn instances(n: u32, layout: u32, at: u64) -> Option<Vec<(Instance, Option<BlasInfo>)>> {
    let n = n as usize;
    let descs: Vec<Instance> = if n == 0 {
        Vec::new()
    } else if layout == 0 {
        title(at, 64 * n)?
            .chunks_exact(64)
            .map(Instance::read)
            .collect()
    } else {
        let ptrs = title(at, 8 * n)?;
        (0..n)
            .map(|k| title(u64_at(&ptrs, 8 * k), 64).map(|b| Instance::read(&b)))
            .collect::<Option<_>>()?
    };
    let mut without = 0;
    let out: Vec<(Instance, Option<BlasInfo>)> = descs
        .into_iter()
        .map(|i| {
            let info = (i.blas % 256 == 0)
                .then(|| title(i.blas, 64))
                .flatten()
                .and_then(|b| Header::read(&b))
                .and_then(|h| BlasInfo::of(&h));
            without += u64::from(info.is_none() && i.blas != 0);
            (i, info)
        })
        .collect();
    add(C::Instances, n as u64);
    add(C::InstancesWithout, without);
    Some(out)
}

/// Worker threads for bottom levels (`VICTORY_BVH_THREADS`, default half the
/// logical processors, 2 to 8); 1 builds them on the submitting thread, one
/// after another, as before.
fn threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_BVH_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() / 2).clamp(2, 8))
            .clamp(1, 32)
    })
}

type Work = Box<dyn FnOnce() + Send>;

/// The workers' queue, started on first use.
fn pool() -> &'static std::sync::mpsc::Sender<Work> {
    static POOL: std::sync::OnceLock<std::sync::mpsc::Sender<Work>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Work>();
        let receive = Arc::new(Mutex::new(receive));
        for i in 0..threads() {
            let receive = receive.clone();
            let _ = std::thread::Builder::new().name(format!("bvh builder {i}")).spawn(move || {
                loop {
                    let work = match receive.lock().unwrap_or_else(|e| e.into_inner()).recv() {
                        Ok(w) => w,
                        Err(_) => return,
                    };
                    work();
                }
            });
        }
        send
    })
}

/// One bottom level of a list: what makes it and where its result goes.
struct Job {
    make: Arc<dyn Fn() -> Option<Vec<u8>> + Send + Sync>,
    dest: u64,
    /// None: not done; Some(out): done.
    done: Mutex<Option<Option<Vec<u8>>>>,
    ready: std::sync::Condvar,
}

/// The bottom levels a list records since its reset: all are started when
/// the list's first one would be built, so they build side by side.
#[derive(Default)]
struct Group(Mutex<Vec<Arc<Job>>>);

/// Per list (by address): its group of the current recording.
static GROUPS: Mutex<Option<std::collections::HashMap<usize, Arc<Group>>>> = Mutex::new(None);

/// What a submitting thread waited for the workers, in microseconds.
static WAIT_US: AtomicU64 = AtomicU64::new(0);

fn run_job(job: &Job, kind: C) {
    let started = std::time::Instant::now();
    let dest = job.dest;
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (job.make)())).unwrap_or_else(|_| {
        failed(C::Failed, || format!("the builder panicked on the structure at {dest:#x}"));
        None
    });
    let us = started.elapsed().as_micros() as u64;
    add(C::Micros, us);
    add(kind, us);
    COUNTS[C::LongestUs as usize].fetch_max(us, Ordering::Relaxed);
    *job.done.lock().unwrap_or_else(|e| e.into_inner()) = Some(out);
    job.ready.notify_all();
}

/// As [`at_submission`], with the build on a worker: the list's first such
/// step starts every bottom level the list recorded; each is still written
/// at its own place among the list's steps (after waiting for it). Inputs
/// are read when the group starts, not at each structure's own step.
fn on_workers(
    list: &HostList,
    kind: C,
    dest: u64,
    len: usize,
    make: impl Fn() -> Option<Vec<u8>> + Send + Sync + 'static,
) {
    const GROUP: usize = usize::MAX - 0x6f;
    let job = Arc::new(Job {
        make: Arc::new(make),
        dest,
        done: Mutex::new(None),
        ready: std::sync::Condvar::new(),
    });
    let key = std::ptr::from_ref(list) as usize;
    let mut groups = GROUPS.lock().unwrap_or_else(|e| e.into_inner());
    let groups = groups.get_or_insert_with(Default::default);
    if list.first_use(GROUP) || !groups.contains_key(&key) {
        let group = Arc::new(Group::default());
        groups.insert(key, group.clone());
        list.defer_host(move || {
            let jobs = group.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
            for job in jobs {
                *job.done.lock().unwrap_or_else(|e| e.into_inner()) = None;
                let started = job.clone();
                if pool().send(Box::new(move || run_job(&started, kind))).is_err() {
                    run_job(&job, kind);
                }
            }
        });
    }
    groups[&key].0.lock().unwrap_or_else(|e| e.into_inner()).push(job.clone());
    list.defer_at(dest as usize, len, move || {
        let started = std::time::Instant::now();
        let mut done = job.done.lock().unwrap_or_else(|e| e.into_inner());
        while done.is_none() {
            done = job.ready.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        let out = done.as_mut().and_then(Option::take);
        drop(done);
        WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        if let Some(out) = out {
            if out.len() <= len {
                store(dest, &out);
            }
            spared(out);
        }
    });
}

/// At submission: `make` computes the structure (off any lock), then it is
/// written over `[dest, dest + len)` in order with the list's other steps.
fn at_submission(
    list: &HostList,
    kind: C,
    dest: u64,
    len: usize,
    make: impl Fn() -> Option<Vec<u8>> + Send + Sync + 'static,
) {
    let made: Arc<Mutex<Option<Vec<u8>>>> = Arc::default();
    let into = made.clone();
    list.defer_host(move || {
        let started = std::time::Instant::now();
        // A builder bug must not take the submitting thread down.
        let out =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(&make)).unwrap_or_else(|_| {
                failed(C::Failed, || {
                    format!("the builder panicked on the structure at {dest:#x}")
                });
                None
            });
        let us = started.elapsed().as_micros() as u64;
        add(C::Micros, us);
        add(kind, us);
        COUNTS[C::LongestUs as usize].fetch_max(us, Ordering::Relaxed);
        *into.lock().unwrap_or_else(|e| e.into_inner()) = out;
    });
    list.defer_at(dest as usize, len, move || {
        let Some(out) = made.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        if out.len() <= len {
            store(dest, &out);
        }
        spared(out);
    });
}

/// Postbuild infos (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC`:
/// destination, type) of a structure of `size` bytes, written at submission.
fn postbuild(list: &HostList, n: u32, at: u64, size: u64) {
    let Some(descs) = (n > 0).then(|| title(at, 16 * n as usize)).flatten() else {
        return;
    };
    for k in 0..n as usize {
        let (dst, kind) = (u64_at(&descs, 16 * k), u32_at(&descs, 16 * k + 8));
        // Compacted and current size: 8 bytes; serialization: size, then
        // the bottom levels a top level names (none counted).
        let words: &[u64] = match kind {
            0 | 3 => &[size],
            2 => &[size, 0],
            _ => continue,
        };
        let words = words.to_vec();
        let bytes = 8 * words.len();
        list.defer_at(dst as usize, bytes, move || {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            store(dst, &bytes);
        });
    }
}

/// `BuildRaytracingAccelerationStructureBatched2X`, one 0x50-byte
/// description at `d`, with `room` bytes at its destination (the DLL's
/// prebuild size): whether the builder took it.
///
/// # Safety
/// `d` points at a readable description.
pub unsafe fn build(list: *mut u8, d: *const u8, room: u64) -> bool {
    if !enabled() {
        return false;
    }
    let Some(hl) = crate::list::host_list(list as crate::object::This) else {
        return false;
    };
    // SAFETY: the caller's.
    let b = unsafe { std::slice::from_raw_parts(d, 0x50) };
    let (dest, ty, flags, n, layout, descs) = (
        u64_at(b, 0),
        u32_at(b, 8),
        u32_at(b, 12),
        u32_at(b, 16),
        u32_at(b, 20),
        u64_at(b, 24),
    );
    let (posts, post_at) = (u32_at(b, 0x30), u64_at(b, 0x38));
    if dest == 0 || dest % 256 != 0 {
        return false;
    }
    let top = ty == 0;
    let (count, geoms) = if top {
        (n as usize, Vec::new())
    } else {
        let Some(g) = geometries(n, layout, descs) else {
            failed(C::Failed, || {
                format!("bottom level at {dest:#x}: geometry descriptions not mapped")
            });
            return false;
        };
        if let Some(bad) = g.iter().find(|g| g.kind != 0) {
            failed(C::Unsupported, || {
                format!("bottom level at {dest:#x}: geometry type {}", bad.kind)
            });
            return false;
        }
        (g.iter().map(|g| g.triangles() as usize).sum(), g)
    };
    // Elements alone past the room: refused before the tree is counted.
    if count as u64 * if top { 128 } else { 64 } > room {
        failed(C::TooBig, || {
            format!("{count} elements (top {top}) at {dest:#x}: the title has {room} bytes")
        });
        return false;
    }
    let Some(l) = xdxr::Layout::new(count, top) else {
        failed(C::TooBig, || {
            format!("{count} elements at {dest:#x}: past the format")
        });
        return false;
    };
    if l.size as u64 > room {
        failed(C::TooBig, || {
            format!(
                "{count} elements (top {top}, flags {flags:#x}) at {dest:#x}: {} bytes, the title has {room}",
                l.size
            )
        });
        return false;
    }
    let size = l.size;
    if top {
        at_submission(hl, C::TopUs, dest, size, move || {
            let Some(list) = instances(n, layout, descs) else {
                failed(C::Failed, || {
                    format!("top level at {dest:#x}: instance descriptions not mapped")
                });
                return None;
            };
            let out = xdxr::build_tlas(&list);
            if let Some(o) = &out {
                built(C::Top);
                check(1, o);
            }
            out
        });
    } else {
        // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.
        if flags & 0x20 != 0 {
            add(C::Updates, 1);
        }
        {
            static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 8 && !seen.contains(&flags) {
                seen.push(flags);
                tracing::info!(
                    target: "bvh",
                    flags = format_args!("{flags:#x}"),
                    triangles = count,
                    geometries = n,
                    "BVH builder: the first bottom level with these build flags"
                );
            }
        }
        let place = if threads() > 1 { on_workers } else { at_submission };
        let mesh = topology(&geoms);
        place(hl, C::BottomUs, dest, size, move || {
            let started = std::time::Instant::now();
            match triangles(&geoms) {
                Ok(tris) => {
                    #[cfg(feature = "diagnostics")]
                    if crate::bvh_trace::on() {
                        crate::bvh_trace::bottom(dest, flags, &input_ranges(&geoms), &tris);
                    }
                    add(C::Triangles, tris.len() as u64);
                    let input = triangles_hash(&tris);
                    add(C::ReadUs, started.elapsed().as_micros() as u64);
                    let last = LAST
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .and_then(|m| m.get(&dest).copied());
                    // Built at this destination before, and from as many
                    // triangles: what a late or a refitted update could use.
                    if let Some((_, _, n)) = last {
                        add(C::SameDest, 1);
                        if n == tris.len() {
                            add(C::SameCount, 1);
                        }
                    }
                    if let Some((_, header, _)) = last.filter(|&(h, _, _)| h == input) {
                        add(C::SameInput, 1);
                        if reuse() && title(dest, 64).is_some_and(|b| header_hash(&b) == header) {
                            add(C::Reused, 1);
                            return None;
                        }
                    }
                    let kept = order_for(mesh, tris.len());
                    let building = std::time::Instant::now();
                    let (out, order) =
                        xdxr::build_blas_into(&tris, kept.as_deref(), spare(size))?;
                    let us = building.elapsed().as_micros() as u64;
                    built(C::Bottom);
                    if kept.is_some() {
                        add(C::InOrder, 1);
                        add(C::InOrderTriangles, tris.len() as u64);
                        add(C::InOrderUs, us);
                        check(3, &out);
                    } else {
                        add(C::SortedUs, us);
                        check(0, &out);
                        order_keep(mesh, order);
                    }
                    LAST.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_or_insert_with(Default::default)
                        .insert(dest, (input, header_hash(&out), tris.len()));
                    Some(out)
                }
                Err(e) => {
                    failed(C::Unsupported, || format!("bottom level at {dest:#x}: {e}"));
                    None
                }
            }
        });
    }
    postbuild(hl, posts, post_at, size as u64);
    true
}

/// `RehydrateRaytracingAccelerationStructureBatched2X`, one 0x30-byte
/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` at `d`: whether
/// the builder took it.
///
/// # Safety
/// `d` points at a readable description.
pub unsafe fn rehydrate(list: *mut u8, d: *const u8) -> bool {
    if !enabled() {
        return false;
    }
    let Some(hl) = crate::list::host_list(list as crate::object::This) else {
        return false;
    };
    // SAFETY: the caller's.
    let b = unsafe { std::slice::from_raw_parts(d, 0x30) };
    let (dest, n, layout, descs, source) = (
        u64_at(b, 0),
        u32_at(b, 16),
        u32_at(b, 20),
        u64_at(b, 24),
        u64_at(b, 0x20),
    );
    let source = if source == 0 { dest } else { source };
    let Some(h) = title(source, 64).and_then(|b| Header::read(&b)) else {
        failed(C::Failed, || {
            format!("rehydration at {dest:#x}: no header at {source:#x}")
        });
        return false;
    };
    if h.flags & xdxr::FLAG_DEHYDRATED == 0 || h.flags & 0xFF != xdxr::VERSION {
        failed(C::Unsupported, || {
            format!("rehydration at {dest:#x}: flags {:#x}", h.flags)
        });
        return false;
    }
    let Some(geoms) = geometries(n, layout, descs) else {
        failed(C::Failed, || {
            format!("rehydration at {dest:#x}: geometry descriptions not mapped")
        });
        return false;
    };
    let total = h.total_bytes();
    at_submission(hl, C::RehydrateUs, dest, total, move || {
        let src = title(source, total)?;
        if Header::read(&src)?.flags & xdxr::FLAG_DEHYDRATED == 0 {
            // Done already (a list submitted again).
            return None;
        }
        let meshes: Result<Vec<TitleMesh>, String> = geoms.iter().map(TitleMesh::new).collect();
        let meshes = match meshes {
            Ok(m) => m,
            Err(e) => {
                failed(C::Unsupported, || format!("rehydration at {dest:#x}: {e}"));
                return None;
            }
        };
        let refs: Vec<&dyn Mesh> = meshes.iter().map(|m| m as &dyn Mesh).collect();
        match xdxr::rehydrate(&src, &refs) {
            Ok(out) => {
                built(C::Rehydrated);
                if check(2, &out) {
                    dump_rehydration(dest, &src, &out);
                }
                Some(out)
            }
            Err(e) => {
                failed(C::Failed, || format!("rehydration at {dest:#x}: {e}"));
                None
            }
        }
    });
    true
}

/// `CopyRaytracingAccelerationStructure` (clone or compact: the header's
/// size): whether the builder took it.
pub fn copy(list: *mut u8, dst: u64, src: u64) -> bool {
    if !enabled() || dst == 0 || src == 0 {
        return false;
    }
    let Some(hl) = crate::list::host_list(list as crate::object::This) else {
        return false;
    };
    let Some(h) = title(src, 64).and_then(|b| Header::read(&b)) else {
        return false;
    };
    let len = h.total_bytes();
    hl.defer_at(dst as usize, len, move || {
        if let Some(from) = title(src, len) {
            store(dst, &from);
        }
    });
    built(C::Copied);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rays miss while the builder is off; the switch decides either way.
    #[test]
    fn rays_miss_unless_the_structures_are_built() {
        assert!(!miss(None, true));
        assert!(miss(None, false));
        assert!(miss(Some("1"), true));
        assert!(!miss(Some("0"), false));
        assert!(!miss(Some(""), true));
        assert!(miss(Some("yes"), false));
    }

    /// The reuse key changes with any vertex, the geometry or the flags.
    #[test]
    fn the_triangle_hash_sees_every_field() {
        let t = Triangle { v: [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], geometry: 0, flags: 1, primitive: 0 };
        let base = triangles_hash(&[t]);
        assert_eq!(base, triangles_hash(&[t]));
        for k in 0..9 {
            let mut m = t;
            m.v[k / 3][k % 3] += 0.5;
            assert_ne!(base, triangles_hash(&[m]), "vertex float {k}");
        }
        assert_ne!(base, triangles_hash(&[Triangle { geometry: 1, ..t }]));
        assert_ne!(base, triangles_hash(&[Triangle { flags: 0, ..t }]));
        assert_ne!(base, triangles_hash(&[Triangle { primitive: 3, ..t }]));
        assert_ne!(base, triangles_hash(&[t, t]));
    }

    /// A 256-byte aligned heap buffer standing in for title memory.
    struct Title(Vec<u8>, usize);

    impl Title {
        fn new(len: usize) -> Title {
            let v = vec![0u8; len + 256];
            let off = (256 - v.as_ptr() as usize % 256) % 256;
            Title(v, off)
        }
        fn va(&self) -> u64 {
            self.0.as_ptr() as u64 + self.1 as u64
        }
        fn put(&mut self, at: usize, b: &[u8]) {
            self.0[self.1 + at..self.1 + at + b.len()].copy_from_slice(b);
        }
    }

    fn desc(g: &Geometry) -> Vec<u8> {
        let mut b = Vec::new();
        for w in [g.kind, g.flags] {
            b.extend(w.to_le_bytes());
        }
        b.extend(g.transform.to_le_bytes());
        for w in [
            g.index_format,
            g.vertex_format,
            g.index_count,
            g.vertex_count,
        ] {
            b.extend(w.to_le_bytes());
        }
        for w in [g.indices, g.vertices, g.stride] {
            b.extend(w.to_le_bytes());
        }
        b
    }

    fn floats(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn geometries_in_title_memory_give_their_triangles() {
        let mut mem = Title::new(4096);
        // Geometry 0: four float3 vertices (stride 16), 16-bit indices, a
        // transform moving x by 10.
        let verts = [
            0.0f32, 0.0, 0.0, 9.0, 1.0, 0.0, 0.0, 9.0, 0.0, 1.0, 0.0, 9.0, 1.0, 1.0, 0.0, 9.0,
        ];
        mem.put(0, &floats(&verts));
        let ix: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        mem.put(256, &ix);
        mem.put(
            512,
            &floats(&[1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        );
        // Geometry 1: packed: one group of 3 vertices, one triangle, winding
        // reversed; vertices 8 bytes after a 32-byte prefix (offset 1,
        // mode 2 = as is, scale 0.5).
        let mut packed = Vec::new();
        for w in [1u32, 1, 0, 0, 0, 0, 0] {
            packed.extend(w.to_le_bytes());
        }
        packed.extend((1u32 << 7 | 2 << 14).to_le_bytes());
        for i in [0u16, 1, 2] {
            packed.extend(i.to_le_bytes());
        }
        mem.put(768, &packed);
        let mut prefix = floats(&[1.0, 1.0, 1.0]);
        prefix.extend(2u32.to_le_bytes());
        prefix.extend(floats(&[0.5, 0.5, 0.5, 0.0]));
        mem.put(1024, &prefix);
        let q = |a: u32, b: u32, c: u32| -> Vec<u8> {
            let d0 = a << 8 | b & 0xFF;
            let d1 = b >> 8 & 0xFFFF | c << 16;
            [d0.to_le_bytes(), d1.to_le_bytes()].concat()
        };
        mem.put(1056, &[q(0, 0, 0), q(2, 0, 0), q(0, 4, 0)].concat());
        let va = mem.va();
        let g = [
            Geometry {
                kind: 0,
                flags: 1,
                transform: va + 512,
                index_format: R16_UINT,
                vertex_format: R32G32B32_FLOAT,
                index_count: 6,
                vertex_count: 4,
                indices: va + 256,
                vertices: va,
                stride: 16,
            },
            Geometry {
                kind: 0,
                flags: 0,
                transform: 0,
                index_format: PACKED_INDICES,
                vertex_format: PACKED_VERTICES,
                index_count: 3,
                vertex_count: 3,
                indices: va + 768,
                vertices: va + 1056,
                stride: 0x8008,
            },
        ];
        // Layout 0 (an array) and 1 (pointers) read the same.
        let array: Vec<u8> = g.iter().flat_map(desc).collect();
        mem.put(2048, &array);
        mem.put(
            2560,
            &[(va + 2048).to_le_bytes(), (va + 2104).to_le_bytes()].concat(),
        );
        let a = geometries(2, 0, va + 2048).unwrap();
        let b = geometries(2, 1, va + 2560).unwrap();
        let tris = triangles(&a).unwrap();
        assert_eq!(format!("{:?}", triangles(&b).unwrap()), format!("{tris:?}"));
        assert_eq!(tris.len(), 3);
        assert_eq!(
            tris[1].v,
            [[10.0, 1.0, 0.0], [11.0, 0.0, 0.0], [11.0, 1.0, 0.0]]
        );
        assert_eq!(
            (tris[1].geometry, tris[1].flags, tris[1].primitive),
            (0, 1, 1)
        );
        // Slots 0, 1, 2 name pool vertices 0, 1, 2; the stride's bit 15
        // reverses the triangle to (2, 1, 0).
        assert_eq!(
            tris[2].v,
            [[1.0, 3.0, 1.0], [2.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        );
        assert_eq!((tris[2].geometry, tris[2].primitive), (1, 0));
        // An index past the vertices makes that triangle inactive.
        let ix: Vec<u8> = [0u16, 1, 9].iter().flat_map(|i| i.to_le_bytes()).collect();
        mem.put(256, &ix);
        let t = triangles(&geometries(1, 0, va + 2048).unwrap()).unwrap();
        assert!(t[0].v[0][0].is_nan() && !t[1].v[0][0].is_nan());
        // Formats the builder does not read are refused.
        let mut odd = g[0];
        odd.vertex_format = 24;
        assert!(triangles(&[odd]).is_err());
    }

    #[test]
    fn instances_read_their_structures_headers() {
        let tri = Triangle {
            v: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            geometry: 0,
            flags: 1,
            primitive: 0,
        };
        let blas = xdxr::build_blas(&[tri]).unwrap();
        let mut mem = Title::new(8192);
        mem.put(0, &blas);
        let va = mem.va();
        let inst = |blas: u64| -> Vec<u8> {
            let mut b = floats(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
            b.extend(0xFF00_0007u32.to_le_bytes());
            b.extend(0u32.to_le_bytes());
            b.extend(blas.to_le_bytes());
            b
        };
        // A built structure, nothing, and memory that is no header.
        mem.put(4096, &[inst(va), inst(0), inst(va + 2048)].concat());
        let list = instances(3, 0, va + 4096).unwrap();
        assert_eq!(list[0].1.map(|b| b.root), Some(u32_at(&blas, 48)));
        assert!(list[1].1.is_none() && list[2].1.is_none());
        assert_eq!(list[0].0.id_mask, 0xFF00_0007);
        mem.put(
            6144,
            &[(va + 4096).to_le_bytes(), (va + 4160).to_le_bytes()].concat(),
        );
        let by_pointer = instances(2, 1, va + 6144).unwrap();
        assert_eq!(by_pointer, list[..2]);
        let tlas = xdxr::build_tlas(&list).unwrap();
        assert!(xdxr::validate_runtime(&tlas).is_empty());
    }

    /// A mesh's order is kept from its second build on, used from the third,
    /// and one build in `SORT_EVERY` sorts again.
    #[test]
    fn a_mesh_built_again_gets_its_kept_order_and_sorts_now_and_then() {
        if !keeps_order() {
            return;
        }
        let tris: Vec<Triangle> = (0..9u32)
            .map(|i| Triangle {
                v: std::array::from_fn(|s| [i as f32, s as f32, (i * s as u32) as f32]),
                geometry: 0,
                flags: 1,
                primitive: i,
            })
            .collect();
        let key = 0x7e57_0000_0000_1234;
        let order = || xdxr::build_blas_in(&tris, None).unwrap().1;
        // First build: nothing kept before, nothing kept after.
        assert!(order_for(key, 9).is_none());
        order_keep(key, order());
        assert!(order_for(key, 9).is_none());
        // Second build: kept.
        order_keep(key, order());
        // Another count: not this order.
        assert!(order_for(key, 10).is_none());
        let mut sorted = 0;
        for _ in 0..2 * SORT_EVERY {
            match order_for(key, 9) {
                Some(o) => assert_eq!(o.len(), 9),
                None => {
                    sorted += 1;
                    order_keep(key, order());
                }
            }
        }
        assert_eq!(sorted, 2);
    }

    /// The key of a mesh's order: the same whatever its vertices' address.
    #[test]
    fn a_mesh_in_another_pose_has_the_same_topology() {
        let g = Geometry {
            kind: 0,
            flags: 1,
            transform: 0,
            index_format: R16_UINT,
            vertex_format: R32G32B32_FLOAT,
            index_count: 300,
            vertex_count: 120,
            indices: 0x2_0000_1000,
            vertices: 0x2_0000_8000,
            stride: 12,
        };
        let moved = Geometry { vertices: 0x2_0040_0000, ..g };
        let other = Geometry { indices: 0x2_0000_2000, ..g };
        assert_eq!(topology(&[g]), topology(&[moved]));
        assert_ne!(topology(&[g]), topology(&[other]));
        assert_ne!(topology(&[g]), topology(&[g, g]));
    }

    /// A spare buffer comes back, the smallest that is large enough.
    #[test]
    fn spare_buffers_are_handed_out_again() {
        spared(Vec::with_capacity(5_000_011));
        spared(Vec::with_capacity(7_000_003));
        let b = spare(5_000_000);
        assert!(b.capacity() >= 5_000_000);
        spared(b);
    }
}
