//! The Xbox XDXR BVH4 runtime layout that the title's ray-tracing
//! programs traverse themselves (the ray-tracing design notes, stage 3):
//! bottom-level structures built from triangles, top-level ones from
//! instance descriptions, and offline (dehydrated) bottom-level structures
//! rehydrated with their geometry. Pure: bytes in, bytes out.
//!
//! Sources. The records follow the state's clean-room XDXR notes and
//! reference tools (`docs/bvh.md` 3.1 and 4a, `tools/xdxr_bvh.py`,
//! `tools/bvh_rehydrate.py`, GPL-3.0), reimplemented here:
//! - header (64 bytes): flags, `totalSizeIn64BNodes` (the size in 64-byte
//!   units, without the header), crc, element count, scene bounds,
//!   `offsetToNodes`, prim remap, `rootNodePtr`, `offsetToElements`,
//!   `offsetToParents`, `compressionParams`;
//! - node pointers: type in bits 2:0 (TRI0-3, BOX16, BOX32, INSTANCE),
//!   the 64-byte unit from the header in the rest; `!0` is none;
//! - BOX32 (128 bytes): four child pointers, four boxes (min xyz, max xyz);
//!   a leaf (64 bytes): four vertices, `geometry << 8 | flags` (bit 7: a
//!   second triangle), the two primitive indices, the vertex-order word;
//! - the parent table: one pointer per 64-byte unit from the elements on.
//!
//! The INSTANCE record (128 bytes) is the one the console's own top-level
//! build writes, read from the `LoadInstances` program of the title's
//! `XboxBvhBuilder.dll`: object-to-world as given (+0), instance id and
//! mask (+48; the mask cleared without a structure), hit-group offset and
//! flags (+52), the structure's root pointer with two flag bits (+56: bit 31
//! an identity rotation, bit 30 a leaf frame folded in), the structure's
//! address >> 8 (+60), world-to-object as translation then the 3x3 rows
//! (+64), the instance's index (+112), its parent (+116) and the
//! structure's `compressionParams` (+120). The world-to-object matrix folds
//! in the bottom level's leaf frame (`(R v - t) s`), so its leaves may be
//! stored scaled and moved, as rehydrated ones are.
//!
//! Choices of ours (any valid tree traverses the same): BOX32 nodes only, a
//! median split along the widest centroid axis into four, one triangle per
//! leaf, the regions in the order header, parent table, elements, nodes. The
//! tree's shape depends on the element count only, so the size is known
//! before the geometry is read.

/// Bytes of the header and of a 64-byte unit.
pub const UNIT: usize = 64;
pub const LEAF: usize = 64;
pub const BOX32_SIZE: usize = 128;
pub const INSTANCE_SIZE: usize = 128;

pub const TRI0: u32 = 0;
pub const TRI1: u32 = 1;
pub const BOX16: u32 = 4;
pub const BOX32: u32 = 5;
pub const INSTANCE: u32 = 6;
/// No node.
pub const INVALID: u32 = !0;

pub const FLAG_BOTTOM_LEVEL: u32 = 0x8000_0000;
pub const FLAG_DEHYDRATED: u32 = 0x0100_0000;
pub const FLAG_UPDATABLE: u32 = 0x0004_0000;
/// The format version of every structure the title has (low byte).
pub const VERSION: u32 = 6;
/// `compressionParams` without a leaf frame.
pub const NO_FRAME: u32 = 0x007F_7F7F;

const IDENTITY_ROTATION: u32 = 0x8000_0000;
const FOLDED_FRAME: u32 = 0x4000_0000;
/// Leaf vertex-order word of a triangle stored as given (slots 0, 1, 2).
const ORDER_AS_GIVEN: u32 = 1 | 2 << 2;

/// An axis-aligned box; empty when `lo > hi`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub lo: [f32; 3],
    pub hi: [f32; 3],
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        lo: [f32::MAX; 3],
        hi: [-f32::MAX; 3],
    };

    pub fn of(points: &[[f32; 3]]) -> Aabb {
        let mut b = Aabb::EMPTY;
        for p in points {
            b.add(*p);
        }
        b
    }

    pub fn add(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(p[k]);
            self.hi[k] = self.hi[k].max(p[k]);
        }
    }

    pub fn join(&mut self, o: &Aabb) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(o.lo[k]);
            self.hi[k] = self.hi[k].max(o.hi[k]);
        }
    }

    pub fn is_empty(&self) -> bool {
        (0..3).any(|k| {
            self.lo[k]
                .partial_cmp(&self.hi[k])
                .is_none_or(|o| o.is_gt())
        })
    }

    fn centre(&self) -> [f32; 3] {
        std::array::from_fn(|k| (self.lo[k] + self.hi[k]) * 0.5)
    }
}

fn put_u32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_f32(b: &mut [u8], at: usize, v: f32) {
    put_u32(b, at, v.to_bits());
}

pub fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn f32_at(b: &[u8], at: usize) -> f32 {
    f32::from_bits(u32_at(b, at))
}

/// A node pointer to the record at byte `offset` from the header.
pub fn ptr(offset: usize, kind: u32) -> u32 {
    debug_assert!(offset.is_multiple_of(UNIT));
    ((offset / UNIT) as u32) << 3 | kind
}

/// The byte offset from the header of the record `p` names.
pub fn ptr_offset(p: u32) -> usize {
    (p >> 3) as usize * UNIT
}

/// The header fields of a structure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Header {
    pub flags: u32,
    pub units: u32,
    pub elements: u32,
    pub bounds: Aabb,
    pub nodes_off: u32,
    pub prim_remap: u32,
    pub root: u32,
    pub elements_off: u32,
    pub parents_off: u32,
    pub compression: u32,
}

impl Header {
    /// The header at the start of `b` (at least 64 bytes).
    pub fn read(b: &[u8]) -> Option<Header> {
        if b.len() < UNIT {
            return None;
        }
        Some(Header {
            flags: u32_at(b, 0),
            units: u32_at(b, 4),
            elements: u32_at(b, 12),
            bounds: Aabb {
                lo: std::array::from_fn(|k| f32_at(b, 16 + 4 * k)),
                hi: std::array::from_fn(|k| f32_at(b, 28 + 4 * k)),
            },
            nodes_off: u32_at(b, 40),
            prim_remap: u32_at(b, 44),
            root: u32_at(b, 48),
            elements_off: u32_at(b, 52),
            parents_off: u32_at(b, 56),
            compression: u32_at(b, 60),
        })
    }

    fn write(&self, b: &mut [u8]) {
        put_u32(b, 0, self.flags);
        put_u32(b, 4, self.units);
        put_u32(b, 8, 0);
        put_u32(b, 12, self.elements);
        for k in 0..3 {
            put_f32(b, 16 + 4 * k, self.bounds.lo[k]);
            put_f32(b, 28 + 4 * k, self.bounds.hi[k]);
        }
        put_u32(b, 40, self.nodes_off);
        put_u32(b, 44, self.prim_remap);
        put_u32(b, 48, self.root);
        put_u32(b, 52, self.elements_off);
        put_u32(b, 56, self.parents_off);
        put_u32(b, 60, self.compression);
    }

    /// Bytes from the header to the end: `64 * (units + 1)`.
    pub fn total_bytes(&self) -> usize {
        (self.units as usize + 1) * UNIT
    }

    /// A runtime structure of the title's version, not dehydrated.
    pub fn is_runtime(&self) -> bool {
        self.flags & 0xFF == VERSION && self.flags & FLAG_DEHYDRATED == 0 && self.units > 0
    }
}

// ---- tree ------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Child {
    Node(u32),
    Element(u32),
}

/// A node's children: four at most.
#[derive(Clone, Copy)]
struct Kids {
    count: u8,
    kids: [Child; 4],
}

impl Kids {
    const NONE: Kids = Kids {
        count: 0,
        kids: [Child::Element(0); 4],
    };

    fn push(&mut self, c: Child) {
        self.kids[self.count as usize] = c;
        self.count += 1;
    }

    fn get(&self, s: usize) -> Option<&Child> {
        self.kids[..self.count as usize].get(s)
    }

    #[cfg(test)]
    fn iter(&self) -> impl Iterator<Item = &Child> {
        self.kids[..self.count as usize].iter()
    }
}

#[cfg(test)]
impl std::ops::Index<usize> for Kids {
    type Output = Child;

    fn index(&self, s: usize) -> &Child {
        &self.kids[..self.count as usize][s]
    }
}

struct Node {
    children: Kids,
    bounds: Aabb,
}

/// The order a tree was built in: its elements as the tree's leaves follow
/// one another. A tree's shape depends on the count of its elements alone,
/// so a tree over as many elements can be built in the same order with
/// nothing sorted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Order(Vec<u32>);

impl Order {
    /// The count of elements the order is of.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The groups a node of `n` elements splits into: two median cuts.
fn groups(n: usize) -> Vec<usize> {
    let cut = |m: usize| {
        if m < 2 {
            vec![m]
        } else {
            vec![m / 2, m - m / 2]
        }
    };
    cut(n / 2).into_iter().chain(cut(n - n / 2)).collect()
}

/// Inner nodes of the tree over `n` elements.
pub fn node_count(n: usize) -> usize {
    if n <= 4 {
        return 1;
    }
    1 + groups(n)
        .into_iter()
        .filter(|&g| g > 1)
        .map(node_count)
        .sum::<usize>()
}

/// The tree over `boxes`: node 0 is the root.
fn build_tree(boxes: &[Aabb]) -> Vec<Node> {
    build_tree_in(boxes, None).0
}

/// The tree over `boxes` and the order it was built in. With the `order`
/// of a tree over as many boxes it is built in that order, nothing sorted.
fn build_tree_in(boxes: &[Aabb], order: Option<&Order>) -> (Vec<Node>, Order) {
    let mut nodes = Vec::with_capacity(node_count(boxes.len()));
    let ids = match order.filter(|o| o.0.len() == boxes.len()) {
        Some(order) => {
            let mut ids = order.0.clone();
            node(&mut nodes, &mut ids, boxes, None);
            ids
        }
        None => {
            let centres: Vec<[f32; 3]> = boxes
                .iter()
                .map(|b| if b.is_empty() { [0.0; 3] } else { b.centre() })
                .collect();
            let mut ids: Vec<u32> = (0..boxes.len() as u32).collect();
            node(&mut nodes, &mut ids, boxes, Some(&centres));
            ids
        }
    };
    (nodes, Order(ids))
}

fn split(ids: &mut [u32], centres: &[[f32; 3]]) -> usize {
    let mid = ids.len() / 2;
    if ids.len() < 2 {
        return ids.len();
    }
    let mut b = Aabb::EMPTY;
    for &i in ids.iter() {
        b.add(centres[i as usize]);
    }
    let axis = (0..3)
        .max_by(|&x, &y| (b.hi[x] - b.lo[x]).total_cmp(&(b.hi[y] - b.lo[y])))
        .unwrap_or(0);
    ids.select_nth_unstable_by(mid, |&x, &y| {
        centres[x as usize][axis].total_cmp(&centres[y as usize][axis])
    });
    mid
}

/// The node over `ids` and, below it, its subtree. With `centres` the
/// elements are cut at their medians; without, `ids` is taken as a tree's
/// order and stays as it is.
fn node(
    nodes: &mut Vec<Node>,
    ids: &mut [u32],
    boxes: &[Aabb],
    centres: Option<&[[f32; 3]]>,
) -> u32 {
    let me = nodes.len();
    nodes.push(Node {
        children: Kids::NONE,
        bounds: Aabb::EMPTY,
    });
    // Where the parts end: single elements, or the quarters of two cuts.
    let n = ids.len();
    let mut ends = [0usize; 4];
    let mut parts = 0;
    if n <= 4 {
        for (e, end) in ends.iter_mut().enumerate().take(n) {
            *end = e + 1;
        }
        parts = n;
    } else {
        let mid = n / 2;
        if let Some(c) = centres {
            split(ids, c);
        }
        for (lo, hi) in [(0, mid), (mid, n)] {
            if let Some(c) = centres {
                split(&mut ids[lo..hi], c);
            }
            ends[parts] = lo + (hi - lo) / 2;
            ends[parts + 1] = hi;
            parts += 2;
        }
    }
    let mut children = Kids::NONE;
    let mut bounds = Aabb::EMPTY;
    let mut lo = 0;
    for &hi in &ends[..parts] {
        if hi - lo == 1 {
            let e = ids[lo];
            bounds.join(&boxes[e as usize]);
            children.push(Child::Element(e));
        } else {
            let k = node(nodes, &mut ids[lo..hi], boxes, centres);
            bounds.join(&nodes[k as usize].bounds);
            children.push(Child::Node(k));
        }
        lo = hi;
    }
    nodes[me].children = children;
    nodes[me].bounds = bounds;
    me as u32
}

/// Where a structure's regions lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub elements: usize,
    pub element_size: usize,
    pub nodes: usize,
    pub parents_off: usize,
    pub elements_off: usize,
    pub nodes_off: usize,
    pub size: usize,
}

impl Layout {
    /// A structure over `count` triangles (`top`: instances).
    pub fn new(count: usize, top: bool) -> Option<Layout> {
        let element_size = if top { INSTANCE_SIZE } else { LEAF };
        let nodes = node_count(count);
        let body = count.checked_mul(element_size)? + nodes * BOX32_SIZE;
        let parents_off = UNIT;
        let elements_off = parents_off + (4 * (body / UNIT)).next_multiple_of(UNIT);
        let nodes_off = elements_off + count * element_size;
        let size = nodes_off + nodes * BOX32_SIZE;
        // Pointers keep the unit in 29 bits.
        (size < 1 << 32 && size / UNIT < 1 << 29).then_some(Layout {
            elements: count,
            element_size,
            nodes,
            parents_off,
            elements_off,
            nodes_off,
            size,
        })
    }
}

/// Writes the tree's nodes, the parent table and the header into `out`.
fn write_tree(
    out: &mut [u8],
    l: &Layout,
    nodes: &[Node],
    flags: u32,
    element_ptr: impl Fn(u32) -> u32,
    element_box: impl Fn(u32) -> Aabb,
) {
    let node_ptr = |n: u32| ptr(l.nodes_off + n as usize * BOX32_SIZE, BOX32);
    let entries = (l.size - l.elements_off) / UNIT;
    // Every entry INVALID (all ones) until a node names its unit.
    out[l.parents_off..l.parents_off + 4 * entries].fill(0xFF);
    for (i, n) in nodes.iter().enumerate() {
        let at = l.nodes_off + i * BOX32_SIZE;
        let me = node_ptr(i as u32);
        let mut record = [0u8; BOX32_SIZE];
        for s in 0..4 {
            let (p, b) = match n.children.get(s) {
                Some(&Child::Node(c)) => (node_ptr(c), nodes[c as usize].bounds),
                Some(&Child::Element(e)) => (element_ptr(e), element_box(e)),
                None => (INVALID, Aabb::EMPTY),
            };
            record[4 * s..4 * s + 4].copy_from_slice(&p.to_le_bytes());
            for k in 0..3 {
                let (lo, hi) = (16 + 24 * s + 4 * k, 28 + 24 * s + 4 * k);
                record[lo..lo + 4].copy_from_slice(&b.lo[k].to_le_bytes());
                record[hi..hi + 4].copy_from_slice(&b.hi[k].to_le_bytes());
            }
            if p != INVALID {
                let u = (ptr_offset(p) - l.elements_off) / UNIT;
                put_u32(out, l.parents_off + 4 * u, me);
                if p & 7 == INSTANCE {
                    put_u32(out, ptr_offset(p) + 116, me);
                }
            }
        }
        out[at..at + BOX32_SIZE].copy_from_slice(&record);
    }
    Header {
        flags,
        units: (l.size / UNIT - 1) as u32,
        elements: l.elements as u32,
        bounds: nodes[0].bounds,
        nodes_off: l.nodes_off as u32,
        prim_remap: 0,
        root: node_ptr(0),
        elements_off: l.elements_off as u32,
        parents_off: l.parents_off as u32,
        compression: NO_FRAME,
    }
    .write(out);
}

// ---- bottom level ------------------------------------------------------------

/// One triangle of a bottom-level build.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Triangle {
    pub v: [[f32; 3]; 3],
    pub geometry: u32,
    /// `D3D12_RAYTRACING_GEOMETRY_FLAGS` (bit 0 opaque).
    pub flags: u8,
    pub primitive: u32,
}

impl Triangle {
    /// D3D12: a triangle with a NaN coordinate is inactive (never hit).
    fn bounds(&self) -> Aabb {
        if self.v.iter().flatten().any(|c| !c.is_finite()) {
            Aabb::EMPTY
        } else {
            Aabb::of(&self.v)
        }
    }
}

/// A bottom-level structure of `tris` (the layout of their count).
pub fn build_blas(tris: &[Triangle]) -> Option<Vec<u8>> {
    build_blas_in(tris, None).map(|(out, _)| out)
}

/// A bottom-level structure of `tris`, and the order its tree was built in.
/// With the `order` of a structure of as many triangles the tree is built
/// in that order: the same triangles hang under the same nodes, nothing is
/// sorted, and every box is that of the triangles as they are now (a mesh
/// that moved since: its tree is as right, and as tight as the triangles
/// have stayed near their neighbours).
pub fn build_blas_in(tris: &[Triangle], order: Option<&Order>) -> Option<(Vec<u8>, Order)> {
    build_blas_into(tris, order, Vec::new())
}

/// [`build_blas_in`] into `out`, a buffer to use again (what it held is
/// dropped): a structure is hundreds of kilobytes, and fresh memory of that
/// size costs the build a page fault every four.
pub fn build_blas_into(
    tris: &[Triangle],
    order: Option<&Order>,
    mut out: Vec<u8>,
) -> Option<(Vec<u8>, Order)> {
    let l = Layout::new(tris.len(), false)?;
    out.clear();
    out.resize(l.size, 0);
    let boxes: Vec<Aabb> = tris.iter().map(Triangle::bounds).collect();
    let leaves = &mut out[l.elements_off..l.elements_off + tris.len() * LEAF];
    for (leaf, t) in leaves.chunks_exact_mut(LEAF).zip(tris) {
        let mut b = [0u8; LEAF];
        for (s, v) in t.v.iter().enumerate() {
            for k in 0..3 {
                b[12 * s + 4 * k..12 * s + 4 * k + 4].copy_from_slice(&v[k].to_le_bytes());
            }
        }
        for k in 0..3 {
            b[36 + 4 * k..40 + 4 * k].copy_from_slice(&f32::NAN.to_le_bytes());
        }
        let word = t.geometry << 8 | u32::from(t.flags & 0x7F);
        b[48..52].copy_from_slice(&word.to_le_bytes());
        b[52..56].copy_from_slice(&t.primitive.to_le_bytes());
        b[56..60].copy_from_slice(&INVALID.to_le_bytes());
        b[60..64].copy_from_slice(&ORDER_AS_GIVEN.to_le_bytes());
        leaf.copy_from_slice(&b);
    }
    let (nodes, order) = build_tree_in(&boxes, order);
    write_tree(
        &mut out,
        &l,
        &nodes,
        FLAG_BOTTOM_LEVEL | VERSION,
        |e| ptr(l.elements_off + e as usize * LEAF, TRI0),
        |e| boxes[e as usize],
    );
    Some((out, order))
}

// ---- top level ---------------------------------------------------------------

/// What an instance needs of its bottom-level structure's header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlasInfo {
    pub root: u32,
    /// Scene bounds (object space).
    pub bounds: Aabb,
    pub compression: u32,
}

impl BlasInfo {
    pub fn of(h: &Header) -> Option<BlasInfo> {
        (h.is_runtime() && h.flags & FLAG_BOTTOM_LEVEL != 0).then_some(BlasInfo {
            root: h.root,
            bounds: h.bounds,
            compression: h.compression,
        })
    }
}

/// One `D3D12_RAYTRACING_INSTANCE_DESC` (64 bytes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    /// Object to world, three rows of four.
    pub transform: [f32; 12],
    pub id_mask: u32,
    pub contribution_flags: u32,
    pub blas: u64,
}

impl Instance {
    pub fn read(b: &[u8]) -> Instance {
        Instance {
            transform: std::array::from_fn(|k| f32_at(b, 4 * k)),
            id_mask: u32_at(b, 48),
            contribution_flags: u32_at(b, 52),
            blas: u64::from(u32_at(b, 56)) | u64::from(u32_at(b, 60)) << 32,
        }
    }
}

/// A leaf frame `(R v - t) s` (`compressionParams`, of a header with these
/// scene bounds): R, t, s.
pub struct LeafFrame {
    pub on: bool,
    pub r: [[f32; 3]; 3],
    pub t: [f32; 3],
    pub s: [f32; 3],
}

fn round(x: f64) -> f32 {
    x as f32
}

/// One of the 64 frame rotations: Rz Ry Rx, multiples of pi/8, rounded to
/// float32 after every operation.
pub fn rotation(index: u32) -> [[f32; 3]; 3] {
    use std::f64::consts::PI;
    let c = [
        1.0,
        (PI / 8.0).cos(),
        (PI / 4.0).cos(),
        (3.0 * PI / 8.0).cos(),
        0.0,
    ];
    let (ix, iy, iz) = (
        (index & 3) as usize,
        (index >> 2 & 3) as usize,
        (index >> 4 & 3) as usize,
    );
    let (cx, sx, cy, sy, cz, sz) = (
        round(c[ix]),
        round(c[4 - ix]),
        round(c[iy]),
        round(c[4 - iy]),
        round(c[iz]),
        round(c[4 - iz]),
    );
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, sx], [0.0, -sx, cx]];
    let ry = [[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]];
    let rz = [[cz, sz, 0.0], [-sz, cz, 0.0], [0.0, 0.0, 1.0]];
    let mul = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| -> [[f32; 3]; 3] {
        std::array::from_fn(|r| {
            std::array::from_fn(|col| {
                let mut acc = 0f32;
                for m in 0..3 {
                    acc = round(
                        f64::from(acc)
                            + f64::from(round(f64::from(a[r][m]) * f64::from(b[m][col]))),
                    );
                }
                acc
            })
        })
    };
    mul(rz, mul(ry, rx))
}

impl LeafFrame {
    pub fn new(word: u32, bounds: &Aabb) -> LeafFrame {
        let mut t = [0.0; 3];
        let mut s = [1.0; 3];
        if word >> 30 & 1 != 0 {
            for a in 0..3 {
                let (lo, hi) = (bounds.lo[a], bounds.hi[a]);
                if lo > 0.0 || hi < 0.0 {
                    t[a] = round(f64::from(round(f64::from(lo) + f64::from(hi))) * 0.5);
                }
            }
        }
        if word >> 31 != 0 {
            s = std::array::from_fn(|a| f32::from_bits((word >> (8 * a) & 0xFF) << 23));
        }
        LeafFrame {
            on: word != NO_FRAME,
            r: rotation(word >> 24 & 0x3F),
            t,
            s,
        }
    }

    /// `(R v - t) s`, rounded as the console's rehydration does.
    pub fn apply(&self, v: [f32; 3]) -> [f32; 3] {
        if !self.on {
            return v;
        }
        std::array::from_fn(|row| {
            let r = self.r[row];
            let mut acc = round(f64::from(r[0]) * f64::from(v[0]));
            acc = round(f64::from(r[1]) * f64::from(v[1]) + f64::from(acc));
            acc = round(f64::from(r[2]) * f64::from(v[2]) + f64::from(acc));
            round(
                f64::from(round(f64::from(acc) - f64::from(self.t[row]))) * f64::from(self.s[row]),
            )
        })
    }
}

/// The world-to-object record (translation, then the 3x3 rows) and the
/// root pointer's flag bits for an instance whose structure has
/// `compressionParams` `cp` and scene bounds `bounds`.
pub fn world_to_object(m: &[f32; 12], cp: u32, bounds: &Aabb) -> ([f32; 12], u32) {
    let [m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23] = *m;
    // The inverse as LoadInstances computes it in float32: cofactors, the
    // determinant, then the translation.
    let c = [
        [
            m11 * m22 - m21 * m12,
            m21 * m02 - m01 * m22,
            m01 * m12 - m11 * m02,
        ],
        [
            m20 * m12 - m10 * m22,
            m00 * m22 - m20 * m02,
            m10 * m02 - m00 * m12,
        ],
        [
            m10 * m21 - m11 * m20,
            m01 * m20 - m00 * m21,
            m11 * m00 - m01 * m10,
        ],
    ];
    let det = c[0][0] * m00 + c[0][1] * m10 + c[0][2] * m20;
    let inv_det = if det == 0.0 { 0.0 } else { 1.0 / det };
    let inv: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|k| c[r][k] * inv_det));
    let t: [f32; 3] =
        std::array::from_fn(|r| -(inv[r][0] * m03 + inv[r][1] * m13 + inv[r][2] * m23));
    let rot = cp >> 24 & 0x3F;
    let mut flags = if det == 1.0
        && inv[0][0] == 1.0
        && inv[1][1] == 1.0
        && inv[2][2] == 1.0
        && (cp as i32) >= 0
        && rot == 0
    {
        IDENTITY_ROTATION
    } else {
        0
    };
    let (r, t) = if cp > 0xFF_FFFF {
        flags |= FOLDED_FRAME;
        // World to leaf: S (R (inv x + t) - tf).
        let f = LeafFrame::new(cp, bounds);
        let r: [[f32; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|k| {
                let x: f64 = (0..3)
                    .map(|j| f64::from(f.r[i][j]) * f64::from(inv[j][k]))
                    .sum();
                (x * f64::from(f.s[i])) as f32
            })
        });
        let t: [f32; 3] = std::array::from_fn(|i| {
            let x: f64 = (0..3).map(|j| f64::from(f.r[i][j]) * f64::from(t[j])).sum();
            ((x - f64::from(f.t[i])) * f64::from(f.s[i])) as f32
        });
        (r, t)
    } else {
        (inv, t)
    };
    (
        [
            t[0], t[1], t[2], r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0],
            r[2][1], r[2][2],
        ],
        flags,
    )
}

/// `x' = M x` for a geometry's 3x4 transform, rounded as the console's
/// rehydration does (the state's model: products and sums to float32 in turn).
pub fn transform_point_rounded(m: &[f32; 12], v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| {
        let mut acc = round(f64::from(m[4 * r]) * f64::from(v[0]));
        acc = round(f64::from(m[4 * r + 1]) * f64::from(v[1]) + f64::from(acc));
        acc = round(f64::from(m[4 * r + 2]) * f64::from(v[2]) + f64::from(acc));
        round(f64::from(acc) + f64::from(m[4 * r + 3]))
    })
}

fn transform_point(m: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| {
        m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3]
    })
}

/// The world box of `bounds` placed by `m`.
fn world_box(m: &[f32; 12], bounds: &Aabb) -> Aabb {
    if bounds.is_empty() {
        return Aabb::EMPTY;
    }
    let mut b = Aabb::EMPTY;
    for i in 0..8 {
        let c = std::array::from_fn(|k| {
            if i >> k & 1 == 0 {
                bounds.lo[k]
            } else {
                bounds.hi[k]
            }
        });
        b.add(transform_point(m, c));
    }
    if (0..3).any(|k| !b.lo[k].is_finite() || !b.hi[k].is_finite()) {
        return Aabb::EMPTY;
    }
    b
}

/// A top-level structure over `instances`, each with its structure's header
/// (None: no structure there yet; the instance is then never hit).
pub fn build_tlas(instances: &[(Instance, Option<BlasInfo>)]) -> Option<Vec<u8>> {
    let l = Layout::new(instances.len(), true)?;
    let mut out = vec![0u8; l.size];
    let mut boxes = Vec::with_capacity(instances.len());
    for (h, (inst, blas)) in instances.iter().enumerate() {
        let at = l.elements_off + h * INSTANCE_SIZE;
        let active = blas.filter(|_| inst.blas != 0);
        let (cp, root, bounds) = match active {
            Some(b) => (b.compression, b.root & 0x3FFF_FFFF, b.bounds),
            None => (NO_FRAME, 0, Aabb::EMPTY),
        };
        for (k, v) in inst.transform.iter().enumerate() {
            put_f32(&mut out, at + 4 * k, *v);
        }
        let (w2o, flags) = world_to_object(&inst.transform, cp, &bounds);
        let mask = if active.is_some() {
            inst.id_mask
        } else {
            inst.id_mask & 0xFF_FFFF
        };
        put_u32(&mut out, at + 48, mask);
        put_u32(&mut out, at + 52, inst.contribution_flags);
        put_u32(&mut out, at + 56, flags | root);
        put_u32(&mut out, at + 60, (inst.blas >> 8) as u32);
        for (k, v) in w2o.iter().enumerate() {
            put_f32(&mut out, at + 64 + 4 * k, *v);
        }
        put_u32(&mut out, at + 112, h as u32);
        put_u32(&mut out, at + 120, cp);
        boxes.push(match active {
            Some(_) if mask >> 24 != 0 => world_box(&inst.transform, &bounds),
            _ => Aabb::EMPTY,
        });
    }
    let nodes = build_tree(&boxes);
    write_tree(
        &mut out,
        &l,
        &nodes,
        VERSION,
        |e| ptr(l.elements_off + e as usize * INSTANCE_SIZE, INSTANCE),
        |e| boxes[e as usize],
    );
    Some(out)
}

// ---- rehydration ---------------------------------------------------------------

/// A geometry of a structure being rehydrated: its triangles' vertex
/// indices and its vertices (with the geometry's transform applied).
pub trait Mesh {
    fn triangle(&self, prim: u32) -> Option<[u32; 3]>;
    fn vertex(&self, index: u32) -> Option<[f32; 3]>;
}

const LEAVES_PER_CHUNK: usize = 2048;
const CHUNK_STRIDE: usize = 1 << 17;
const GROUP: usize = 64;
const SLOT_OF_ORDER: [usize; 3] = [2, 0, 1];
const HALF_POS_INF: u16 = 0x7C00;
const HALF_NEG_INF: u16 = 0xFC00;
const HALF_MIN_NORMAL: f32 = 1.0 / 16384.0;

fn min_num(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a <= b {
        a
    } else {
        b
    }
}

fn max_num(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a >= b {
        a
    } else {
        b
    }
}

/// The half nearest `x` (round to nearest even; past the range: infinity).
pub fn to_half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    if x.is_nan() {
        return sign | 0x7E00;
    }
    let a = x.abs();
    if a >= 65520.0 {
        return sign | 0x7C00;
    }
    if a < HALF_MIN_NORMAL {
        // Subnormal halves: steps of 2^-24.
        let q = (f64::from(a) * f64::from(1u32 << 24)).round_ties_even() as u16;
        return sign | q;
    }
    let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let m = b & 0x7F_FFFF;
    let mut h = (e as u32) << 10 | m >> 13;
    let rest = m & 0x1FFF;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

pub fn from_half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10 & 0x1F) as i32;
    let m = f32::from(h & 0x3FF);
    sign * match e {
        0 => m * (1.0 / 16_777_216.0),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// The largest half not above `x` (a BOX16 minimum).
fn half_down(x: f32) -> u16 {
    if x.is_nan() {
        return to_half(x);
    }
    let b = x.to_bits();
    let y = if x < 0.0 {
        min_num(
            f32::from_bits(b.wrapping_add(0x1FFF) & !0x1FFF),
            -HALF_MIN_NORMAL,
        )
    } else {
        let y = f32::from_bits(b & !0x1FFF);
        if y < HALF_MIN_NORMAL { 0.0 } else { y }
    };
    to_half(y)
}

/// The smallest half not below `x` (a BOX16 maximum).
fn half_up(x: f32) -> u16 {
    if x.is_nan() {
        return to_half(x);
    }
    let b = x.to_bits();
    let y = if x > 0.0 {
        max_num(
            f32::from_bits(b.wrapping_add(0x1FFF) & !0x1FFF),
            HALF_MIN_NORMAL,
        )
    } else {
        let y = f32::from_bits(b & !0x1FFF);
        if y > -HALF_MIN_NORMAL { 0.0 } else { y }
    };
    to_half(y)
}

fn u24(b: &[u8], at: usize) -> u32 {
    u32::from(b[at]) | u32::from(b[at + 1]) << 8 | u32::from(b[at + 2]) << 16
}

fn kept_header_bytes(h: &Header) -> usize {
    let n = if h.prim_remap != 0 {
        h.parents_off as usize
    } else {
        let k = (h.flags >> 20 & 15) as usize;
        16 * (9 * k * k + 4)
    };
    n.next_multiple_of(16)
}

/// The parent entry of the record at `offset`, if the structure stores it
/// (only entries from the header's end to the elements are kept).
fn stored_parent_entry(h: &Header, offset: usize, size: usize) -> Option<usize> {
    let unit = (offset as u32).wrapping_sub(h.elements_off) >> 6;
    let entry = h.parents_off.wrapping_add(4 * unit) as usize;
    (64 <= entry && entry + 4 <= (h.elements_off as usize).min(size)).then_some(entry)
}

fn node_bounds(dst: &[u8], p: u32) -> [f32; 6] {
    let (kind, at) = (p & 7, ptr_offset(p));
    let pts: Vec<[f32; 3]> = match kind {
        TRI0 => {
            let n = if u32_at(dst, at + 48) & 0x80 != 0 {
                4
            } else {
                3
            };
            (0..n)
                .map(|s| std::array::from_fn(|k| f32_at(dst, at + 12 * s + 4 * k)))
                .collect()
        }
        TRI1 => (1..4)
            .map(|s| std::array::from_fn(|k| f32_at(dst, at + 12 * s + 4 * k)))
            .collect(),
        BOX32 => {
            let f = |i: usize| f32_at(dst, at + 16 + 4 * i);
            let mut out = [f(0), f(1), f(2), f(3), f(4), f(5)];
            for s in 1..4 {
                for a in 0..3 {
                    out[a] = min_num(out[a], f(6 * s + a));
                    out[3 + a] = max_num(out[3 + a], f(6 * s + 3 + a));
                }
            }
            return out;
        }
        BOX16 => {
            let h = |i: usize| u16::from_le_bytes([dst[at + 16 + 2 * i], dst[at + 17 + 2 * i]]);
            return std::array::from_fn(|c| {
                let mut best = h(c);
                for s in 1..4 {
                    let cand = h(6 * s + c);
                    let (x, y) = (from_half(best), from_half(cand));
                    if x.is_nan() || (!y.is_nan() && if c < 3 { y < x } else { y > x }) {
                        best = cand;
                    }
                }
                from_half(best)
            });
        }
        _ => {
            return [
                f32::MAX,
                f32::MAX,
                f32::MAX,
                -f32::MAX,
                -f32::MAX,
                -f32::MAX,
            ];
        }
    };
    let mut out = [
        pts[0][0], pts[0][1], pts[0][2], pts[0][0], pts[0][1], pts[0][2],
    ];
    for p in &pts[1..] {
        for a in 0..3 {
            out[a] = min_num(out[a], p[a]);
            out[3 + a] = max_num(out[3 + a], p[a]);
        }
    }
    out
}

/// Why a structure could not be rehydrated.
pub type Error = &'static str;

fn get(b: &[u8], at: usize, len: usize) -> Result<&[u8], Error> {
    b.get(at..at + len).ok_or("the structure ends early")
}

fn write_leaves(src: &[u8], dst: &mut [u8], h: &Header, meshes: &[&dyn Mesh]) -> Result<(), Error> {
    let frame = LeafFrame::new(h.compression, &h.bounds);
    let mut remaining = h.elements as usize;
    let mut chunk = 0;
    while remaining > 0 {
        let c = remaining.min(LEAVES_PER_CHUNK);
        let base = h.elements_off as usize + chunk * CHUNK_STRIDE;
        get(src, base, 11 * c)?;
        get(dst, base, 64 * c)?;
        for i in 0..c {
            let gi = u24(src, base + 3 * i);
            let flags = u32::from(src[base + 3 * c + i]);
            let prim0 = u24(src, base + 4 * c + 3 * i);
            let prim1 = u24(src, base + 7 * c + 3 * i);
            let order = u32::from(src[base + 10 * c + i]);
            let g = *meshes
                .get(gi as usize)
                .ok_or("a leaf names a geometry past the descriptions")?;
            let ix = g
                .triangle(prim0)
                .ok_or("a leaf's triangle is past its geometry")?;
            let mut tri = [[0f32; 3]; 3];
            for (t, &i) in tri.iter_mut().zip(&ix) {
                *t = frame.apply(g.vertex(i).ok_or("a vertex is past its geometry")?);
            }
            let fourth = if prim1 == 0xFF_FFFF {
                [f32::NAN; 3]
            } else {
                let j = g
                    .triangle(prim1)
                    .ok_or("a leaf's triangle is past its geometry")?;
                let k = if order & 0x20 != 0 {
                    j[0]
                } else if order & 0x80 != 0 {
                    j[1]
                } else {
                    j[2]
                };
                frame.apply(g.vertex(k).ok_or("a vertex is past its geometry")?)
            };
            let (a, b) = ((order & 3) as usize, (order >> 2 & 3) as usize);
            let c3 = (a ^ 3)
                .checked_sub(b)
                .ok_or("a vertex order is no permutation")?;
            let mut slots = [[0f32; 3], [0f32; 3], [0f32; 3], fourth];
            for (which, v) in [a, b, c3].into_iter().zip(tri) {
                *slots
                    .get_mut(
                        *SLOT_OF_ORDER
                            .get(which)
                            .ok_or("a vertex order is no permutation")?,
                    )
                    .unwrap() = v;
            }
            let at = base + 64 * i;
            for (s, v) in slots.iter().enumerate() {
                for k in 0..3 {
                    put_f32(dst, at + 12 * s + 4 * k, v[k]);
                }
            }
            put_u32(dst, at + 48, gi << 8 | flags);
            put_u32(dst, at + 52, prim0);
            put_u32(
                dst,
                at + 56,
                if prim1 == 0xFF_FFFF { INVALID } else { prim1 },
            );
            put_u32(dst, at + 60, (order & 0xF) | ((order << 4) & 0xF00));
        }
        remaining -= c;
        chunk += 1;
    }
    Ok(())
}

/// The level table at the end: (BOX32 start, count, BOX16 start, count)
/// per level, bottom-up, from `offsetToNodes`.
fn levels(src: &[u8], h: &Header) -> Result<Vec<(usize, usize, usize, usize)>, Error> {
    let end = h.total_bytes();
    let count = u32_at(get(src, end - 4, 4)?, 0) as usize;
    let table = (end - 4)
        .checked_sub(8 * count)
        .filter(|&t| t >= 64)
        .ok_or("the level table does not fit")?;
    let mut out = Vec::with_capacity(count);
    let mut prev = 0usize;
    for lv in 0..count {
        let b32 = u32_at(src, table + 8 * lv) as usize;
        let b16 = u32_at(src, table + 8 * lv + 4) as usize;
        if b32 < prev
            || b16 < b32
            || !(b32 - prev).is_multiple_of(128)
            || !(b16 - b32).is_multiple_of(64)
        {
            return Err("the level table is out of order");
        }
        out.push((prev, (b32 - prev) / 128, b32, (b16 - b32) / 64));
        prev = b16;
    }
    Ok(out)
}

fn write_box_groups(
    src: &[u8],
    dst: &mut [u8],
    h: &Header,
    start: usize,
    count: usize,
    wide: bool,
) -> Result<(), Error> {
    let (node_size, group_bytes) = if wide { (128, 1 << 13) } else { (64, 1 << 12) };
    for g in 0..count.div_ceil(GROUP) {
        let n = GROUP.min(count - g * GROUP);
        let base = h.nodes_off as usize + start + g * group_bytes;
        let words: Vec<u32> = (0..n)
            .map(|t| get(src, base + 4 * t, 4).map(|w| u32_at(w, 0)))
            .collect::<Result<_, _>>()?;
        let total: usize = words.iter().map(|w| (w >> 24) as usize).sum();
        let mut child_at = base + 4 * n;
        let mut value_at = base + 4 * (n + total);
        get(dst, base, n * node_size)?;
        for (t, &word) in words.iter().enumerate() {
            let (kids, mask) = ((word >> 24) as usize, word & 0xFF_FFFF);
            if kids > 4 {
                return Err("a node with more than four children");
            }
            let mut children = [INVALID; 4];
            for c in children.iter_mut().take(kids) {
                *c = u32_at(get(src, child_at, 4)?, 0);
                child_at += 4;
            }
            let mut comps = [0u32; 24];
            for slot in 0..4 {
                if slot < kids {
                    let p = children[slot];
                    let size = if p & 7 == BOX32 { 128 } else { 64 };
                    if ptr_offset(p) + size > dst.len() {
                        return Err("a child past the structure");
                    }
                    let b = node_bounds(dst, p);
                    for c in 0..6 {
                        comps[6 * slot + c] = if wide {
                            b[c].to_bits()
                        } else if c < 3 {
                            u32::from(half_down(b[c]))
                        } else {
                            u32::from(half_up(b[c]))
                        };
                    }
                } else {
                    for c in 0..6 {
                        comps[6 * slot + c] = match (wide, c < 3) {
                            (true, true) => f32::MAX.to_bits(),
                            (true, false) => (-f32::MAX).to_bits(),
                            (false, true) => u32::from(HALF_POS_INF),
                            (false, false) => u32::from(HALF_NEG_INF),
                        };
                    }
                }
            }
            for (bit, comp) in comps.iter_mut().enumerate() {
                if mask >> bit & 1 != 0 {
                    if wide {
                        *comp = u32_at(get(src, value_at, 4)?, 0);
                        value_at += 4;
                    } else {
                        let v = get(src, value_at, 2)?;
                        *comp = u32::from(u16::from_le_bytes([v[0], v[1]]));
                        value_at += 2;
                    }
                }
            }
            let at = base + t * node_size;
            for (s, c) in children.iter().enumerate() {
                put_u32(dst, at + 4 * s, *c);
            }
            if wide {
                for (i, c) in comps.iter().enumerate() {
                    put_u32(dst, at + 16 + 4 * i, *c);
                }
                for i in 0..4 {
                    put_u32(dst, at + 112 + 4 * i, 0);
                }
            } else {
                for (i, c) in comps.iter().enumerate() {
                    dst[at + 16 + 2 * i..at + 18 + 2 * i]
                        .copy_from_slice(&(*c as u16).to_le_bytes());
                }
            }
            let me = ptr(at, if wide { BOX32 } else { BOX16 });
            for &child in &children {
                if child == INVALID {
                    continue;
                }
                if ((child & 6) == 4 || ((child & 7) == TRI0 && h.flags & FLAG_UPDATABLE != 0))
                    && let Some(e) = stored_parent_entry(h, ptr_offset(child), dst.len())
                {
                    put_u32(dst, e, me);
                }
            }
        }
    }
    Ok(())
}

/// The runtime structure for the dehydrated one in `src` (from its header
/// on, `total_bytes` long), with one mesh per geometry index.
pub fn rehydrate(src: &[u8], meshes: &[&dyn Mesh]) -> Result<Vec<u8>, Error> {
    let h = Header::read(src).ok_or("no header")?;
    if h.flags & FLAG_DEHYDRATED == 0 {
        return Err("not dehydrated");
    }
    let total = h.total_bytes();
    let src = src.get(..total).ok_or("the structure ends early")?;
    let mut dst = vec![0u8; total];
    let kept = kept_header_bytes(&h);
    dst[..kept.min(total)].copy_from_slice(get(src, 0, kept.min(total))?);
    put_u32(&mut dst, 0, h.flags & !FLAG_DEHYDRATED);
    if let Some(e) = stored_parent_entry(&h, ptr_offset(h.root), total) {
        put_u32(&mut dst, e, INVALID);
    }
    write_leaves(src, &mut dst, &h, meshes)?;
    if matches!(h.root & 7, BOX16 | BOX32) {
        for (b32, n32, b16, n16) in levels(src, &h)? {
            write_box_groups(src, &mut dst, &h, b32, n32, true)?;
            write_box_groups(src, &mut dst, &h, b16, n16, false)?;
        }
    }
    Ok(dst)
}

// ---- checks --------------------------------------------------------------------

/// Problems of a runtime structure (none: valid): its size, every element
/// reached once from the root, child boxes holding their contents, the
/// parent entries it stores.
pub fn validate_runtime(b: &[u8]) -> Vec<String> {
    let mut errs = Vec::new();
    let Some(h) = Header::read(b) else {
        return vec!["no header".into()];
    };
    if h.total_bytes() != b.len() {
        errs.push(format!(
            "size {} but the header says {}",
            b.len(),
            h.total_bytes()
        ));
    }
    let mut seen = std::collections::HashSet::new();
    let mut leaves = 0;
    let mut stack = vec![(h.root, None::<Aabb>, None::<u32>)];
    while let Some((p, bx, parent)) = stack.pop() {
        if p == INVALID {
            continue;
        }
        if !seen.insert(p) {
            errs.push(format!("{p:#x} reached twice"));
            continue;
        }
        let at = ptr_offset(p);
        let size = if matches!(p & 7, BOX32 | INSTANCE) {
            128
        } else {
            64
        };
        if at < UNIT || at + size > b.len() {
            errs.push(format!("{p:#x} outside the structure"));
            continue;
        }
        if errs.len() > 100 {
            break;
        }
        let entry = h
            .parents_off
            .wrapping_add(4 * ((at as u32).wrapping_sub(h.elements_off) >> 6))
            as usize;
        // Leaves have parent entries in updatable structures only.
        let stored = p & 7 != TRI0 || h.flags & FLAG_UPDATABLE != 0;
        if stored
            && (64..(h.elements_off as usize).min(b.len())).contains(&entry)
            && u32_at(b, entry) != parent.unwrap_or(INVALID)
        {
            errs.push(format!("parent entry of {p:#x}: {:#x}", u32_at(b, entry)));
        }
        let inside =
            |q: [f32; 3]| bx.is_none_or(|bx| (0..3).all(|k| bx.lo[k] <= q[k] && q[k] <= bx.hi[k]));
        match p & 7 {
            TRI0 => {
                leaves += 1;
                let n = if u32_at(b, at + 48) & 0x80 != 0 { 4 } else { 3 };
                for s in 0..n {
                    let q: [f32; 3] = std::array::from_fn(|k| f32_at(b, at + 12 * s + 4 * k));
                    if q.iter().all(|c| c.is_finite()) && !inside(q) {
                        errs.push(format!("a vertex of {p:#x} outside its box"));
                    }
                }
            }
            INSTANCE => {
                leaves += 1;
                if u32_at(b, at + 116) != parent.unwrap_or(INVALID) {
                    errs.push(format!("instance {p:#x} names another parent"));
                }
            }
            BOX32 | BOX16 => {
                for s in 0..4 {
                    let c = u32_at(b, at + 4 * s);
                    let nb = node_bounds_slot(b, p, s);
                    if c != INVALID && !nb.is_empty() && !(inside(nb.lo) && inside(nb.hi)) {
                        errs.push(format!("child {s} of {p:#x} outside its parent's box"));
                    }
                    stack.push((c, Some(nb), Some(p)));
                }
            }
            k => errs.push(format!("{p:#x}: node type {k}")),
        }
    }
    if leaves != h.elements {
        errs.push(format!("{} elements but {leaves} reached", h.elements));
    }
    errs
}

fn node_bounds_slot(b: &[u8], p: u32, s: usize) -> Aabb {
    let at = ptr_offset(p);
    if p & 7 == BOX32 {
        Aabb {
            lo: std::array::from_fn(|k| f32_at(b, at + 16 + 24 * s + 4 * k)),
            hi: std::array::from_fn(|k| f32_at(b, at + 28 + 24 * s + 4 * k)),
        }
    } else {
        let h = |i: usize| {
            from_half(u16::from_le_bytes([
                b[at + 16 + 12 * s + 2 * i],
                b[at + 17 + 12 * s + 2 * i],
            ]))
        };
        Aabb {
            lo: [h(0), h(1), h(2)],
            hi: [h(3), h(4), h(5)],
        }
    }
}

#[cfg(test)]
#[path = "xdxr_tests.rs"]
mod tests;
