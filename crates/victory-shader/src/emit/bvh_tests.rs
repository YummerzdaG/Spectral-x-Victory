//! `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` lowered to DXIL
//! and run on the host GPU and WARP: box nodes (float and half bounds, the
//! child sort), triangle nodes (the slots of each node type, the returned
//! edge functions, misses, rays with a NaN), checked against hand-computed
//! geometry and a CPU model of the same rules.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const INVALID: u32 = 0xFFFF_FFFF;
/// Byte offset of the nodes in the test buffer; the ray is in front of them.
const NODES: usize = 256;

/// SMEM `op s[dst..], s[base..], offset` (soffset null).
const fn smem(op: u32, dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | op << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// VOP1 `v_mov_b32 vdst, s<src>`.
const fn v_mov_from_sgpr(vdst: u8, src: u8) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x001 << 9 | src as u32
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// MIMG `image_bvh(64)_intersect_ray v[vdata:+3], v[vaddr..], s[srsrc:+3]`
/// (r128, dmask 0xF, unorm, one address range), as the title encodes it.
const fn mimg_bvh(wide: bool, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    let op: u32 = if wide { 0xE7 } else { 0xE6 };
    [
        0x3C << 26 | (op & 0x7F) << 18 | 1 << 15 | 1 << 12 | 0xF << 8 | op >> 7,
        ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// A compute shader that reads `[pointer lo, pointer hi, extent, origin,
/// direction, inverse direction]` from heap slot 0 (a raw buffer that also
/// holds the nodes), runs the instruction on that slot as the BVH, and
/// stores the four words to the raw UAV in heap slot 1.
fn build(wide: bool) -> HostShader {
    let mut words = vec![0xBE81_0380u32]; // s_mov_b32 s1, 0
    words.extend(smem(0x02, 8, 0, 0)); // s_load_dwordx4 s[8:11], s[0:1], 0
    words.extend(smem(0x02, 28, 0, 32)); // s_load_dwordx4 s[28:31], s[0:1], 32
    words.extend(smem(0x0B, 16, 8, 0)); // s_buffer_load_dwordx8 s[16:23], s[8:11], 0
    words.extend(smem(0x0A, 24, 8, 32)); // s_buffer_load_dwordx4 s[24:27], s[8:11], 32
    if wide {
        for k in 0..12 {
            words.push(v_mov_from_sgpr(k, 16 + k));
        }
    } else {
        words.push(v_mov_from_sgpr(0, 16));
        for k in 1..11 {
            words.push(v_mov_from_sgpr(k, 17 + k));
        }
    }
    words.extend(mimg_bvh(wide, 12, 0, 8));
    for k in 0..4u8 {
        words.extend(buffer_store_dword(12 + k, 28, 4 * u16::from(k)));
    }
    words.push(S_ENDPGM);
    let table = |kind, offset| UsedResource {
        kind,
        stride: 0,
        root: RootType::Table,
        table_offset_dwords: offset,
        lower_bound: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
    let res = resource::track(&p, &native.layout, native.stage, None).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let st = structure::structure(&p).expect("structure");
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        target: super::Target::ANY,
        console_cf: false,
        per_lane_only: false,
        psv: None,
        linked_cols: None,
    })
    .expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        stride_table: lowered.stride_table,
        bvh_window: lowered.bvh_window,
        slot_words: lowered.slot_words,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

#[derive(Clone, Copy, Debug)]
struct Ray {
    extent: f32,
    org: [f32; 3],
    dir: [f32; 3],
}

impl Ray {
    fn new(org: [f32; 3], dir: [f32; 3]) -> Self {
        Ray {
            extent: f32::INFINITY,
            org,
            dir,
        }
    }

    fn inv(&self) -> [f32; 3] {
        self.dir.map(|c| {
            if c == 0.0 {
                f32::MAX.copysign(c)
            } else {
                1.0 / c
            }
        })
    }
}

/// A test case: the node bytes (placed at [`NODES`]), the pointer of the
/// node to test (its type in bits 2:0) and the ray.
struct Case {
    nodes: Vec<u32>,
    pointer: u64,
    ray: Ray,
}

/// Pointer of the node `unit` 64-byte units after [`NODES`], of type `kind`.
fn pointer(unit: usize, kind: u32) -> u64 {
    (((NODES / 64 + unit) as u64) << 3) | u64::from(kind)
}

fn run(wide: bool, cases: &[Case]) -> Vec<Vec<[u32; 4]>> {
    let shader = build(wide);
    let mut all = Vec::new();
    for warp in [false, true] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 device (warp {warp}); skipped");
            continue;
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
        let mut outs = Vec::new();
        for case in cases {
            let mut data = vec![0u32; NODES / 4];
            let inv = case.ray.inv();
            let ray = [
                case.pointer as u32,
                (case.pointer >> 32) as u32,
                case.ray.extent.to_bits(),
                case.ray.org[0].to_bits(),
                case.ray.org[1].to_bits(),
                case.ray.org[2].to_bits(),
                case.ray.dir[0].to_bits(),
                case.ray.dir[1].to_bits(),
                case.ray.dir[2].to_bits(),
                inv[0].to_bits(),
                inv[1].to_bits(),
                inv[2].to_bits(),
            ];
            data[..12].copy_from_slice(&ray);
            data.extend(&case.nodes);
            data.resize(data.len() + 32, 0);
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(
                            0,
                            Root::Constants(vec![0; shader.user_data_dwords() as usize]),
                        )],
                        views: &[
                            View::Buffer {
                                data: &data,
                                stride: Stride::Raw,
                            },
                            View::RawUav(4),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .expect("dispatch");
            outs.push(out[0][..4].try_into().unwrap());
        }
        all.push(outs);
    }
    assert!(
        !all.is_empty(),
        "neither hardware nor WARP SM 6.6 device available"
    );
    all
}

/// A float box node: `children` and their `(min, max)` bounds.
fn box32(children: [u32; 4], bounds: [([f32; 3], [f32; 3]); 4]) -> Vec<u32> {
    let mut n = children.to_vec();
    for (lo, hi) in bounds {
        n.extend(lo.iter().chain(&hi).map(|f| f.to_bits()));
    }
    n.resize(32, 0);
    n
}

/// A half-float box node (bounds exact in f16).
fn box16(children: [u32; 4], bounds: [([f32; 3], [f32; 3]); 4]) -> Vec<u32> {
    let mut n = children.to_vec();
    for (lo, hi) in bounds {
        let h = [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]].map(f32_to_f16);
        for k in 0..3 {
            n.push(u32::from(h[2 * k]) | u32::from(h[2 * k + 1]) << 16);
        }
    }
    n.resize(16, 0);
    n
}

/// An exact f16 of a small integer or simple fraction (tests only).
fn f32_to_f16(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    if f == 0.0 {
        return sign;
    }
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    assert!(
        (1..31).contains(&exp) && b & 0x1FFF == 0,
        "{f} is not an exact half"
    );
    sign | (exp as u16) << 10 | ((b >> 13) & 0x3FF) as u16
}

/// A triangle node: vertex slots 0..4 and the barycentric selector dword.
fn leaf(slots: [[f32; 3]; 5], ids: u32) -> Vec<u32> {
    let mut n: Vec<u32> = slots.iter().flatten().map(|f| f.to_bits()).collect();
    n.truncate(15);
    n.push(ids);
    n
}

fn far_box() -> ([f32; 3], [f32; 3]) {
    ([100.0, 100.0, 100.0], [101.0, 101.0, 101.0])
}

fn unit_box(x: f32) -> ([f32; 3], [f32; 3]) {
    ([x, -1.0, -1.0], [x + 1.0, 1.0, 1.0])
}

#[test]
fn box_nodes_return_hit_children_nearest_first() {
    let ray = Ray::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let kids = [0x11, 0x22, 0x33, 0x44];
    // Children at x = 8, (miss), 2, 5: the hits sorted 2, 5, 8, then the miss.
    let bounds = [unit_box(8.0), far_box(), unit_box(2.0), unit_box(5.0)];
    let mut short = ray;
    short.extent = 6.0;
    let cases = [
        Case {
            nodes: box32(kids, bounds),
            pointer: pointer(0, 5),
            ray,
        },
        Case {
            nodes: box16(kids, bounds),
            pointer: pointer(0, 4),
            ray,
        },
        // The extent cuts the child at 8 (entered at 8 > 6).
        Case {
            nodes: box32(kids, bounds),
            pointer: pointer(0, 5),
            ray: short,
        },
        // A ray starting inside the child at 2 enters it at 0.
        Case {
            nodes: box32(kids, bounds),
            pointer: pointer(0, 5),
            ray: Ray::new([2.5, 0.0, 0.0], [1.0, 0.0, 0.0]),
        },
        // Pointing away: nothing ahead.
        Case {
            nodes: box32(kids, bounds),
            pointer: pointer(0, 5),
            ray: Ray::new([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
        },
        // An empty child (min > max) never hits.
        Case {
            nodes: box32(
                kids,
                [
                    ([9.0, 1.0, 1.0], [3.0, -1.0, -1.0]),
                    far_box(),
                    far_box(),
                    unit_box(4.0),
                ],
            ),
            pointer: pointer(0, 5),
            ray,
        },
        // Node types 6 and 7 are the title's own: four invalid pointers.
        Case {
            nodes: box32(kids, bounds),
            pointer: pointer(0, 6),
            ray,
        },
    ];
    let want = [
        [0x33, 0x44, 0x11, INVALID],
        [0x33, 0x44, 0x11, INVALID],
        [0x33, 0x44, INVALID, INVALID],
        [0x33, 0x44, 0x11, INVALID],
        [INVALID; 4],
        [0x44, INVALID, INVALID, INVALID],
        [INVALID; 4],
    ];
    for (backend, outs) in run(false, &cases).iter().enumerate() {
        for (k, (got, want)) in outs.iter().zip(&want).enumerate() {
            assert_eq!(got, want, "backend {backend} case {k}: {got:x?}");
        }
    }
}

/// `t` and the two returned barycentrics of the words, or None on a miss.
fn decode(w: [u32; 4]) -> Option<(f32, f32, f32)> {
    let [t, det, i, j] = w.map(f32::from_bits);
    let t = t / det;
    t.is_finite().then(|| (t, i / det, j / det))
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * (1.0 + b.abs())
}

#[test]
fn triangle_nodes_return_distance_and_barycentrics() {
    // A triangle in the plane x = 4: slot 0 (4, 0, 0), slot 1 (4, 2, 0),
    // slot 2 (4, 0, 2); slot 3 (4, 2, 2) makes TRI1 the square's other half.
    let slots = [
        [4.0, 0.0, 0.0],
        [4.0, 2.0, 0.0],
        [4.0, 0.0, 2.0],
        [4.0, 2.0, 2.0],
        [0.0; 3],
    ];
    // Selectors: TRI0 byte 0x09 (V, W); TRI1 byte 0x06 (W, V).
    let ids = 0x09 | 0x06 << 8;
    let x = |org: [f32; 3]| Ray::new(org, [1.0, 0.0, 0.0]);
    let cases = [
        // TRI0 at (y, z) = (0.5, 0.25): weights U 0.625, V 0.25, W 0.125
        // (V weighs slot 1, the y vertex; W slot 2, the z vertex).
        Case {
            nodes: leaf(slots, ids),
            pointer: pointer(0, 0),
            ray: x([1.0, 0.5, 0.25]),
        },
        // The same ray from the other side: a back face still hits.
        Case {
            nodes: leaf(slots, ids),
            pointer: pointer(0, 0),
            ray: Ray::new([7.0, 0.5, 0.25], [-1.0, 0.0, 0.0]),
        },
        // Outside TRI0 (y + z > 2), inside TRI1 (slots 1, 3, 2).
        Case {
            nodes: leaf(slots, ids),
            pointer: pointer(0, 0),
            ray: x([1.0, 1.5, 1.5]),
        },
        Case {
            nodes: leaf(slots, ids),
            pointer: pointer(0, 1),
            ray: x([1.0, 1.5, 1.5]),
        },
        // Behind the origin: a miss.
        Case {
            nodes: leaf(slots, ids),
            pointer: pointer(0, 0),
            ray: x([5.0, 0.5, 0.25]),
        },
        // A NaN in the ray: (inf, 1, 0, 0).
        Case {
            nodes: leaf(slots, ids),
            pointer: pointer(0, 0),
            ray: Ray::new([1.0, f32::NAN, 0.25], [1.0, 0.0, 0.0]),
        },
    ];
    for (backend, outs) in run(false, &cases).iter().enumerate() {
        let hit = |k: usize| {
            decode(outs[k])
                .unwrap_or_else(|| panic!("backend {backend} case {k}: miss {:x?}", outs[k]))
        };
        let (t, i, j) = hit(0);
        assert!(
            close(t, 3.0) && close(i, 0.25) && close(j, 0.125),
            "front: {t} {i} {j}"
        );
        let (t, i, j) = hit(1);
        assert!(
            close(t, 3.0) && close(i, 0.25) && close(j, 0.125),
            "back: {t} {i} {j}"
        );
        assert_eq!(decode(outs[2]), None, "outside TRI0: {:x?}", outs[2]);
        // TRI1 reads slots (1, 3, 2): at (1.5, 1.5) the weights are 0.25
        // (slot 1), 0.5 (slot 3), 0.25 (slot 2); W then V comes back.
        let (t, i, j) = hit(3);
        assert!(
            close(t, 3.0) && close(i, 0.25) && close(j, 0.5),
            "TRI1: {t} {i} {j}"
        );
        assert_eq!(decode(outs[4]), None, "behind: {:x?}", outs[4]);
        assert_eq!(outs[5], [0x7F80_0000, 0x3F80_0000, 0, 0], "NaN ray");
    }
}

#[test]
fn the_64_bit_form_reads_the_same_node_and_far_pointers_read_nothing() {
    let ray = Ray::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let kids = [0x11, 0x22, 0x33, 0x44];
    let bounds = [unit_box(8.0), far_box(), unit_box(2.0), unit_box(5.0)];
    let cases = [
        Case {
            nodes: box32(kids, bounds),
            pointer: pointer(0, 5),
            ray,
        },
        // A high dword: past the view, a box of zero bounds and children.
        Case {
            nodes: box32(kids, bounds),
            pointer: pointer(0, 5) | 1 << 32,
            ray,
        },
    ];
    for outs in run(true, &cases) {
        assert_eq!(outs[0], [0x33, 0x44, 0x11, INVALID]);
        assert_ne!(
            outs[1][..3],
            [0x33, 0x44, 0x11],
            "a far pointer read the node"
        );
    }
}

/// A CPU model of the triangle test (same rules), for random rays.
fn model_triangle(v: [[f32; 3]; 3], ray: Ray) -> Option<(f32, f32, f32)> {
    let ad = ray.dir.map(f32::abs);
    let (mut kx, mut ky, kz) = if ad[0] >= ad[1] {
        if ad[0] >= ad[2] { (1, 2, 0) } else { (0, 1, 2) }
    } else if ad[1] >= ad[2] {
        (2, 0, 1)
    } else {
        (0, 1, 2)
    };
    if ray.dir[kz] < 0.0 {
        std::mem::swap(&mut kx, &mut ky);
    }
    let (sz, adz) = (ray.dir[kz].signum(), ray.dir[kz].abs());
    let (sx, sy) = (sz * ray.dir[kx], sz * ray.dir[ky]);
    let p = v.map(|q| {
        let r = [0, 1, 2].map(|n| q[n] - ray.org[n]);
        [r[kx] * adz - sx * r[kz], r[ky] * adz - sy * r[kz], r[kz]]
    });
    let u = p[2][0] * p[1][1] - p[2][1] * p[1][0];
    let vv = p[0][0] * p[2][1] - p[0][1] * p[2][0];
    let w = p[1][0] * p[0][1] - p[1][1] * p[0][0];
    let det = u + vv + w;
    let t = sz * (u * p[0][2] + vv * p[1][2] + w * p[2][2]);
    let same = |e: f32| e * det.signum() > 0.0;
    (det != 0.0 && same(u) && same(vv) && same(w) && t * det.signum() >= 0.0)
        .then(|| (t / (adz * det), vv / det, w / det))
}

#[test]
fn random_triangles_match_the_cpu_model() {
    let mut seed = 0x1234_5678u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    let mut cases = Vec::new();
    let mut tris = Vec::new();
    for _ in 0..48 {
        let v = [0; 3].map(|_| [rnd() * 4.0, rnd() * 4.0, rnd() * 4.0 + 6.0]);
        let ray = Ray::new(
            [rnd(), rnd(), rnd() - 2.0],
            [rnd() * 0.5, rnd() * 0.5, 1.0 + rnd() * 0.2],
        );
        let mut slots = [[0.0; 3]; 5];
        slots[..3].copy_from_slice(&v);
        cases.push(Case {
            nodes: leaf(slots, 0x09),
            pointer: pointer(0, 0),
            ray,
        });
        tris.push((v, ray));
    }
    let mut hits = 0;
    for outs in run(false, &cases) {
        for (k, (out, (v, ray))) in outs.iter().zip(&tris).enumerate() {
            let got = decode(*out);
            let want = model_triangle(*v, *ray);
            match (got, want) {
                (Some(g), Some(w)) => {
                    hits += 1;
                    assert!(
                        close(g.0, w.0) && close(g.1, w.1) && close(g.2, w.2),
                        "case {k}: {g:?} vs {w:?}"
                    );
                }
                (None, None) => {}
                // A ray within rounding of an edge may fall either way.
                (g, w) => {
                    let near = w.or(g).is_some_and(|(_, i, j)| {
                        i.abs() < 1e-4 || j.abs() < 1e-4 || (1.0 - i - j).abs() < 1e-4
                    });
                    assert!(near, "case {k}: {g:?} vs {w:?}");
                }
            }
        }
    }
    assert!(hits > 8, "too few hits to mean anything: {hits}");
}

/// VOP1 `v_mov_b32 vdst, <literal>`.
fn v_mov_literal(vdst: u8, value: u32) -> [u32; 2] {
    [0x7E00_0000 | (vdst as u32) << 17 | 0x001 << 9 | 255, value]
}

/// GLOBAL `global_load_dword vdst, v[addr:addr+1], off offset:off`.
const fn global_load_dword(vdst: u8, addr: u8, off: u16) -> [u32; 2] {
    [
        0x37 << 26 | 0x0C << 18 | 2 << 14 | (off as u32 & 0xFFF),
        (vdst as u32) << 24 | 0x7D << 16 | addr as u32,
    ]
}

/// SOP2 `op sdst, src0, src1` (255: a literal follows).
const fn sop2(op: u32, sdst: u8, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | op << 23 | (sdst as u32) << 16 | src1 << 8 | src0
}

/// Region A of the test window.
const A: u64 = 0x7_0000_1000;
/// Region B: a build-pool address, as in the title.
const B: u64 = 0xD5_0000_0000;

/// A compute shader that reads the BVH window the ways the title ray-tracing
/// programs do: `s_load_dword` at `s[0:1] + 0x200` and at `s[2:3] + 4`,
/// `global_load_dword` at `v[0:1] + 0x204` (v = s[0:1]), and one BVH step on
/// a descriptor built around `s[0:1] >> 8`, and `s_load_dword` at `+0x44` of
/// the address an acceleration-structure SRV in table slot 5 names (its
/// dwords read only as numbers). The three words, the four of the step and
/// that word go to the UAV in heap slot 1.
fn build_window() -> HostShader {
    let mut words = vec![0xBE85_0380u32]; // s_mov_b32 s5, 0
    words.extend(smem(0x02, 28, 4, 32)); // s_load_dwordx4 s[28:31], s[4:5], 32 (the UAV)
    words.extend(smem(0x00, 6, 0, 0x200)); // s_load_dword s6, s[0:1], 0x200
    words.extend(smem(0x00, 7, 2, 4)); // s_load_dword s7, s[2:3], 4
    words.extend(smem(0x02, 12, 4, 0xA0)); // s_load_dwordx4 s[12:15], s[4:5], 0xa0 (slot 5)
    words.extend(smem(0x00, 16, 12, 0x44)); // s_load_dword s16, s[12:13], 0x44
    words.push(v_mov_from_sgpr(20, 16));
    words.push(v_mov_from_sgpr(0, 0));
    words.push(v_mov_from_sgpr(1, 1));
    words.extend(global_load_dword(2, 0, 0x204));
    words.push(v_mov_from_sgpr(3, 6));
    words.push(v_mov_from_sgpr(4, 7));
    // The BVH descriptor: s8 = the address >> 8, s9 its top byte with box
    // sorting, s10 = -1, s11 = 0x890003ff (as at every the title site).
    words.push(sop2(0x21, 8, 0, 0x88)); // s_lshr_b64 s[8:9], s[0:1], 8
    words.extend([sop2(0x10, 9, 9, 255), 0x8000_0000]); // s_or_b32 s9, s9, 0x80000000
    words.push(0xBE8A_03C1); // s_mov_b32 s10, -1
    words.extend([0xBE8B_03FF, 0x8900_03FF]); // s_mov_b32 s11, 0x890003ff
    // The ray: the box node at the start of the BVH, from the origin along +x.
    let inv_max = f32::MAX.to_bits();
    let one = 1.0f32.to_bits();
    let ray = [5, 0x7F80_0000, 0, 0, 0, one, 0, 0, one, inv_max, inv_max];
    for (k, r) in ray.iter().enumerate() {
        words.extend(v_mov_literal(5 + k as u8, *r));
    }
    words.extend(mimg_bvh(false, 16, 5, 8));
    for (k, v) in [3u8, 4, 2, 16, 17, 18, 19, 20].iter().enumerate() {
        words.extend(buffer_store_dword(*v, 28, 4 * k as u16));
    }
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 24,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            stride: 0,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        target: super::Target::ANY,
        console_cf: false,
        per_lane_only: false,
        psv: None,
        linked_cols: None,
    })
    .expect("lower");
    assert!(lowered.bvh_window, "the program reads the BVH window");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        stride_table: lowered.stride_table,
        bvh_window: lowered.bvh_window,
        slot_words: lowered.slot_words,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

#[test]
fn raw_addresses_read_through_the_bvh_window() {
    let shader = build_window();
    // The arena (heap slot 2): region A at 0, region B at 4 KiB.
    // Region A (4 KiB): the box node of the first test at
    // +0x100 (the BVH), 0xA11CE at +0x300 and 0xB0B at +0x304.
    let mut a = vec![0u32; 1024];
    let node = box32(
        [0x11, 0x22, 0x33, 0x44],
        [unit_box(8.0), far_box(), unit_box(2.0), unit_box(5.0)],
    );
    a[0x100 / 4..0x100 / 4 + node.len()].copy_from_slice(&node);
    a[0x300 / 4] = 0xA11CE;
    a[0x304 / 4] = 0xB0B;
    // Region B (256 bytes): 0xBEEF at +0x44.
    let mut b = vec![0u32; 64];
    b[0x44 / 4] = 0xBEEF;
    let mut arena = a.clone();
    arena.extend(&b);
    // Count and the arena's slot, then the sentinel (address 0, 0 bytes),
    // then entries.
    let mut window = vec![3u32, 2, 0, 0, 0, 0, 0, 0];
    for (start, bytes, at) in [(A, 4096u32, 0u32), (B, 256, 4096)] {
        window.extend([start as u32, (start >> 32) as u32, bytes, at]);
    }
    // Acceleration-structure addresses: 8 slots, slot 5 names region B.
    let mut addresses = vec![8u32, 0];
    addresses.extend([0u32; 16]);
    addresses[2 + 2 * 5] = B as u32;
    addresses[3 + 2 * 5] = (B >> 32) as u32;
    let sentinel = [0u32; 4];
    let base = A + 0x100;
    let miss_b = [0xA11CE, 0, 0xB0B, 0x33, 0x44, 0x11, INVALID, 0xBEEF];
    // (s[0:1], s[2:3]) and the seven words expected: B hit; B past its 256
    // bytes; an address in no region; the right low half of B under another
    // high half.
    let cases = [
        (
            base,
            B + 0x40,
            [0xA11CE, 0xBEEF, 0xB0B, 0x33, 0x44, 0x11, INVALID, 0xBEEF],
        ),
        (base, B + 0x100, miss_b),
        (base, 0x9_0000_0040, miss_b),
        (base, B + 0x1_0000_0040, miss_b),
    ];
    let mut ran = 0;
    for warp in [false, true] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 device (warp {warp}); skipped");
            continue;
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
        for (k, (s01, s23, want)) in cases.iter().enumerate() {
            let regs = [
                *s01 as u32,
                (*s01 >> 32) as u32,
                *s23 as u32,
                (*s23 >> 32) as u32,
            ];
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => regs[u.dword as usize],
                    (RootType::Table, 1) => 0,
                    other => panic!("unexpected user data {other:?}"),
                };
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(ud)),
                            (
                                1,
                                Root::View {
                                    srv: true,
                                    data: window.clone(),
                                },
                            ),
                            (
                                2,
                                Root::View {
                                    srv: true,
                                    data: addresses.clone(),
                                },
                            ),
                        ],
                        views: &[
                            View::Buffer {
                                data: &sentinel,
                                stride: Stride::Raw,
                            },
                            View::RawUav(8),
                            View::Buffer {
                                data: &arena,
                                stride: Stride::Raw,
                            },
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch: {e}; debug layer: {:#?}", host.messages()));
            assert_eq!(
                out[0][..8],
                want[..],
                "warp {warp} case {k}: {:x?}",
                &out[0][..8]
            );
        }
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
}
