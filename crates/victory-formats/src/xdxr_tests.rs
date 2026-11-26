use super::*;

/// xorshift64*: deterministic test data without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
    }
}

/// Small triangles scattered in a box of half size `spread`.
fn scatter(rng: &mut Rng, n: usize, spread: f32, geometry: u32) -> Vec<Triangle> {
    (0..n)
        .map(|i| {
            let c: [f32; 3] = std::array::from_fn(|_| rng.f(-spread, spread));
            Triangle {
                v: std::array::from_fn(|_| std::array::from_fn(|k| c[k] + rng.f(-0.7, 0.7))),
                geometry,
                flags: 1,
                primitive: i as u32,
            }
        })
        .collect()
}

/// Möller-Trumbore in f64, both windings: t in (0, tmax].
fn hit(v: [[f64; 3]; 3], o: [f64; 3], d: [f64; 3], tmax: f64) -> Option<f64> {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if v.iter().flatten().any(|c| !c.is_finite()) {
        return None;
    }
    let (e1, e2) = (sub(v[1], v[0]), sub(v[2], v[0]));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-18 {
        return None;
    }
    let s = sub(o, v[0]);
    let u = dot(s, p) / det;
    let q = cross(s, e1);
    let w = dot(d, q) / det;
    let t = dot(e2, q) / det;
    (u >= 0.0 && w >= 0.0 && u + w <= 1.0 && t > 0.0 && t <= tmax).then_some(t)
}

fn wide(p: [f32; 3]) -> [f64; 3] {
    p.map(f64::from)
}

/// Title memory for the model: structures placed at addresses.
#[derive(Default)]
struct Mem {
    regions: Vec<(u64, Vec<u8>)>,
}

impl Mem {
    fn at(&self, va: u64) -> &[u8] {
        let (base, b) = self
            .regions
            .iter()
            .find(|(base, b)| *base <= va && va < base + b.len() as u64)
            .expect("an address outside every structure");
        &b[(va - base) as usize..]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit {
    t: f64,
    instance: Option<u32>,
    geometry: u32,
    primitive: u32,
}

fn box_enter(lo: [f32; 3], hi: [f32; 3], o: [f64; 3], d: [f64; 3], tmax: f64) -> bool {
    let (mut near, mut far) = (0f64, tmax);
    for k in 0..3 {
        let (l, h) = (f64::from(lo[k]), f64::from(hi[k]));
        if l > h {
            return false;
        }
        if d[k] == 0.0 {
            if o[k] < l || o[k] > h {
                return false;
            }
            continue;
        }
        let (a, b) = ((l - o[k]) / d[k], (h - o[k]) / d[k]);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    // A little slack: the f32 boxes and the f64 rays round differently.
    near <= far * (1.0 + 1e-6) + 1e-9
}

/// The traversal a translated title program does, as a model: the console
/// records as stored, closest hit.
fn trace_blas(
    mem: &Mem,
    va: u64,
    o: [f64; 3],
    d: [f64; 3],
    best: &mut Option<Hit>,
    inst: Option<u32>,
) {
    let b = mem.at(va);
    let mut stack = vec![u32_at(b, 48)];
    while let Some(p) = stack.pop() {
        if p == INVALID {
            continue;
        }
        let at = ptr_offset(p);
        let tmax = best.map_or(f64::INFINITY, |h| h.t);
        match p & 7 {
            TRI0 | TRI1 => {
                let vert = |s: usize| -> [f64; 3] {
                    std::array::from_fn(|k| f64::from(f32_at(b, at + 12 * s + 4 * k)))
                };
                let mut tests = vec![(p & 7, [0, 1, 2])];
                if p & 7 == TRI0 && u32_at(b, at + 48) & 0x80 != 0 {
                    tests.push((TRI1, [1, 3, 2]));
                }
                for (kind, slots) in tests {
                    let tmax = best.map_or(f64::INFINITY, |h| h.t);
                    if let Some(t) = hit(slots.map(vert), o, d, tmax) {
                        *best = Some(Hit {
                            t,
                            instance: inst,
                            geometry: u32_at(b, at + 48) >> 8,
                            primitive: u32_at(b, at + if kind == TRI0 { 52 } else { 56 }),
                        });
                    }
                }
            }
            BOX32 | BOX16 => {
                for s in 0..4 {
                    let c = u32_at(b, at + 4 * s);
                    if c == INVALID {
                        continue;
                    }
                    let (lo, hi) = if p & 7 == BOX32 {
                        (
                            std::array::from_fn(|k| f32_at(b, at + 16 + 24 * s + 4 * k)),
                            std::array::from_fn(|k| f32_at(b, at + 28 + 24 * s + 4 * k)),
                        )
                    } else {
                        let h = |i: usize| {
                            from_half(u16::from_le_bytes([
                                b[at + 16 + 12 * s + 2 * i],
                                b[at + 17 + 12 * s + 2 * i],
                            ]))
                            .clamp(-f32::MAX, f32::MAX)
                        };
                        ([h(0), h(1), h(2)], [h(3), h(4), h(5)])
                    };
                    if box_enter(lo, hi, o, d, tmax) {
                        stack.push(c);
                    }
                }
            }
            k => panic!("node type {k} in a bottom level"),
        }
    }
}

fn trace(mem: &Mem, va: u64, o: [f64; 3], d: [f64; 3]) -> Option<Hit> {
    let b = mem.at(va);
    let mut best = None;
    if u32_at(b, 0) & FLAG_BOTTOM_LEVEL != 0 {
        trace_blas(mem, va, o, d, &mut best, None);
        return best;
    }
    let mut stack = vec![u32_at(b, 48)];
    while let Some(p) = stack.pop() {
        if p == INVALID {
            continue;
        }
        let at = ptr_offset(p);
        match p & 7 {
            INSTANCE => {
                if u32_at(b, at + 48) >> 24 == 0 {
                    continue;
                }
                let blas = u64::from(u32_at(b, at + 60)) << 8;
                assert_eq!(
                    u32_at(b, at + 56) & 0x3FFF_FFFF,
                    u32_at(mem.at(blas), 48),
                    "the record's root is the structure's"
                );
                let w = |i: usize| f64::from(f32_at(b, at + 64 + 4 * i));
                let lo: [f64; 3] = std::array::from_fn(|r| {
                    w(3 + 3 * r) * o[0] + w(4 + 3 * r) * o[1] + w(5 + 3 * r) * o[2] + w(r)
                });
                let ld: [f64; 3] = std::array::from_fn(|r| {
                    w(3 + 3 * r) * d[0] + w(4 + 3 * r) * d[1] + w(5 + 3 * r) * d[2]
                });
                trace_blas(mem, blas, lo, ld, &mut best, Some(u32_at(b, at + 112)));
            }
            BOX32 => {
                let tmax = best.map_or(f64::INFINITY, |h: Hit| h.t);
                for s in 0..4 {
                    let c = u32_at(b, at + 4 * s);
                    let lo = std::array::from_fn(|k| f32_at(b, at + 16 + 24 * s + 4 * k));
                    let hi = std::array::from_fn(|k| f32_at(b, at + 28 + 24 * s + 4 * k));
                    if c != INVALID && box_enter(lo, hi, o, d, tmax) {
                        stack.push(c);
                    }
                }
            }
            k => panic!("node type {k} in a top level"),
        }
    }
    best
}

/// Closest hit over every triangle, each instance placing its triangles.
fn brute(scene: &[(Option<[f32; 12]>, &[Triangle])], o: [f64; 3], d: [f64; 3]) -> Option<Hit> {
    let mut best: Option<Hit> = None;
    for (i, (m, tris)) in scene.iter().enumerate() {
        for t in tris.iter() {
            let v = t.v.map(|p| match m {
                None => wide(p),
                Some(m) => std::array::from_fn(|r| {
                    (0..3)
                        .map(|k| f64::from(m[4 * r + k]) * f64::from(p[k]))
                        .sum::<f64>()
                        + f64::from(m[4 * r + 3])
                }),
            });
            if let Some(tt) = hit(v, o, d, best.map_or(f64::INFINITY, |h| h.t)) {
                best = Some(Hit {
                    t: tt,
                    instance: m.map(|_| i as u32),
                    geometry: t.geometry,
                    primitive: t.primitive,
                });
            }
        }
    }
    best
}

/// Rays from around the scene through it: how many differ from brute
/// force, and how many hit.
fn compare(
    mem: &Mem,
    va: u64,
    scene: &[(Option<[f32; 12]>, &[Triangle])],
    rays: usize,
    seed: u64,
) -> (usize, usize) {
    let mut rng = Rng(seed);
    let (mut bad, mut hits) = (0, 0);
    for _ in 0..rays {
        let o: [f64; 3] = std::array::from_fn(|_| f64::from(rng.f(-14.0, 14.0)));
        let target: [f64; 3] = std::array::from_fn(|_| f64::from(rng.f(-5.0, 5.0)));
        let d = std::array::from_fn(|k| target[k] - o[k]);
        let (got, want) = (trace(mem, va, o, d), brute(scene, o, d));
        hits += usize::from(want.is_some());
        let same = match (got, want) {
            (None, None) => true,
            (Some(g), Some(w)) => {
                ((g.t - w.t).abs() <= 1e-4 * w.t.max(1.0))
                    && (g.instance, g.geometry, g.primitive)
                        == (w.instance, w.geometry, w.primitive)
            }
            _ => false,
        };
        bad += usize::from(!same);
    }
    (bad, hits)
}

const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

#[test]
fn a_bottom_level_traces_like_brute_force_and_its_size_is_known_from_the_count() {
    let mut rng = Rng(7);
    for n in [0usize, 1, 2, 3, 4, 5, 9, 17, 64, 333] {
        let tris = scatter(&mut rng, n, 4.0, 3);
        let b = build_blas(&tris).unwrap();
        assert_eq!(
            b.len(),
            Layout::new(n, false).unwrap().size,
            "{n} triangles"
        );
        assert_eq!(validate_runtime(&b), Vec::<String>::new(), "{n} triangles");
        let mut mem = Mem::default();
        mem.regions.push((0x10_0000, b));
        let (bad, hits) = compare(&mem, 0x10_0000, &[(None, &tris)], 300, n as u64 + 1);
        assert_eq!(bad, 0, "{n} triangles: rays that differ");
        if n >= 64 {
            assert!(hits >= 10, "{n} triangles: only {hits} hits");
        }
    }
}

#[test]
fn the_layout_fits_what_the_console_builder_asks_for() {
    // Prebuild sizes of XboxBvhBuilder.dll for the title's builds (run rt1).
    for (count, top, console) in [
        (12usize, false, 3072usize),
        (2, false, 1024),
        (152, false, 31744),
        (12348, false, 2_520_064),
        (34398, false, 7_017_472),
        (64, true, 18432),
        (256, true, 70656),
        (3072, true, 836_608),
        (32768, true, 8_913_920),
    ] {
        let l = Layout::new(count, top).unwrap();
        assert!(
            l.size <= console,
            "{count} (top {top}): {} > {console}",
            l.size
        );
    }
}

fn instance(transform: [f32; 12], blas: u64, id: u32) -> Instance {
    Instance {
        transform,
        id_mask: 0xFF00_0000 | id,
        contribution_flags: 0,
        blas,
    }
}

fn info(mem: &Mem, va: u64) -> Option<BlasInfo> {
    BlasInfo::of(&Header::read(mem.at(va)).unwrap())
}

/// Rows of a rotation about z by `a` and a scale, moved by `t`.
fn place(a: f32, scale: f32, t: [f32; 3]) -> [f32; 12] {
    let (s, c) = a.sin_cos();
    [
        c * scale,
        -s * scale,
        0.0,
        t[0],
        s * scale,
        c * scale,
        0.0,
        t[1],
        0.0,
        0.0,
        scale,
        t[2],
    ]
}

#[test]
fn a_top_level_places_its_instances_like_brute_force() {
    let mut rng = Rng(11);
    let a = scatter(&mut rng, 120, 2.0, 0);
    let b = scatter(&mut rng, 40, 1.0, 1);
    let mut mem = Mem::default();
    mem.regions.push((0x7_0000_0000, build_blas(&a).unwrap()));
    mem.regions.push((0x7_0010_0000, build_blas(&b).unwrap()));
    let xf = [
        IDENTITY,
        place(0.7, 1.0, [5.0, 0.0, 1.0]),
        place(-2.1, 0.5, [-4.0, 3.0, -2.0]),
        place(1.3, 1.7, [0.0, -5.0, 3.0]),
    ];
    let list: Vec<(Instance, u64)> = vec![
        (instance(xf[0], 0x7_0000_0000, 1), 0x7_0000_0000),
        (instance(xf[1], 0x7_0010_0000, 2), 0x7_0010_0000),
        (instance(xf[2], 0x7_0000_0000, 3), 0x7_0000_0000),
        (instance(xf[3], 0x7_0010_0000, 4), 0x7_0010_0000),
    ];
    let with: Vec<(Instance, Option<BlasInfo>)> =
        list.iter().map(|(i, va)| (*i, info(&mem, *va))).collect();
    let tlas = build_tlas(&with).unwrap();
    assert_eq!(validate_runtime(&tlas), Vec::<String>::new());
    // The identity instance says so; the others do not.
    let flags = |k: usize| {
        let at = Header::read(&tlas).unwrap().elements_off as usize + 128 * k;
        u32_at(&tlas, at + 56) & 0xC000_0000
    };
    assert_eq!((flags(0), flags(1), flags(2)), (0x8000_0000, 0, 0));
    mem.regions.push((0xD5_0000_0000, tlas));
    let scene: Vec<(Option<[f32; 12]>, &[Triangle])> = vec![
        (Some(xf[0]), &a),
        (Some(xf[1]), &b),
        (Some(xf[2]), &a),
        (Some(xf[3]), &b),
    ];
    let (bad, hits) = compare(&mem, 0xD5_0000_0000, &scene, 400, 5);
    assert_eq!(bad, 0, "rays that differ ({hits} hit)");
    assert!(hits > 40);
}

#[test]
fn an_instance_without_a_structure_is_never_hit() {
    let mut rng = Rng(3);
    let a = scatter(&mut rng, 30, 2.0, 0);
    let mut mem = Mem::default();
    mem.regions.push((0x7_0000_0000, build_blas(&a).unwrap()));
    let tlas = build_tlas(&[
        (
            instance(IDENTITY, 0x7_0000_0000, 1),
            info(&mem, 0x7_0000_0000),
        ),
        (
            instance(place(0.0, 1.0, [6.0, 0.0, 0.0]), 0x9_0000_0000, 2),
            None,
        ),
    ])
    .unwrap();
    let at = Header::read(&tlas).unwrap().elements_off as usize + 128;
    assert_eq!(u32_at(&tlas, at + 48), 2, "mask cleared, id kept");
    mem.regions.push((0xD5_0000_0000, tlas));
    let (bad, _) = compare(&mem, 0xD5_0000_0000, &[(Some(IDENTITY), &a)], 200, 9);
    assert_eq!(bad, 0);
}

/// `tris` stored in the leaf frame `cp` (as the console's offline builder
/// stores them), the header keeping the object-space bounds.
fn framed_blas(tris: &[Triangle], cp: u32) -> Vec<u8> {
    let bounds = {
        let mut b = Aabb::EMPTY;
        for t in tris {
            b.join(&Aabb::of(&t.v));
        }
        b
    };
    let f = LeafFrame::new(cp, &bounds);
    let moved: Vec<Triangle> = tris
        .iter()
        .map(|t| Triangle {
            v: t.v.map(|p| f.apply(p)),
            ..*t
        })
        .collect();
    let mut b = build_blas(&moved).unwrap();
    let mut h = Header::read(&b).unwrap();
    h.bounds = bounds;
    h.compression = cp;
    h.write(&mut b);
    b
}

#[test]
fn a_leaf_frame_is_folded_into_the_world_to_object_record() {
    let mut rng = Rng(21);
    // Off the origin, so the frame's translation applies on every axis.
    let a: Vec<Triangle> = scatter(&mut rng, 150, 2.0, 0)
        .into_iter()
        .map(|t| Triangle {
            v: t.v.map(|p| [p[0] + 30.0, p[1] - 20.0, p[2] + 9.0]),
            ..t
        })
        .collect();
    // Turned about z, then moved back near the origin where the rays go.
    let (sn, cs) = 0.4f32.sin_cos();
    let xf = place(
        0.4,
        1.0,
        [-(cs * 30.0 + sn * 20.0), -(sn * 30.0 - cs * 20.0), -9.0],
    );
    // Scale 2^3, 2^-1, 2^2; translation; rotations 0, 5 and 42.
    for rot in [0u32, 5, 42] {
        let cp = 1 << 31 | 1 << 30 | rot << 24 | 130 | 126 << 8 | 129 << 16;
        let mut mem = Mem::default();
        mem.regions.push((0x7_0000_0000, framed_blas(&a, cp)));
        let tlas =
            build_tlas(&[(instance(xf, 0x7_0000_0000, 1), info(&mem, 0x7_0000_0000))]).unwrap();
        let at = Header::read(&tlas).unwrap().elements_off as usize;
        assert_eq!(
            u32_at(&tlas, at + 56) & 0xC000_0000,
            0x4000_0000,
            "rotation {rot}"
        );
        assert_eq!(u32_at(&tlas, at + 120), cp);
        mem.regions.push((0xD5_0000_0000, tlas));
        let (bad, hits) = compare(
            &mem,
            0xD5_0000_0000,
            &[(Some(xf), &a)],
            300,
            u64::from(rot) + 2,
        );
        assert_eq!(bad, 0, "rotation {rot}: rays that differ ({hits} hit)");
        assert!(hits > 20, "rotation {rot}");
    }
}

#[test]
fn a_translation_only_frame_keeps_the_identity_flag() {
    let b = Aabb {
        lo: [1.0, 1.0, 1.0],
        hi: [3.0, 5.0, 2.0],
    };
    let (w, flags) = world_to_object(&IDENTITY, 1 << 30 | NO_FRAME, &b);
    assert_eq!(flags, 0xC000_0000);
    assert_eq!(&w[..3], &[-2.0, -3.0, -1.5]);
    let (_, flags) = world_to_object(&IDENTITY, NO_FRAME, &b);
    assert_eq!(flags, 0x8000_0000);
    let (w, flags) = world_to_object(&place(0.0, 1.0, [4.0, 5.0, 6.0]), NO_FRAME, &b);
    assert_eq!((flags, &w[..3]), (0x8000_0000, &[-4.0f32, -5.0, -6.0][..]));
}

#[test]
fn halves_round_as_the_console_does() {
    for (x, h) in [
        (1.0f32, 0x3C00u16),
        (-2.0, 0xC000),
        (65504.0, 0x7BFF),
        (70000.0, 0x7C00),
        (0.0, 0),
    ] {
        assert_eq!(to_half(x), h, "{x}");
        assert_eq!(from_half(h).min(65504.0), x.min(65504.0));
    }
    let mut rng = Rng(5);
    for _ in 0..2000 {
        // Past the half range both directions give infinity, as on the
        // console.
        let x = rng.f(-65000.0, 65000.0);
        let (d, u) = (from_half(half_down(x)), from_half(half_up(x)));
        assert!(d <= x && x <= u, "{x}: {d} {u}");
    }
}

// ---- a synthetic dehydrated structure -----------------------------------

/// A triangle grid of `n` x `n` quads, each two triangles sharing a diagonal,
/// as one geometry with indices.
struct Grid {
    n: u32,
    vertices: Vec<[f32; 3]>,
}

impl Grid {
    fn new(n: u32, rng: &mut Rng) -> Grid {
        let vertices = (0..(n + 1) * (n + 1))
            .map(|i| {
                [
                    (i % (n + 1)) as f32 * 0.5 - 3.0,
                    (i / (n + 1)) as f32 * 0.5 - 2.0,
                    rng.f(-0.4, 0.4) + 7.0,
                ]
            })
            .collect();
        Grid { n, vertices }
    }
    fn tris(&self) -> u32 {
        2 * self.n * self.n
    }
}

impl Mesh for Grid {
    fn triangle(&self, prim: u32) -> Option<[u32; 3]> {
        (prim < self.tris()).then(|| {
            let (q, second) = (prim / 2, prim % 2 == 1);
            let (x, y) = (q % self.n, q / self.n);
            let i = y * (self.n + 1) + x;
            if second {
                [i + 1, i + self.n + 2, i + self.n + 1]
            } else {
                [i, i + 1, i + self.n + 1]
            }
        })
    }
    fn vertex(&self, i: u32) -> Option<[f32; 3]> {
        self.vertices.get(i as usize).copied()
    }
}

/// A dehydrated bottom level over `mesh` in the packed form of docs/bvh.md
/// 4a: leaves pairing each quad's two triangles (the second one's far
/// vertex), boxes by level, BOX32 and BOX16 nodes, one override.
fn dehydrate(mesh: &Grid, cp: u32) -> Vec<u8> {
    let leaves = mesh.tris() as usize / 2;
    let mut bounds = Aabb::EMPTY;
    for v in &mesh.vertices {
        bounds.add(*v);
    }
    let frame = LeafFrame::new(cp, &bounds);
    let leaf_box = |l: usize| {
        let mut b = Aabb::EMPTY;
        for p in [2 * l as u32, 2 * l as u32 + 1] {
            for i in mesh.triangle(p).unwrap() {
                b.add(frame.apply(mesh.vertex(i).unwrap()));
            }
        }
        b
    };
    let boxes: Vec<Aabb> = (0..leaves).map(leaf_box).collect();
    let tree = build_tree(&boxes);
    // Heights: a node above leaves only is level 0.
    fn height(tree: &[Node], n: usize) -> usize {
        tree[n]
            .children
            .iter()
            .map(|c| match c {
                Child::Node(m) => 1 + height(tree, *m as usize),
                Child::Element(_) => 0,
            })
            .max()
            .unwrap_or(0)
    }
    let heights: Vec<usize> = (0..tree.len()).map(|n| height(&tree, n)).collect();
    let levels = heights[0] + 1;
    // Per level: BOX32 nodes (odd indices), then BOX16 (even); the root wide.
    let wide = |n: usize| n == 0 || n % 2 == 1;
    let mut order: Vec<Vec<usize>> = vec![Vec::new(); levels];
    for lv in 0..levels {
        for pass in [true, false] {
            order[lv].extend((0..tree.len()).filter(|&n| heights[n] == lv && wide(n) == pass));
        }
    }
    let elements_bytes = (64 * leaves).next_multiple_of(128);
    let node_bytes: usize = (0..tree.len())
        .map(|n| if wide(n) { 128 } else { 64 })
        .sum();
    let table = 8 * levels + 4;
    // Parent entries of the node units only, between the header and the
    // elements (the offset negative, as on the console).
    let node_units = (node_bytes + table).div_ceil(64) + 1;
    let elements_off = (64 + 4 * node_units).next_multiple_of(128);
    let nodes_off = elements_off + elements_bytes;
    let total = (nodes_off + node_bytes + table).next_multiple_of(64);
    let mut b = vec![0u8; total];
    // Elements: one chunk, five arrays.
    let c = leaves;
    assert!(c <= LEAVES_PER_CHUNK);
    for l in 0..c {
        let base = elements_off;
        b[base + 3 * l..base + 3 * l + 3].copy_from_slice(&[0, 0, 0]);
        b[base + 3 * c + l] = 0x81;
        let p0 = 2 * l as u32;
        b[base + 4 * c + 3 * l..base + 4 * c + 3 * l + 3].copy_from_slice(&p0.to_le_bytes()[..3]);
        b[base + 7 * c + 3 * l..base + 7 * c + 3 * l + 3]
            .copy_from_slice(&(p0 + 1).to_le_bytes()[..3]);
        // Slots as given; the fourth vertex is the second triangle's j[1].
        b[base + 10 * c + l] = (ORDER_AS_GIVEN | 0x80) as u8;
    }
    // Node places.
    let mut place = vec![0usize; tree.len()];
    let mut level_ends = Vec::new();
    let mut at = 0;
    for lv in &order {
        for &n in lv.iter().filter(|&&n| wide(n)) {
            place[n] = at;
            at += 128;
        }
        let b32_end = at;
        for &n in lv.iter().filter(|&&n| !wide(n)) {
            place[n] = at;
            at += 64;
        }
        level_ends.push((b32_end, at));
    }
    let node_ptr = |n: usize| ptr(nodes_off + place[n], if wide(n) { BOX32 } else { BOX16 });
    // Groups (a level's nodes of one width are one group here: < 64).
    let mut override_done = false;
    for lv in &order {
        for w in [true, false] {
            let group: Vec<usize> = lv.iter().copied().filter(|&n| wide(n) == w).collect();
            if group.is_empty() {
                continue;
            }
            assert!(group.len() <= GROUP);
            let base = nodes_off + place[group[0]];
            let mut words = Vec::new();
            let mut kids = Vec::new();
            let mut values: Vec<u8> = Vec::new();
            for &n in &group {
                let ch: Vec<u32> = tree[n]
                    .children
                    .iter()
                    .map(|c| match *c {
                        Child::Node(m) => node_ptr(m as usize),
                        Child::Element(e) => ptr(elements_off + 64 * e as usize, TRI0),
                    })
                    .collect();
                let mut mask = 0u32;
                if !override_done && w && n != 0 {
                    // Loosen min.x of slot 0 by one unit.
                    mask = 1;
                    override_done = true;
                    let lo = match tree[n].children[0] {
                        Child::Node(m) => tree[m as usize].bounds.lo[0],
                        Child::Element(e) => boxes[e as usize].lo[0],
                    };
                    values.extend((lo - 1.0).to_le_bytes());
                }
                words.push((ch.len() as u32) << 24 | mask);
                kids.extend(ch);
            }
            let mut packed = Vec::new();
            for x in words.iter().chain(&kids) {
                packed.extend(x.to_le_bytes());
            }
            packed.extend(values);
            b[base..base + packed.len()].copy_from_slice(&packed);
        }
    }
    let table_at = total - 4 - 8 * levels;
    for (lv, (e32, e16)) in level_ends.iter().enumerate() {
        put_u32(&mut b, table_at + 8 * lv, *e32 as u32);
        put_u32(&mut b, table_at + 8 * lv + 4, *e16 as u32);
    }
    put_u32(&mut b, total - 4, levels as u32);
    let elements_units = (nodes_off - elements_off) / 64;
    Header {
        flags: 0x8102_0006,
        units: (total / 64 - 1) as u32,
        elements: leaves as u32,
        bounds,
        nodes_off: nodes_off as u32,
        prim_remap: 0,
        root: node_ptr(0),
        elements_off: elements_off as u32,
        parents_off: (64 - 4 * elements_units as i64) as i32 as u32,
        compression: cp,
    }
    .write(&mut b);
    b
}

#[test]
fn a_dehydrated_structure_rehydrates_into_one_that_traces_like_its_geometry() {
    let mut rng = Rng(31);
    let grid = Grid::new(14, &mut rng);
    // Scale 2^2 on every axis, translated, rotation 0.
    let cp = 1 << 31 | 1 << 30 | 129 | 129 << 8 | 129 << 16;
    let src = dehydrate(&grid, cp);
    let out = rehydrate(&src, &[&grid]).unwrap();
    assert_eq!(out.len(), src.len());
    let h = Header::read(&out).unwrap();
    assert_eq!(h.flags, 0x8002_0006, "the dehydrated flag goes");
    assert_eq!(validate_runtime(&out), Vec::<String>::new());
    // Every slot holds its child's box, but for the one override: a BOX32
    // slot's min.x one unit below its child's.
    let (mut overridden, mut exact, mut stack) = (0, 0, vec![h.root]);
    while let Some(p) = stack.pop() {
        if !matches!(p & 7, BOX16 | BOX32) {
            continue;
        }
        for s in 0..4 {
            let c = u32_at(&out, ptr_offset(p) + 4 * s);
            if c == INVALID {
                continue;
            }
            stack.push(c);
            let (child, slot) = (node_bounds(&out, c), node_bounds_slot(&out, p, s));
            if p & 7 == BOX32 && s == 0 && slot.lo[0] == child[0] - 1.0 {
                overridden += 1;
            } else if p & 7 == BOX32 {
                assert_eq!(
                    (slot.lo, slot.hi),
                    (
                        [child[0], child[1], child[2]],
                        [child[3], child[4], child[5]]
                    )
                );
                exact += 1;
            }
        }
    }
    assert_eq!(overridden, 1);
    assert!(exact > 10);
    let tris: Vec<Triangle> = (0..grid.tris())
        .map(|p| Triangle {
            v: grid.triangle(p).unwrap().map(|i| grid.vertex(i).unwrap()),
            geometry: 0,
            flags: 1,
            primitive: p,
        })
        .collect();
    let mut mem = Mem::default();
    mem.regions.push((0x7_0000_0100, out));
    let xf = place(0.3, 1.0, [1.0, 2.0, -7.0]);
    let tlas = build_tlas(&[(instance(xf, 0x7_0000_0100, 1), info(&mem, 0x7_0000_0100))]).unwrap();
    mem.regions.push((0xD5_0000_0000, tlas));
    let (bad, hits) = compare(&mem, 0xD5_0000_0000, &[(Some(xf), &tris)], 400, 13);
    assert_eq!(bad, 0, "rays that differ ({hits} hit)");
    assert!(hits > 40, "{hits} hits");
}

#[test]
fn rehydration_refuses_what_it_cannot_read() {
    let mut rng = Rng(2);
    let grid = Grid::new(3, &mut rng);
    let src = dehydrate(&grid, NO_FRAME);
    assert_eq!(
        rehydrate(&src[..src.len() - 64], &[&grid]).err(),
        Some("the structure ends early")
    );
    assert_eq!(
        rehydrate(&src, &[]).err(),
        Some("a leaf names a geometry past the descriptions")
    );
    let small = Grid::new(2, &mut rng);
    assert!(rehydrate(&src, &[&small]).is_err());
    let mut runtime = src.clone();
    put_u32(&mut runtime, 0, 0x8002_0006);
    assert_eq!(rehydrate(&runtime, &[&grid]).err(), Some("not dehydrated"));
}

#[test]
fn a_bottom_level_built_in_a_kept_order_is_the_sorted_one_until_the_mesh_moves_and_right_after() {
    let mut rng = Rng(41);
    for n in [0usize, 1, 4, 5, 6, 7, 9, 17, 64, 333, 2000] {
        let tris = scatter(&mut rng, n, 4.0, 2);
        let (sorted, order) = build_blas_in(&tris, None).unwrap();
        assert_eq!(order.len(), n);
        assert_eq!(sorted, build_blas(&tris).unwrap(), "{n} triangles");
        // Nothing moved: the same bytes, with nothing sorted.
        let (again, same) = build_blas_in(&tris, Some(&order)).unwrap();
        assert!(again == sorted, "{n} triangles: the kept order makes another structure");
        assert_eq!(same, order);
        // Into a buffer that held something else, longer than needed.
        let dirty = vec![0xABu8; sorted.len() + 4096];
        let (into, _) = build_blas_into(&tris, Some(&order), dirty).unwrap();
        assert!(into == sorted, "{n} triangles: a used buffer shows through");
        // The mesh moved (every vertex its own way, some far): the structure
        // in the old order is whole and traces like brute force.
        let moved: Vec<Triangle> = tris
            .iter()
            .map(|t| Triangle {
                v: t.v.map(|v| std::array::from_fn(|k| v[k] * 1.3 + rng.f(-1.5, 1.5))),
                ..*t
            })
            .collect();
        let (kept, _) = build_blas_in(&moved, Some(&order)).unwrap();
        assert_eq!(validate_runtime(&kept), Vec::<String>::new(), "{n} triangles");
        let fresh = build_blas(&moved).unwrap();
        assert_eq!(kept.len(), fresh.len());
        let h = Header::read(&kept).unwrap();
        assert_eq!(h.bounds, Header::read(&fresh).unwrap().bounds, "{n} triangles");
        // The triangles themselves are stored alike; only the nodes differ.
        let leaves = h.elements_off as usize..h.nodes_off as usize;
        assert!(kept[leaves.clone()] == fresh[leaves], "{n} triangles: leaves differ");
        let mut mem = Mem::default();
        mem.regions.push((0x10_0000, kept));
        let (bad, hits) = compare(&mem, 0x10_0000, &[(None, &moved)], 300, n as u64 + 3);
        assert_eq!(bad, 0, "{n} triangles: rays that differ");
        if n >= 64 {
            assert!(hits >= 10, "{n} triangles: only {hits} hits");
        }
    }
}

#[test]
fn an_order_of_another_count_is_not_used() {
    let mut rng = Rng(43);
    let (_, order) = build_blas_in(&scatter(&mut rng, 40, 4.0, 0), None).unwrap();
    let other = scatter(&mut rng, 41, 4.0, 0);
    let (built, new) = build_blas_in(&other, Some(&order)).unwrap();
    assert!(built == build_blas(&other).unwrap());
    assert_eq!(new.len(), 41);
}
