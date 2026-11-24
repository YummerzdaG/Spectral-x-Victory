//! `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`: one step of a
//! BVH traversal against AMD's hardware node format, emulated over raw buffer
//! loads (NVIDIA has no such instruction, and DXR's inline ray queries walk
//! the host's own structures, not the title's).
//!
//! A node pointer holds the node type in bits 2:0 (0-3 a triangle node, 4 a
//! box node of half-float bounds, 5 one of float bounds, 6 and 7 nodes the
//! title's own code handles) and the node's address in 8-byte units above
//! them: the node is at `base + (pointer & !7) * 8`.
//!
//! The semantics are the ones the the state project (GPL-3.0) measured on RDNA2
//! and wrote down for the Xbox's XDXR BVH4 layout (its `docs/bvh.md` 7a and
//! `docs/design.md`, ray tracing row); this is a separate implementation of
//! them in the emitter's DXIL:
//!
//! - a box node returns its four child pointers, a missed or empty child as
//!   `0xFFFF_FFFF`, sorted by entry distance (every call site in the title sets the descriptor's box sorting bit, so the sort is always on
//!   here);
//! - a triangle node returns `k * (T, det, b_i, b_j)` of a watertight test
//!   with `k = |d[kz]|^3`; consumers take `t = T / det` and the barycentrics
//!   `b / det`. A miss replaces word 0 with an infinity of word 1's sign. The
//!   triangle's vertex slots come from the node type (0: 0 1 2, 1: 1 3 2,
//!   2: 2 3 4, 3: 2 4 0, 12 bytes each) and which edge functions come back
//!   from the type's byte of the dword at +60;
//! - a NaN in the ray, or an infinite origin, returns `(inf, 1, 0, 0)` for a
//!   triangle; other node types return four invalid pointers.
//!
//! shortcut: the box slab test runs in round-to-nearest where RDNA2 rounds
//! toward zero, so a ray grazing a box face can keep or lose that child one
//! ulp apart from the console. Box bounds are conservative, so only the
//! visit order of such children can differ, never a hit.

use super::*;

/// Vertex slots of triangle node types 0 to 3.
const SLOTS: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

/// A byte offset no buffer view reaches (views stay below 4 GiB minus
/// this): its loads read zeros.
const NOWHERE: u32 = 0xFFFF_FF00;

impl Lower<'_> {
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data, addr, a16, ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 {
            return Err("a BVH ray with 16-bit directions");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        let Operand::Vector { reg: out, .. } = *data else {
            return Err("a BVH result");
        };
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() < if wide { 12 } else { 11 } {
            return Err("a BVH ray");
        }
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let src = *self
            .descriptors
            .get(&(site, false))
            .ok_or("an untracked BVH")?;
        // A heap view starts at the BVH; a descriptor built in SGPRs around
        // an address held in data (the title sets every field but the base
        // with constants) is found in the BVH window.
        let (h, base) = match src {
            Source::Loaded { .. } | Source::Phi { .. } => {
                (self.handle(site, src, false, (11, 0))?, None)
            }
            _ => {
                let (h, base, hit) = self.raw_bvh(inst)?;
                (h, Some((base, hit)))
            }
        };
        let word = |l: &mut Self, k: usize| -> Result<V, Why> {
            let v = inst.read(Reg::V(regs[k])).ok_or("a BVH ray")?;
            l.i32_of(v)
        };
        let node = word(self, 0)?;
        let high = if wide { Some(word(self, 1)?) } else { None };
        let first = if wide { 2 } else { 1 };
        let mut ray = [None; 10];
        for (k, r) in ray.iter_mut().enumerate() {
            let x = word(self, first + k)?;
            *r = Some(self.as_float(x));
        }
        let ray = ray.map(Option::unwrap);
        let (extent, org, dir, inv) = (
            ray[0],
            [ray[1], ray[2], ray[3]],
            [ray[4], ray[5], ray[6]],
            [ray[7], ray[8], ray[9]],
        );

        let c = self.cur;
        let m = |l: &mut Self, k: u32| l.s.m.i32(k);
        let seven = m(self, 7);
        let kind = self.s.m.bin(c, Bin::And, node, seven);
        let not7 = m(self, !7);
        let unit = self.s.m.bin(c, Bin::And, node, not7);
        let three = m(self, 3);
        let mut off = self.s.m.bin(c, Bin::Shl, unit, three);
        // Pointers past 4 GiB of the view (bits 31:29, or a high dword)
        // read nothing.
        let top = m(self, 29);
        let over = self.s.m.bin(c, Bin::LShr, node, top);
        let zero = m(self, 0);
        let mut far = self.s.m.cmp(c, pred::NE, over, zero);
        if let Some(hi) = high {
            let up = self.s.m.cmp(c, pred::NE, hi, zero);
            far = self.s.m.bin(c, Bin::Or, far, up);
        }
        if let Some((base, hit)) = base {
            // The node is that far past the BVH's start in its window view.
            off = self.s.m.bin(c, Bin::Add, base, off);
            let t = self.s.m.bool(true);
            let miss = self.s.m.bin(c, Bin::Xor, hit, t);
            far = self.s.m.bin(c, Bin::Or, far, miss);
        }
        let nowhere = m(self, NOWHERE);
        off = self.s.m.select(c, far, nowhere, off);

        // Dwords 0..28 of the node: enough for every node type (a float box
        // node is 128 bytes; the others 64, and a load past a view's end
        // reads zeros).
        let mut d = Vec::with_capacity(28);
        for q in 0..7u32 {
            let at = m(self, 16 * q);
            let at = self.s.m.bin(c, Bin::Add, off, at);
            let (u, mask, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(0xF), m(self, 4));
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[h, at, u, mask, align],
            );
            for k in 0..4 {
                d.push(self.s.m.extract(c, r, k));
            }
        }

        let tri = self.bvh_triangle(kind, &d, extent, org, dir, inv);
        let bx = self.bvh_box(kind, &d, extent, org, inv);
        let c = self.cur;
        let four = m(self, 4);
        let is_tri = self.s.m.cmp(c, pred::IULT, kind, four);
        for k in 0..4 {
            let x = self.s.m.select(c, is_tri, tri[k], bx[k]);
            self.write(inst, Reg::V(out + k as u8), x, guard);
        }
        Ok(())
    }

    /// The four result words of a triangle node (dwords `d` as floats).
    fn bvh_triangle(
        &mut self,
        kind: V,
        d: &[V],
        extent: V,
        org: [V; 3],
        dir: [V; 3],
        inv: [V; 3],
    ) -> [V; 4] {
        let c = self.cur;
        let is: Vec<V> = (1..4u32)
            .map(|k| {
                let k = self.s.m.i32(k);
                self.s.m.cmp(c, pred::EQ, kind, k)
            })
            .collect();
        // The vertices of the node's type.
        let mut v = [[d[0]; 3]; 3];
        for (j, vj) in v.iter_mut().enumerate() {
            for (n, x) in vj.iter_mut().enumerate() {
                let at = |t: usize| d[3 * SLOTS[t][j] + n];
                let mut pick = at(0);
                for t in (1..4).rev() {
                    pick = self.s.m.select(c, is[t - 1], at(t), pick);
                }
                *x = pick;
            }
        }
        let f = |l: &mut Self, bits: u32| l.s.m.f32(bits);
        let (fzero, one, minus) = (f(self, 0), f(self, 0x3F80_0000), f(self, 0xBF80_0000));
        let mul = |l: &mut Self, a: V, b: V| l.s.m.bin(c, Bin::Mul, a, b);
        let sub = |l: &mut Self, a: V, b: V| l.s.m.bin(c, Bin::Sub, a, b);
        let add = |l: &mut Self, a: V, b: V| l.s.m.bin(c, Bin::Add, a, b);
        let and = |l: &mut Self, a: V, b: V| l.s.m.bin(c, Bin::And, a, b);
        let or = |l: &mut Self, a: V, b: V| l.s.m.bin(c, Bin::Or, a, b);

        // The dominant axis kz (ties: x before y before z, as RDNA2), the
        // other two kx, ky, swapped when d[kz] is negative.
        let ad = dir.map(|x| self.unary(6, x));
        let c01 = self.s.m.cmp(c, pred::OGE, ad[0], ad[1]);
        let c02 = self.s.m.cmp(c, pred::OGE, ad[0], ad[2]);
        let c12 = self.s.m.cmp(c, pred::OGE, ad[1], ad[2]);
        let axes = |l: &mut Self, kx: u32, ky: u32, kz: u32| l.s.m.i32(kz << 4 | ky << 2 | kx);
        let (x_dom, z_dom, y_dom) = (
            axes(self, 1, 2, 0),
            axes(self, 0, 1, 2),
            axes(self, 2, 0, 1),
        );
        let a = self.s.m.select(c, c02, x_dom, z_dom);
        let bb = self.s.m.select(c, c12, y_dom, z_dom);
        let k = self.s.m.select(c, c01, a, bb);
        let field = |l: &mut Self, sh: u32| {
            let s = l.s.m.i32(sh);
            let x = l.s.m.bin(c, Bin::LShr, k, s);
            let three = l.s.m.i32(3);
            l.s.m.bin(c, Bin::And, x, three)
        };
        let (kx0, ky0, kz) = (field(self, 0), field(self, 2), field(self, 4));
        // Component `axis` of a vector by a dynamic axis.
        let comp = |l: &mut Self, vec: [V; 3], axis: V| {
            let (one, two) = (l.s.m.i32(1), l.s.m.i32(2));
            let is1 = l.s.m.cmp(c, pred::EQ, axis, one);
            let is2 = l.s.m.cmp(c, pred::EQ, axis, two);
            let x = l.s.m.select(c, is1, vec[1], vec[0]);
            l.s.m.select(c, is2, vec[2], x)
        };
        let dz = comp(self, dir, kz);
        let neg = self.s.m.cmp(c, pred::OLT, dz, fzero);
        let kx = self.s.m.select(c, neg, ky0, kx0);
        let ky = self.s.m.select(c, neg, kx0, ky0);
        let adz = self.unary(6, dz);
        let sgz = self.s.m.select(c, neg, minus, one);
        let dkx = comp(self, dir, kx);
        let dky = comp(self, dir, ky);
        let sx = mul(self, sgz, dkx);
        let sy = mul(self, sgz, dky);
        // Each vertex relative to the origin, sheared with the division by
        // d[kz] multiplied through: x' = r[kx] |d[kz]| - sign(d[kz]) d[kx] r[kz].
        let mut p = [[fzero; 3]; 3];
        for (j, pj) in p.iter_mut().enumerate() {
            let r = [0, 1, 2].map(|n| sub(self, v[j][n], org[n]));
            let rz = comp(self, r, kz);
            let rx = comp(self, r, kx);
            let ry = comp(self, r, ky);
            let (x1, x2) = (mul(self, rx, adz), mul(self, sx, rz));
            let (y1, y2) = (mul(self, ry, adz), mul(self, sy, rz));
            *pj = [sub(self, x1, x2), sub(self, y1, y2), rz];
        }
        let [pa, pb, pc] = p;
        let cross = |l: &mut Self, s: [V; 3], t: [V; 3]| {
            let (m1, m2) = (mul(l, s[0], t[1]), mul(l, s[1], t[0]));
            sub(l, m1, m2)
        };
        let u = cross(self, pc, pb);
        let vv = cross(self, pa, pc);
        let w = cross(self, pb, pa);
        let uv = add(self, u, vv);
        let det = add(self, uv, w);
        let (t1, t2, t3) = (
            mul(self, u, pa[2]),
            mul(self, vv, pb[2]),
            mul(self, w, pc[2]),
        );
        let t12 = add(self, t1, t2);
        let t = add(self, t12, t3);
        let tk = mul(self, sgz, t);

        // Inside: every edge function has det's sign, or is zero and its
        // edge passes RDNA2's tie rule; and sign(det) T >= 0 (t = 0 hits;
        // the extent is not tested). Ordered compares fail on NaN.
        let dpos = self.s.m.cmp(c, pred::OGT, det, fzero);
        let dneg = self.s.m.cmp(c, pred::OLT, det, fzero);
        let sd = self.s.m.select(c, dpos, one, minus);
        let sdz = mul(self, sgz, sd);
        let inside = |l: &mut Self, e: V, from: [V; 3], to: [V; 3]| {
            let tx0 = sub(l, to[0], from[0]);
            let ty0 = sub(l, to[1], from[1]);
            let tx = l.s.m.select(c, neg, ty0, tx0);
            let ty = l.s.m.select(c, neg, tx0, ty0);
            let ty_zero = l.s.m.cmp(c, pred::OEQ, ty, fzero);
            let along = mul(l, sd, tx);
            let along = l.s.m.cmp(c, pred::OGT, along, fzero);
            let across = mul(l, sdz, ty);
            let across = l.s.m.cmp(c, pred::OGT, across, fzero);
            let tie = l.s.m.select(c, ty_zero, along, across);
            let e_zero = l.s.m.cmp(c, pred::OEQ, e, fzero);
            let signed = mul(l, sd, e);
            let signed = l.s.m.cmp(c, pred::OGT, signed, fzero);
            l.s.m.select(c, e_zero, tie, signed)
        };
        let in_u = inside(self, u, pb, pc);
        let in_v = inside(self, vv, pc, pa);
        let in_w = inside(self, w, pa, pb);
        let ahead = mul(self, sd, tk);
        let ahead = self.s.m.cmp(c, pred::OGE, ahead, fzero);
        let nonzero = or(self, dpos, dneg);
        let mut hit = and(self, nonzero, in_u);
        hit = and(self, hit, in_v);
        hit = and(self, hit, in_w);
        hit = and(self, hit, ahead);

        // Which edge functions come back: the type's byte of dword 15, bits
        // 1:0 the first and 3:2 the second (0 U, 1 V, 2 W; 3 reads U).
        let tid = self.as_int(d[15]);
        let eight = self.s.m.i32(8);
        let sh = self.s.m.bin(c, Bin::Mul, kind, eight);
        let tid = self.s.m.bin(c, Bin::LShr, tid, sh);
        let pick = |l: &mut Self, at: u32| {
            let s = l.s.m.i32(at);
            let x = l.s.m.bin(c, Bin::LShr, tid, s);
            let three = l.s.m.i32(3);
            let x = l.s.m.bin(c, Bin::And, x, three);
            let (one, two) = (l.s.m.i32(1), l.s.m.i32(2));
            let is1 = l.s.m.cmp(c, pred::EQ, x, one);
            let is2 = l.s.m.cmp(c, pred::EQ, x, two);
            let e = l.s.m.select(c, is1, vv, u);
            l.s.m.select(c, is2, w, e)
        };
        let (bi, bj) = (pick(self, 0), pick(self, 2));
        let (w1, w2, w3) = (mul(self, adz, det), mul(self, adz, bi), mul(self, adz, bj));
        // RDNA2 returns every zero as +0 and every NaN as 0xFFC00000.
        let canon = |l: &mut Self, x: V| {
            let bits = l.as_int(x);
            let nan = l.s.m.cmp(c, pred::UNO, x, x);
            let is_zero = l.s.m.cmp(c, pred::OEQ, x, fzero);
            let (qnan, z) = (l.s.m.i32(0xFFC0_0000), l.s.m.i32(0));
            let x = l.s.m.select(c, is_zero, z, bits);
            l.s.m.select(c, nan, qnan, x)
        };
        let mut words = [
            canon(self, tk),
            canon(self, w1),
            canon(self, w2),
            canon(self, w3),
        ];
        let sign = self.s.m.i32(0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, words[1], sign);
        let inf = self.s.m.i32(0x7F80_0000);
        let missed = self.s.m.bin(c, Bin::Or, sign, inf);
        words[0] = self.s.m.select(c, hit, words[0], missed);

        // A NaN anywhere in the ray, or an infinite origin: (inf, 1, 0, 0).
        let mut bad = self.s.m.cmp(c, pred::UNO, extent, extent);
        for x in org.iter().chain(&dir).chain(&inv) {
            let nan = self.s.m.cmp(c, pred::UNO, *x, *x);
            bad = or(self, bad, nan);
        }
        let big = self.s.m.f32(0x7F80_0000);
        for x in org {
            let ax = self.unary(6, x);
            let infinite = self.s.m.cmp(c, pred::OEQ, ax, big);
            bad = or(self, bad, infinite);
        }
        for (k, fixed) in [0x7F80_0000, 0x3F80_0000, 0, 0].into_iter().enumerate() {
            let fixed = self.s.m.i32(fixed);
            words[k] = self.s.m.select(c, bad, fixed, words[k]);
        }
        words
    }

    /// The four result words of a box node, or four invalid pointers for
    /// node types 6 and 7 (dwords `d` as floats).
    fn bvh_box(&mut self, kind: V, d: &[V], extent: V, org: [V; 3], inv: [V; 3]) -> [V; 4] {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let five = self.s.m.i32(5);
        let half = self.s.m.cmp(c, pred::EQ, kind, four);
        let full = self.s.m.cmp(c, pred::EQ, kind, five);
        let is_box = self.s.m.bin(c, Bin::Or, half, full);
        let fzero = self.s.m.f32(0);
        let inf = self.s.m.f32(0x7F80_0000);
        let ninf = self.s.m.f32(0xFF80_0000);
        let invalid = self.s.m.i32(0xFFFF_FFFF);
        let mut dist = Vec::with_capacity(4);
        let mut kids = Vec::with_capacity(4);
        for i in 0..4 {
            let child = self.as_int(d[i]);
            // Half bounds: six halves in three dwords at 16 + 12 i (min x y,
            // min z max x, max y z); float bounds: six floats at 16 + 24 i.
            let mut halves = Vec::with_capacity(6);
            for k in 0..3 {
                let bits = self.as_int(d[4 + 3 * i + k]);
                for part in 0..2u32 {
                    let s = self.s.m.i32(16 * part);
                    let x = self.s.m.bin(c, Bin::LShr, bits, s);
                    let mask = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, mask);
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[x]);
                    halves.push(f);
                }
            }
            let bounds: Vec<V> = (0..6)
                .map(|k| {
                    let fl = d.get(4 + 6 * i + k).copied().unwrap_or(fzero);
                    self.s.m.select(c, half, halves[k], fl)
                })
                .collect();
            let mut near = Vec::with_capacity(3);
            let mut farv = Vec::with_capacity(3);
            let mut near_nan = None;
            let mut far_nan = None;
            for n in 0..3 {
                let lo = self.s.m.bin(c, Bin::Sub, bounds[n], org[n]);
                let lo = self.s.m.bin(c, Bin::Mul, lo, inv[n]);
                let hi = self.s.m.bin(c, Bin::Sub, bounds[3 + n], org[n]);
                let hi = self.s.m.bin(c, Bin::Mul, hi, inv[n]);
                let pos = self.s.m.cmp(c, pred::OGE, inv[n], fzero);
                let a = self.s.m.select(c, pos, lo, hi);
                let z = self.s.m.select(c, pos, hi, lo);
                let an = self.s.m.cmp(c, pred::UNO, a, a);
                let zn = self.s.m.cmp(c, pred::UNO, z, z);
                near.push(self.s.m.select(c, an, ninf, a));
                farv.push(self.s.m.select(c, zn, inf, z));
                near_nan = Some(match near_nan {
                    None => an,
                    Some(p) => self.s.m.bin(c, Bin::And, p, an),
                });
                far_nan = Some(match far_nan {
                    None => zn,
                    Some(p) => self.s.m.bin(c, Bin::And, p, zn),
                });
            }
            let tmin = self.binary(35, near[0], near[1]);
            let tmin = self.binary(35, tmin, near[2]);
            let tmax = self.binary(36, farv[0], farv[1]);
            let tmax = self.binary(36, tmax, farv[2]);
            let all_nan = self
                .s
                .m
                .bin(c, Bin::Or, near_nan.unwrap(), far_nan.unwrap());
            let t = self.s.m.bool(true);
            let some = self.s.m.bin(c, Bin::Xor, all_nan, t);
            let tnear = self.binary(35, fzero, tmin);
            let open = self.s.m.cmp(c, pred::OGE, tmax, tnear);
            let reach = self.s.m.cmp(c, pred::OLT, tmin, extent);
            let hit = self.s.m.bin(c, Bin::And, some, open);
            let hit = self.s.m.bin(c, Bin::And, hit, reach);
            dist.push(self.s.m.select(c, hit, tnear, inf));
            kids.push(self.s.m.select(c, hit, child, invalid));
        }
        // The sorting network of the hardware; a swap needs a strictly
        // nearer second child, so ties keep their slots.
        for (p, q) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
            let swap = self.s.m.cmp(c, pred::OLT, dist[q], dist[p]);
            let (dp, dq) = (dist[p], dist[q]);
            dist[p] = self.s.m.select(c, swap, dq, dp);
            dist[q] = self.s.m.select(c, swap, dp, dq);
            let (kp, kq) = (kids[p], kids[q]);
            kids[p] = self.s.m.select(c, swap, kq, kp);
            kids[q] = self.s.m.select(c, swap, kp, kq);
        }
        [0, 1, 2, 3].map(|k| self.s.m.select(c, is_box, kids[k], invalid))
    }
}
