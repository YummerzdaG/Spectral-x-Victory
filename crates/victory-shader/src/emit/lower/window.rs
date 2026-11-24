//! The BVH window: reads at [`RAW`] addresses, the addresses the title's
//! ray-tracing programs compute from data (PORTPort/DESIGN_raytracing.md,
//! stage 2).
//!
//! The host keeps the bytes of the title memory that holds BVHs in one raw
//! buffer, the arena, viewed by one view-heap slot, and binds a table (`t0`
//! in [`super::super::shader::BVH_WINDOW_SPACE`], a raw buffer): dword 0 the
//! entry count `n` (at least 1), dword 1 the arena's heap slot, then from
//! byte 16 `n` entries of 16 bytes `{start low, start high, bytes, arena
//! offset}` sorted by start, entry 0 a sentinel at address 0 of 0 bytes. The
//! table is a root view, which has no bounds: the lookup only loads entries
//! below the count (at least 1), and the host sizes the table to hold them.
//! An address is looked up by a binary search for the last entry starting at
//! or below it; inside that entry's range it reads the arena at the entry's
//! offset plus the address minus the start, anywhere else the arena past its
//! end, which reads zeros. Each lane looks up its own address; the arena's
//! slot is the same for all.
//!
//! The acceleration-structure SRVs the title puts in its heaps hold a BVH's
//! address in their first two dwords on the console; the host's heaps hold
//! its own views, so the host keeps those addresses in a second table (`t1`
//! in the same space): two dwords per view-heap slot, the address an
//! acceleration-structure view names there, 0 for other views.

use super::*;

/// Binary search steps.
const STEPS: u32 = super::super::shader::BVH_WINDOW_STEPS;

/// A byte offset past the arena's view (the host keeps it below 4 GiB minus
/// this).
const NOWHERE: u32 = 0xFFFF_FF00;

impl Lower<'_> {
    /// Dwords `k..k + 4` of the window table at byte `at`, as integers.
    fn table4(&mut self, table: V, at: V) -> [V; 4] {
        let c = self.cur;
        let (u, mask, align) = (
            self.s.m.undef(self.s.t.i32),
            self.s.m.i8(0xF),
            self.s.m.i32(4),
        );
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[table, at, u, mask, align],
        );
        std::array::from_fn(|k| {
            let x = self.s.m.extract(c, r, k as u32);
            self.as_int(x)
        })
    }

    /// The raw view and byte offset of the 64-bit address (`lo`, `hi`) in
    /// the window, and whether an entry holds it.
    pub(super) fn window(&mut self, lo: V, hi: V) -> (V, V, V) {
        let table = self.s.bvh_window_handle();
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        // At least the sentinel: a table the host left empty reads entry 0.
        let [count, arena, ..] = self.table4(table, zero);
        let count = self.s.op(
            c,
            "binary.i32",
            Attr::ReadNone,
            self.s.t.i32,
            39,
            &[count, one],
        );
        let le = |l: &mut Self, alo: V, ahi: V| {
            // (alo, ahi) <= (lo, hi), unsigned 64-bit.
            let below = l.s.m.cmp(c, pred::IULT, ahi, hi);
            let same = l.s.m.cmp(c, pred::EQ, ahi, hi);
            let low = l.s.m.cmp(c, pred::IULE, alo, lo);
            let same = l.s.m.bin(c, Bin::And, same, low);
            l.s.m.bin(c, Bin::Or, below, same)
        };
        let entry_at = |l: &mut Self, i: V| {
            let sixteen = l.s.m.i32(16);
            let at = l.s.m.bin(c, Bin::Mul, i, sixteen);
            l.s.m.bin(c, Bin::Add, at, sixteen)
        };
        let mut index = zero;
        for step in (0..STEPS).rev() {
            let s = self.s.m.i32(1 << step);
            let probe = self.s.m.bin(c, Bin::Add, index, s);
            let inside = self.s.m.cmp(c, pred::IULT, probe, count);
            // The table is a root view, which has no bounds: a probe past the
            // last entry loads the last entry instead (and is not taken).
            let last = self.s.m.bin(c, Bin::Sub, count, one);
            let clamped = self.s.op(
                c,
                "binary.i32",
                Attr::ReadNone,
                self.s.t.i32,
                40,
                &[probe, last],
            );
            let at = entry_at(self, clamped);
            let e = self.table4(table, at);
            let below = le(self, e[0], e[1]);
            let take = self.s.m.bin(c, Bin::And, inside, below);
            index = self.s.m.select(c, take, probe, index);
        }
        let at = entry_at(self, index);
        let [slo, shi, bytes, base] = self.table4(table, at);
        let off = self.s.m.bin(c, Bin::Sub, lo, slo);
        let borrow = self.s.m.cmp(c, pred::IULT, lo, slo);
        let borrow = self.s.m.cast(c, Cast::ZExt, borrow, self.s.t.i32);
        let dhi = self.s.m.bin(c, Bin::Sub, hi, shi);
        let dhi = self.s.m.bin(c, Bin::Sub, dhi, borrow);
        let near = self.s.m.cmp(c, pred::EQ, dhi, zero);
        let within = self.s.m.cmp(c, pred::IULT, off, bytes);
        let hit = self.s.m.bin(c, Bin::And, near, within);
        let nowhere = self.s.m.i32(NOWHERE);
        let off = self.s.m.bin(c, Bin::Add, off, base);
        let off = self.s.m.select(c, hit, off, nowhere);
        let h = self.s.heap_handle(c, arena, false, false, (11, 0));
        (h, off, hit)
    }

    /// (`lo`, `hi`) plus the signed 32-bit `k`, with carry.
    fn add64(&mut self, lo: V, hi: V, k: V) -> (V, V) {
        let c = self.cur;
        let sum = self.s.m.bin(c, Bin::Add, lo, k);
        let carry = self.s.m.cmp(c, pred::IULT, sum, lo);
        let carry = self.s.m.cast(c, Cast::ZExt, carry, self.s.t.i32);
        let thirty_one = self.s.m.i32(31);
        let sign = self.s.m.bin(c, Bin::AShr, k, thirty_one);
        let hi = self.s.m.bin(c, Bin::Add, hi, carry);
        let hi = self.s.m.bin(c, Bin::Add, hi, sign);
        (sum, hi)
    }

    /// The dword at byte `at` of raw view `h`.
    pub(super) fn raw_dword(&mut self, h: V, at: V) -> V {
        let c = self.cur;
        let (u, mask, align) = (
            self.s.m.undef(self.s.t.i32),
            self.s.m.i8(1),
            self.s.m.i32(4),
        );
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, at, u, mask, align],
        );
        let x = self.s.m.extract(c, r, 0);
        self.as_int(x)
    }

    /// `s_load_dword*` at a [`RAW`] address: the base pair plus the
    /// immediate and `soffset`, read through the window.
    pub(super) fn raw_smem(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Smem {
            data,
            base,
            offset,
            soffset,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if !inst.name().starts_with("s_load_dword") {
            return Err(super::NO_WINDOW);
        }
        let (Some(Operand::Scalar { code, dwords }), Operand::Scalar { code: b, .. }) =
            (*data, *base)
        else {
            return Err("a scalar load");
        };
        let read = |l: &mut Self, r: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(r)).ok_or("a scalar load base")?;
            l.i32_of(v)
        };
        let (lo, hi) = (read(self, b)?, read(self, b + 1)?);
        let mut k = self.s.m.i32(*offset as u32);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(inst, soffset)?;
            k = self.s.m.bin(self.cur, Bin::Add, k, so);
        }
        let (lo, hi) = self.add64(lo, hi, k);
        // Scalar loads ignore the low two address bits.
        let not3 = self.s.m.i32(!3);
        let lo = self.s.m.bin(self.cur, Bin::And, lo, not3);
        let (h, off, _) = self.window(lo, hi);
        for d in 0..dwords {
            let four = self.s.m.i32(4 * u32::from(d));
            let at = self.s.m.bin(self.cur, Bin::Add, off, four);
            let x = self.raw_dword(h, at);
            self.write(inst, Reg::S(code + d), x, None);
        }
        Ok(())
    }

    /// `global_load_*` at a [`RAW`] address: each lane's own address
    /// (`v[a:a+1]`, or `s[n:n+1]` plus `v[a]`) plus the immediate, read
    /// through the window; `n` dwords, or one field of `sub` (bits, signed).
    pub(super) fn raw_flat(
        &mut self,
        inst: &Inst,
        guard: Option<V>,
        reg: u8,
        n: u32,
        sub: Option<(u32, bool)>,
    ) -> Result<(), Why> {
        let Fields::Flat {
            addr,
            saddr,
            offset,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let read = |l: &mut Self, r: Reg| -> Result<V, Why> {
            let v = inst.read(r).ok_or("a global address")?;
            l.i32_of(v)
        };
        let Some(Operand::Vector { reg: a, .. }) = *addr else {
            return Err("a global address");
        };
        let (lo, hi) = match *saddr {
            Some(Operand::Scalar { code, .. }) if code != NULL => {
                let (slo, shi) = (read(self, Reg::S(code))?, read(self, Reg::S(code + 1))?);
                // The VGPR is an unsigned 32-bit offset.
                let v = read(self, Reg::V(a))?;
                let c = self.cur;
                let sum = self.s.m.bin(c, Bin::Add, slo, v);
                let carry = self.s.m.cmp(c, pred::IULT, sum, slo);
                let carry = self.s.m.cast(c, Cast::ZExt, carry, self.s.t.i32);
                (sum, self.s.m.bin(c, Bin::Add, shi, carry))
            }
            _ => (read(self, Reg::V(a))?, read(self, Reg::V(a + 1))?),
        };
        let k = self.s.m.i32(i32::from(*offset) as u32);
        let (lo, hi) = self.add64(lo, hi, k);
        let (h, off, _) = self.window(lo, hi);
        let c = self.cur;
        for d in 0..n {
            let x = match sub {
                None => {
                    let four = self.s.m.i32(4 * d);
                    let at = self.s.m.bin(c, Bin::Add, off, four);
                    self.raw_dword(h, at)
                }
                Some((width, signed)) => {
                    // shortcut: the field is taken not to cross a dword.
                    let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
                    let at = self.s.m.bin(c, Bin::And, off, not3);
                    let w = self.raw_dword(h, at);
                    let byte = self.s.m.bin(c, Bin::And, off, three);
                    let sh = self.s.m.bin(c, Bin::Shl, byte, three);
                    let x = self.s.m.bin(c, Bin::LShr, w, sh);
                    let left = self.s.m.i32(32 - width);
                    let x = self.s.m.bin(c, Bin::Shl, x, left);
                    self.s
                        .m
                        .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left)
                }
            };
            self.write(inst, Reg::V(reg + d as u8), x, guard);
        }
        Ok(())
    }

    /// The window view and byte offset of the BVH a [`Source::Raw`]
    /// descriptor names: base address `(w0 | (w1 & 0xFF) << 32) << 8`, read
    /// from the descriptor's SGPRs; and whether an entry holds it.
    pub(super) fn raw_bvh(&mut self, inst: &Inst) -> Result<(V, V, V), Why> {
        let Fields::Image {
            rsrc: Operand::Scalar { code, .. },
            ..
        } = &inst.fields
        else {
            return Err("a BVH descriptor");
        };
        let read = |l: &mut Self, r: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(r)).ok_or("a BVH descriptor")?;
            l.i32_of(v)
        };
        let (w0, w1) = (read(self, *code)?, read(self, code + 1)?);
        let c = self.cur;
        let (eight, ff, twenty_four) = (self.s.m.i32(8), self.s.m.i32(0xFF), self.s.m.i32(24));
        let lo = self.s.m.bin(c, Bin::Shl, w0, eight);
        let top = self.s.m.bin(c, Bin::LShr, w0, twenty_four);
        let w1 = self.s.m.bin(c, Bin::And, w1, ff);
        let w1 = self.s.m.bin(c, Bin::Shl, w1, eight);
        let hi = self.s.m.bin(c, Bin::Or, top, w1);
        Ok(self.window(lo, hi))
    }

    /// Whether the program reads BVHs at addresses it computes.
    pub(super) fn reads_window(&self) -> bool {
        self.x.res.scalar.iter().any(|(_, a)| a.param == RAW)
            || self
                .x
                .res
                .descriptors
                .iter()
                .any(|d| d.source.leaves().iter().any(|l| matches!(l, Source::Raw)))
    }

    /// `count` dwords of a descriptor load (`s_load_dword*` from a table)
    /// that the program reads only as numbers, in a program that reads the
    /// window: acceleration-structure SRVs, whose dwords 0 and 1 hold the
    /// BVH's address on the console. They come from the host's address table
    /// (`t1`: dword 0 the slot count `n`, then two dwords per view-heap slot);
    /// a slot past `n` reads 0. Other dwords have no host value: reading them
    /// stops the program.
    pub(super) fn as_words(
        &mut self,
        inst: &Inst,
        site: Site,
        code: u8,
        count: u32,
    ) -> Result<(), Why> {
        const OTHER: Why = "an acceleration-structure descriptor's other words read as data";
        let table = self.s.bvh_as_handle();
        let c = self.cur;
        let (zero, one, eight) = (self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(8));
        let n = self.raw_dword(table, zero);
        let n = self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 39, &[n, one]);
        let last = self.s.m.bin(c, Bin::Sub, n, one);
        // A descriptor slot holds 8 dwords.
        for group in 0..count.div_ceil(8) {
            let slot = self.heap_index(site, (8 * group) as u8, false)?;
            let inside = self.s.m.cmp(c, pred::IULT, slot, n);
            // The table is a root view, which has no bounds.
            let clamped = self.s.op(
                c,
                "binary.i32",
                Attr::ReadNone,
                self.s.t.i32,
                40,
                &[slot, last],
            );
            let at = self.s.m.bin(c, Bin::Mul, clamped, eight);
            let at = self.s.m.bin(c, Bin::Add, at, eight);
            for rel in 0..8.min(count - 8 * group) {
                let k = 8 * group + rel;
                let Some(v) = inst.write(Reg::S(code + k as u8)) else {
                    continue;
                };
                if rel < 2 {
                    let four = self.s.m.i32(4 * rel);
                    let at = self.s.m.bin(c, Bin::Add, at, four);
                    let x = self.raw_dword(table, at);
                    let x = self.s.m.select(c, inside, x, zero);
                    self.write(inst, Reg::S(code + k as u8), x, None);
                } else {
                    let why = crate::why::with(OTHER, || format!("word {rel}"));
                    self.vals.insert(v, Val::Missing(why));
                }
            }
        }
        Ok(())
    }
}
