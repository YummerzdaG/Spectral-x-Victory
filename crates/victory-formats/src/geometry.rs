//! Packed ray-tracing geometry of the Xbox BVH builder: the index format 53
//! and vertex format 16 that `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC`s
//! carry on the console, where the PC values would mean R16_TYPELESS indices
//! and R32G32_FLOAT positions. the title's prebuilt (dehydrated)
//! acceleration structures use them for every geometry, and some of its
//! runtime builds too (PORTPort/DESIGN_raytracing.md, packed formats).
//!
//! The layouts were read from how the builder's own leaf rehydration shader
//! reads them and checked on 141 geometries of 8 structures the title
//! rehydrated: every index below its vertex count, the triangle counts as
//! declared, and the decoded vertices filling each structure's bounds.
//!
//! **Index format 53** (all little-endian):
//! - a 12-byte header: dword 0 bits 16:0 the group count `G`, dword 1 the
//!   triangle count `T`, dword 2 not read;
//! - `G` group records of 16 bytes from byte 12: dword 1 bits 15:0 and
//!   dword 0 bit 14 (as bit 16) give where the group's vertices start in
//!   the pool, in 16-bit units; the other bytes are not read here;
//! - `T` triangle words from byte `12 + 16 G`: bits 31:21 the group, bits
//!   6:0, 13:7 and 20:14 the group-local slots of the three vertices;
//! - the pool of 16-bit vertex indices from byte `12 + 16 G + 4 T`.
//!
//! Bit 15 of the vertex stride field reverses the triangles' winding (the
//! first and third vertex trade places); bits 14:0 are the stride.
//!
//! **Vertex format 16**: 8 bytes per vertex with three unsigned fields,
//! `f0` = bits 31:8 of dword 0, `f1` = bits 7:0 of dword 0 with bits 15:0 of
//! dword 1 above them, `f2` = bits 31:16 of dword 1. The 32 bytes in front of
//! the first vertex hold an offset (three floats), a mode, then a scale (three
//! floats); field `k` becomes `fk * scale[k] + offset[k]`, and the mode orders
//! them: 0 gives (p2, p1, p0), 1 gives (p1, p2, p0), anything else (p0, p1, p2).

/// The index format value of packed indices.
pub const PACKED_INDICES: u32 = 53;
/// The vertex format value of packed positions.
pub const PACKED_VERTICES: u32 = 16;
/// Bytes in front of the first packed vertex: offset, mode, scale.
pub const VERTEX_PREFIX: usize = 32;

/// The stride (bits 14:0) and the winding flag (bit 15) of a vertex stride
/// field.
pub fn stride(field: u64) -> (u64, bool) {
    (field & 0x7FFF, field & 0x8000 != 0)
}

fn dword(b: &[u8], at: usize) -> Result<u32, &'static str> {
    b.get(at..at + 4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .ok_or("packed indices end early")
}

/// The group and triangle counts of packed indices.
pub fn packed_counts(ib: &[u8]) -> Result<(usize, usize), &'static str> {
    Ok(((dword(ib, 0)? & 0x1_FFFF) as usize, dword(ib, 4)? as usize))
}

/// The vertex indices of each triangle of packed indices `ib`, reversed
/// when `flip` (the stride field's bit 15).
pub fn packed_triangles(ib: &[u8], flip: bool) -> Result<Vec<[u32; 3]>, &'static str> {
    let (groups, tris) = packed_counts(ib)?;
    let words = 12 + 16 * groups;
    let pool = words + 4 * tris;
    let mut out = Vec::with_capacity(tris);
    for t in 0..tris {
        let w = dword(ib, words + 4 * t)?;
        let g = (w >> 21) as usize;
        if g >= groups {
            return Err("a triangle of a group past the count");
        }
        let (g0, g1) = (dword(ib, 12 + 16 * g)?, dword(ib, 16 + 16 * g)?);
        let start = ((g0 << 2) & 0x1_0000 | g1 & 0xFFFF) as usize;
        let mut v = [0u32; 3];
        for (k, x) in v.iter_mut().enumerate() {
            let slot = (w >> (7 * k)) as usize & 0x7F;
            let at = pool + 2 * (start + slot);
            let i = ib.get(at..at + 2).ok_or("packed indices end early")?;
            *x = u32::from(u16::from_le_bytes(i.try_into().unwrap()));
        }
        if flip {
            v.swap(0, 2);
        }
        out.push(v);
    }
    Ok(out)
}

/// The bytes packed indices occupy, as far as their triangles reach.
pub fn packed_len(ib: &[u8]) -> Result<usize, &'static str> {
    let (groups, tris) = packed_counts(ib)?;
    let words = 12 + 16 * groups;
    let pool = words + 4 * tris;
    let mut end = pool;
    for t in 0..tris {
        let w = dword(ib, words + 4 * t)?;
        let g = (w >> 21) as usize;
        if g >= groups {
            return Err("a triangle of a group past the count");
        }
        let (g0, g1) = (dword(ib, 12 + 16 * g)?, dword(ib, 16 + 16 * g)?);
        let start = ((g0 << 2) & 0x1_0000 | g1 & 0xFFFF) as usize;
        let top = (0..3)
            .map(|k| (w >> (7 * k)) as usize & 0x7F)
            .max()
            .unwrap_or(0);
        end = end.max(pool + 2 * (start + top) + 2);
    }
    Ok(end)
}

/// Packed position `vertex` (8 bytes) with the 32-byte `prefix` in front of
/// the buffer's first vertex.
pub fn packed_vertex(prefix: &[u8; VERTEX_PREFIX], vertex: [u8; 8]) -> [f32; 3] {
    let f = |at: usize| f32::from_le_bytes(prefix[at..at + 4].try_into().unwrap());
    let offset = [f(0), f(4), f(8)];
    let mode = u32::from_le_bytes(prefix[12..16].try_into().unwrap());
    let scale = [f(16), f(20), f(24)];
    let d0 = u32::from_le_bytes(vertex[0..4].try_into().unwrap());
    let d1 = u32::from_le_bytes(vertex[4..8].try_into().unwrap());
    let q = [d0 >> 8, d0 & 0xFF | (d1 & 0xFFFF) << 8, d1 >> 16];
    let p: [f32; 3] = std::array::from_fn(|k| q[k] as f32 * scale[k] + offset[k]);
    match mode {
        0 => [p[2], p[1], p[0]],
        1 => [p[1], p[2], p[0]],
        _ => p,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packs `tris` into groups of consecutive triangles with at most 128
    /// distinct vertices each (the 7-bit slots), as the format allows.
    fn pack(tris: &[[u32; 3]]) -> Vec<u8> {
        let mut groups: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut words = Vec::new();
        let mut pool: Vec<u16> = Vec::new();
        for t in tris {
            let fits = groups.last().is_some_and(|(_, verts)| {
                let new = t.iter().filter(|v| !verts.contains(v)).count();
                verts.len() + new <= 128
            });
            if !fits {
                groups.push((pool.len(), Vec::new()));
            }
            let g = groups.len() - 1;
            let mut w = (g as u32) << 21;
            for (k, v) in t.iter().enumerate() {
                let verts = &mut groups[g].1;
                let slot = match verts.iter().position(|x| x == v) {
                    Some(s) => s,
                    None => {
                        verts.push(*v);
                        pool.push(*v as u16);
                        verts.len() - 1
                    }
                };
                w |= (slot as u32) << (7 * k);
            }
            words.push(w);
        }
        let mut b = Vec::new();
        b.extend((groups.len() as u32).to_le_bytes());
        b.extend((tris.len() as u32).to_le_bytes());
        b.extend(0u32.to_le_bytes());
        for (start, _) in &groups {
            let start = *start as u32;
            b.extend(((start >> 16 & 1) << 14).to_le_bytes());
            b.extend((start & 0xFFFF).to_le_bytes());
            b.extend([0u8; 8]);
        }
        for w in words {
            b.extend(w.to_le_bytes());
        }
        for i in pool {
            b.extend(i.to_le_bytes());
        }
        b
    }

    #[test]
    fn packed_indices_round_trip_across_groups() {
        // A 20 x 20 vertex grid: 722 triangles, several groups.
        let n = 20u32;
        let mut tris = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i = y * n + x;
                tris.push([i, i + 1, i + n]);
                tris.push([i + 1, i + n + 1, i + n]);
            }
        }
        let ib = pack(&tris);
        assert!(
            packed_counts(&ib).unwrap().0 > 3,
            "the grid spans several groups"
        );
        assert_eq!(packed_triangles(&ib, false).unwrap(), tris);
        let flipped: Vec<[u32; 3]> = tris.iter().map(|t| [t[2], t[1], t[0]]).collect();
        assert_eq!(packed_triangles(&ib, true).unwrap(), flipped);
        assert_eq!(packed_len(&ib).unwrap(), ib.len());
    }

    #[test]
    fn a_group_start_past_16_bits_takes_bit_14_of_its_first_dword() {
        // One group whose vertices start at pool entry 0x1_0002.
        let start = 0x1_0002usize;
        let mut b = Vec::new();
        b.extend(1u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend((1u32 << 14).to_le_bytes());
        b.extend(2u32.to_le_bytes());
        b.extend([0u8; 8]);
        // Slots 0, 2, 1 of group 0.
        b.extend((2u32 << 7 | 1 << 14).to_le_bytes());
        let mut pool = vec![0u16; start + 3];
        pool[start..].copy_from_slice(&[7, 9, 8]);
        for i in pool {
            b.extend(i.to_le_bytes());
        }
        assert_eq!(packed_triangles(&b, false).unwrap(), [[7, 8, 9]]);
    }

    #[test]
    fn truncated_or_inconsistent_indices_are_errors() {
        let ib = pack(&[[0, 1, 2], [2, 1, 3]]);
        assert!(packed_triangles(&ib[..ib.len() - 1], false).is_err());
        let mut bad = ib.clone();
        let words = 12 + 16;
        bad[words + 3] = 0xFF; // group 0x7F8 of 1
        assert!(packed_triangles(&bad, false).is_err());
        assert!(packed_counts(&ib[..8]).is_ok() && packed_counts(&ib[..4]).is_err());
    }

    fn prefix(offset: [f32; 3], mode: u32, scale: [f32; 3]) -> [u8; VERTEX_PREFIX] {
        let mut p = [0u8; VERTEX_PREFIX];
        for k in 0..3 {
            p[4 * k..4 * k + 4].copy_from_slice(&offset[k].to_le_bytes());
            p[16 + 4 * k..20 + 4 * k].copy_from_slice(&scale[k].to_le_bytes());
        }
        p[12..16].copy_from_slice(&mode.to_le_bytes());
        p
    }

    fn vertex(q: [u32; 3]) -> [u8; 8] {
        let d0 = q[0] << 8 | q[1] & 0xFF;
        let d1 = q[1] >> 8 & 0xFFFF | q[2] << 16;
        let mut v = [0u8; 8];
        v[..4].copy_from_slice(&d0.to_le_bytes());
        v[4..].copy_from_slice(&d1.to_le_bytes());
        v
    }

    #[test]
    fn packed_vertices_are_24_24_16_bit_fields_scaled_offset_and_ordered_by_mode() {
        let q = [0xAB_CDEF, 0x12_3456, 0x789A];
        let p = prefix([1.0, -2.0, 0.5], 7, [0.25, 0.5, 2.0]);
        let want = [
            q[0] as f32 * 0.25 + 1.0,
            q[1] as f32 * 0.5 - 2.0,
            q[2] as f32 * 2.0 + 0.5,
        ];
        assert_eq!(packed_vertex(&p, vertex(q)), want);
        let p0 = prefix([1.0, -2.0, 0.5], 0, [0.25, 0.5, 2.0]);
        assert_eq!(packed_vertex(&p0, vertex(q)), [want[2], want[1], want[0]]);
        let p1 = prefix([1.0, -2.0, 0.5], 1, [0.25, 0.5, 2.0]);
        assert_eq!(packed_vertex(&p1, vertex(q)), [want[1], want[2], want[0]]);
        // The field boundaries: all ones in one field leave the others zero.
        let unit = prefix([0.0; 3], 2, [1.0; 3]);
        assert_eq!(
            packed_vertex(&unit, vertex([0xFF_FFFF, 0, 0])),
            [16_777_215.0, 0.0, 0.0]
        );
        assert_eq!(
            packed_vertex(&unit, vertex([0, 0xFF_FFFF, 0])),
            [0.0, 16_777_215.0, 0.0]
        );
        assert_eq!(
            packed_vertex(&unit, vertex([0, 0, 0xFFFF])),
            [0.0, 0.0, 65_535.0]
        );
    }

    #[test]
    fn the_stride_field_keeps_the_winding_flag_apart() {
        assert_eq!(stride(8), (8, false));
        assert_eq!(stride(0x8008), (8, true));
    }
}
