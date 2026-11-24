//! Checks [`victory_formats::geometry`] against `VICTORY_BVH_DUMP` files
//! (local game data, never committed): every packed index below its vertex
//! count, the triangle count as declared, and, for structures without
//! geometry transforms, the decoded vertices filling the header's bounds.
//! usage: cargo run -p victory-formats --example bvh_dump_check -- <dump.bin>...

use victory_formats::geometry::{
    PACKED_INDICES, PACKED_VERTICES, VERTEX_PREFIX, packed_triangles, packed_vertex, stride,
};

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn f32_at(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn main() {
    let (mut geoms, mut bad, mut fitted, mut transformed) = (0, 0, 0, 0);
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).expect("read");
        let mut recs = Vec::new();
        let mut at = 0;
        while at < data.len() {
            let (tag, n) = (u32_at(&data, at), u32_at(&data, at + 12) as usize);
            recs.push((tag, data[at + 16..at + 16 + n].to_vec()));
            at += 16 + n;
        }
        let head = &recs.iter().find(|r| r.0 == 1).unwrap().1;
        let descs = &recs.iter().find(|r| r.0 == 3).unwrap().1;
        let ibs: Vec<&Vec<u8>> = recs.iter().filter(|r| r.0 == 4).map(|r| &r.1).collect();
        let vbs: Vec<&Vec<u8>> = recs.iter().filter(|r| r.0 == 5).map(|r| &r.1).collect();
        let lo: [f32; 3] = std::array::from_fn(|k| f32_at(head, 0x110 + 4 * k));
        let hi: [f32; 3] = std::array::from_fn(|k| f32_at(head, 0x11C + 4 * k));
        let (mut vlo, mut vhi, mut any_xf) = ([f32::MAX; 3], [f32::MIN; 3], false);
        for (g, (ib, vb)) in ibs.iter().zip(&vbs).enumerate() {
            let d = &descs[56 * g..56 * g + 56];
            let (xf, ixf, vf, ic, vc, vs) = (
                u64_at(d, 8),
                u32_at(d, 16),
                u32_at(d, 20),
                u32_at(d, 24),
                u32_at(d, 28),
                u64_at(d, 48),
            );
            if ixf != PACKED_INDICES || vf != PACKED_VERTICES || ib.len() < 12 {
                continue;
            }
            geoms += 1;
            any_xf |= xf != 0;
            let (step, flip) = stride(vs);
            let tris = match packed_triangles(ib, flip) {
                Ok(t) => t,
                Err(e) => {
                    println!("{path} g{g}: {e}");
                    bad += 1;
                    continue;
                }
            };
            let top = tris.iter().flatten().copied().max().unwrap_or(0);
            if tris.len() as u32 != ic / 3 || top >= vc {
                println!(
                    "{path} g{g}: {} triangles of {} declared, largest index {top} of {vc}",
                    tris.len(),
                    ic / 3
                );
                bad += 1;
                continue;
            }
            let prefix: &[u8; VERTEX_PREFIX] = vb[..VERTEX_PREFIX].try_into().unwrap();
            for i in 0..vc as usize {
                let at = VERTEX_PREFIX + step as usize * i;
                let p = packed_vertex(prefix, vb[at..at + 8].try_into().unwrap());
                for k in 0..3 {
                    vlo[k] = vlo[k].min(p[k]);
                    vhi[k] = vhi[k].max(p[k]);
                }
            }
        }
        if any_xf {
            transformed += 1;
            continue;
        }
        let fits = (0..3).all(|k| (vlo[k] - lo[k]).abs() < 2e-3 && (vhi[k] - hi[k]).abs() < 2e-3);
        println!(
            "{path}: vertices {vlo:?}..{vhi:?}, header {lo:?}..{hi:?}: {}",
            if fits { "fit" } else { "DIFFER" }
        );
        fitted += usize::from(fits);
    }
    println!(
        "{geoms} packed geometries, {bad} bad; {fitted} structures fit their bounds, {transformed} have transforms (not checked)"
    );
}
