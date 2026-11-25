//! Rehydrates a dehydrated XDXR bottom-level structure with
//! [`victory_formats::xdxr::rehydrate`], to compare with another
//! implementation (the state's `tools/bvh_rehydrate.py`). The input starts at
//! the structure's header; each geometry is a file of float3 vertices, a
//! triangle list. Local data only: nothing here reads the title's packs.
//! usage: cargo run -p victory-formats --example xdxr_rehydrate -- <in.bin> <out.bin> <vb>...

use victory_formats::xdxr::{Mesh, rehydrate, validate_runtime};

struct List(Vec<[f32; 3]>);

impl Mesh for List {
    fn triangle(&self, prim: u32) -> Option<[u32; 3]> {
        (3 * prim as usize + 2 < self.0.len()).then(|| [3 * prim, 3 * prim + 1, 3 * prim + 2])
    }
    fn vertex(&self, i: u32) -> Option<[f32; 3]> {
        self.0.get(i as usize).copied()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let src = std::fs::read(&args[0]).expect("read the structure");
    let meshes: Vec<List> = args[2..]
        .iter()
        .map(|p| {
            let b = std::fs::read(p).expect("read a geometry");
            List(
                b.chunks_exact(12)
                    .map(|v| {
                        std::array::from_fn(|k| {
                            f32::from_le_bytes(v[4 * k..4 * k + 4].try_into().unwrap())
                        })
                    })
                    .collect(),
            )
        })
        .collect();
    let refs: Vec<&dyn Mesh> = meshes.iter().map(|m| m as &dyn Mesh).collect();
    let started = std::time::Instant::now();
    let out = rehydrate(&src, &refs).expect("rehydrate");
    let took = started.elapsed();
    let problems = validate_runtime(&out);
    std::fs::write(&args[1], &out).expect("write");
    println!(
        "{}: {} bytes in {:.2} ms; {} structure problems{}",
        args[0],
        out.len(),
        took.as_secs_f64() * 1e3,
        problems.len(),
        problems
            .first()
            .map(|p| format!(" (first: {p})"))
            .unwrap_or_default()
    );
}
