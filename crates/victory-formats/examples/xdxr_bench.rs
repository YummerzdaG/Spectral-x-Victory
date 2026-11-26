//! Times the bottom-level builder on a made-up mesh (a bumpy sphere whose
//! bumps move with a phase, like a skinned mesh between frames): a full
//! build of every pose, and a build of every pose in the order of the first
//! pose's tree. Prints nanoseconds per triangle and, as a measure of the
//! trees' quality, the summed surface area of the nodes' boxes.
//! usage: cargo run --profile diag -p victory-formats --example xdxr_bench -- [triangles] [poses]

use std::time::Instant;
use victory_formats::xdxr::{
    Triangle, build_blas, build_blas_in, build_blas_into, f32_at, u32_at, validate_runtime,
};

fn mesh(n: usize, phase: f32) -> Vec<Triangle> {
    let cols = ((n / 2) as f32).sqrt().ceil().max(1.0) as usize;
    let rows = (n / 2).div_ceil(cols).max(1);
    let p = |r: usize, c: usize| {
        let u = r as f32 / rows as f32 * std::f32::consts::PI;
        let v = c as f32 / cols as f32 * std::f32::consts::TAU;
        let bump = 1.0 + 0.15 * (5.0 * u + phase).sin() * (7.0 * v + 2.0 * phase).cos();
        [
            bump * u.sin() * v.cos() + 0.3 * phase.sin() * u.cos(),
            bump * u.cos(),
            bump * u.sin() * v.sin() + 0.3 * phase.cos() * u.cos(),
        ]
    };
    let mut out = Vec::with_capacity(n);
    'all: for r in 0..rows {
        for c in 0..cols {
            let quad = [p(r, c), p(r + 1, c), p(r + 1, c + 1), p(r, c + 1)];
            for v in [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]] {
                if out.len() == n {
                    break 'all;
                }
                out.push(Triangle {
                    v,
                    geometry: 0,
                    flags: 1,
                    primitive: out.len() as u32,
                });
            }
        }
    }
    out
}

/// The summed surface area of every inner node's child boxes.
fn area(b: &[u8]) -> f64 {
    let nodes_off = u32_at(b, 40) as usize;
    let mut sum = 0.0;
    let mut at = nodes_off;
    while at + 128 <= b.len() {
        for s in 0..4 {
            if u32_at(b, at + 4 * s) == u32::MAX {
                continue;
            }
            let lo: [f32; 3] = std::array::from_fn(|k| f32_at(b, at + 16 + 24 * s + 4 * k));
            let hi: [f32; 3] = std::array::from_fn(|k| f32_at(b, at + 28 + 24 * s + 4 * k));
            let d: [f64; 3] = std::array::from_fn(|k| f64::from((hi[k] - lo[k]).max(0.0)));
            sum += 2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0]);
        }
        at += 128;
    }
    sum
}

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let n = args.first().copied().unwrap_or(5500);
    let poses = args.get(1).copied().unwrap_or(200);
    let meshes: Vec<Vec<Triangle>> = (0..poses).map(|f| mesh(n, f as f32 * 0.05)).collect();
    let per = |t: Instant| t.elapsed().as_nanos() as f64 / (n * poses) as f64;

    let started = Instant::now();
    let mut full_area = 0.0;
    let mut bytes = 0;
    for m in &meshes {
        let out = build_blas(m).expect("a structure");
        bytes = out.len();
        full_area += area(&out);
        std::hint::black_box(&out);
    }
    let full = per(started);

    let (first, order) = build_blas_in(&meshes[0], None).expect("a structure");
    assert!(validate_runtime(&first).is_empty());
    let started = Instant::now();
    let mut kept_area = 0.0;
    let mut last = Vec::new();
    for m in &meshes {
        let (out, _) = build_blas_in(m, Some(&order)).expect("a structure");
        kept_area += area(&out);
        last = out;
    }
    let kept = per(started);
    let started = Instant::now();
    let mut spare = Vec::new();
    for m in &meshes {
        let (out, _) = build_blas_into(m, Some(&order), spare).expect("a structure");
        std::hint::black_box(&out);
        spare = out;
    }
    let again = per(started);
    let problems = validate_runtime(&last);
    // The measure itself costs time in both loops alike; take it out.
    let started = Instant::now();
    for _ in 0..poses {
        std::hint::black_box(area(&last));
    }
    let measure = per(started);
    println!(
        "{n} triangles, {poses} poses, {bytes} bytes a structure: full build {:.1} ns/triangle, in the first pose's order {:.1} ns/triangle (the area measure took {measure:.1} of each), in that order into a buffer used again {again:.1}; box area kept order / full = {:.3}; problems in the last kept-order structure: {}",
        full - measure,
        kept - measure,
        kept_area / full_area,
        problems.len()
    );
}
