//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it; and programs in the
//! paired form (one host wave for each console wave, two lanes a thread: `super::paired`),
//! whose LDS, lane reads and masks cross the halves without barriers, checked against what
//! the console's 64 lanes compute. Lowered, validated by `dxil.dll` when present, and run on
//! the host GPU when it takes waves of 32 (WARP's are 4 lanes: neither form runs there).

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    native_with(body, wave64, threads, 0)
}

/// [`native_of`] with `lds` bytes of LDS (512-byte granules).
fn native_with(body: &[u32], wave64: bool, threads: u32, lds: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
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
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | lds.div_ceil(512) << 15, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        half_views: lowered.half_views,
    })
}

/// 64 threads in one console wave: thread t holds the 16-bit float with bits 0x3C00 + 37 t
/// (1.0 and up, with odd mantissas, so that additions round); all of them store the wave's sum
/// (`WaveActiveSum` of halves) to dword 0. With the console's sum (its tree) and the terms'
/// sum added in a row, which differs from it.
fn half_sum_program() -> (NativeProgram, u16, u16) {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    (native(&words), tree[0], in_a_row)
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    let (native, tree, in_a_row) = half_sum_program();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    assert_ne!(tree, in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree), "tree {tree:#x}, in a row {in_a_row:#x}");
    eprintln!("ran on the hardware device: the sum {tree:#x} of the console's tree");
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    whole_uav(shader, constants, 1).map(|out| out[0])
}

/// As [`on_the_card`], and gives the first `dwords` dwords of the UAV.
fn whole_uav(shader: &HostShader, constants: [u32; 2], dwords: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0].clone())
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// Fork pull request #646 (mynzjerko): a spilled 64-thread wave64 compute program, as the
/// structure builder's, dispatched by a `DispatchX` that counts threads
/// (`USER_DISPATCH_THREADS`). It stores `(bit count of EXEC on entry, wave OR of
/// 1 << (lane >> 1))` at `uav[lane * 2..]` from every lane. The threads at or past the count
/// must store nothing and count in neither; 0 is no count (all 64). On a host of 64-lane
/// waves they leave at entry; on one of 32 (both halves exchange) they stay, left out of the
/// ballot, the reduction and the store, and no barrier hangs with an empty upper half.
#[test]
fn threads_past_a_dispatch_x_count_do_nothing() {
    let mut words = vec![
        // The spilled table's descriptor-table offset (user data 16) from s[0:1] + 0.
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        0x3D << 26 | 4 << 6 | 1,
        125 << 25,   // s_load_dword s4, s[2:3], 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBE86_107E, // s_bcnt1_i32_b64 s6, exec
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0 (8 bytes a lane)
        0x7E04_0206, // v_mov_b32 v2, s6
        0x7E06_0207, // v_mov_b32 v3, s7
        0x38 << 26 | 0x1D << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 2 << 8 | 1, // buffer_store_dwordx2 v[2:3], v1, s[8:11], 0 offen
        S_ENDPGM,
    ]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1, // s[0:1]: the spilled table's pointer
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    assert!(crate::spill::is_spilled(&native));
    let p = crate::spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).ok();
    let counts = RootType::Other(super::USER_DISPATCH_THREADS);
    for host_wave in [64u32, 32] {
        let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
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
        });
        lower::TEST_HOST_WAVE.set(was);
        let lowered = lowered.unwrap_or_else(|e| panic!("lower (waves of {host_wave}): {e}"));
        assert!(
            lowered.user_data.iter().any(|u| u.root == counts && u.dword == 0),
            "waves of {host_wave}: the program does not take the thread count of x"
        );
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: lowered.half_views,
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).unwrap_or_else(|e| panic!("DXIL validation failed (waves of {host_wave}): {e}"));
        }
        let Some(host) = host.as_ref() else { continue };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take the waves-of-{host_wave} form; not run");
            continue;
        };
        // (count, threads that run, their wave OR: bits 0..ceil(n / 2))
        for (count, active, or) in [(45u32, 45usize, 0x007F_FFFFu32), (1, 1, 1), (0, 64, u32::MAX)] {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in shader.user_data.iter().filter(|u| u.root == counts && u.dword == 0) {
                ud[u.index as usize] = count;
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(128)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed (waves of {host_wave}, count {count}): {e}"));
            for lane in 0..64 {
                let got = (out[0][lane * 2], out[0][lane * 2 + 1]);
                let expected = if lane < active { (active as u32, or) } else { (0, 0) };
                assert_eq!(got, expected, "waves of {host_wave}, count {count}, lane {lane}");
            }
        }
        eprintln!("ran on the hardware device (waves of {host_wave}): counts 45, 1 and none exact");
    }
}

/// A wave64 program of 128 threads (two console waves) that leaves early when no lane of its
/// wave is below s0, as the console's compiler does when the end of the program is too far for
/// a branch: `s_cbranch_execnz` over a far jump to the end. `extra` are words that go into the
/// far jump's block before it, and `work_at_end` puts an instruction between the jump's target
/// and the end of the program. Then the gate: every thread stores 1, or 2 when some lane of its
/// console wave that is still running has the thread number s1 (the lanes that fail a test).
fn far_early_out(extra: &[u32], work_at_end: bool) -> NativeProgram {
    let gate = [
        0x7D84_0001, // v_cmp_eq_u32 vcc, s1, v0
        0xBE90_106A, // s_bcnt1_i32_b64 s16, vcc
        0xBF06_8010, // s_cmp_eq_u32 s16, 0
        0x8511_8281, // s_cselect_b32 s17, 1, 2
        0x7E02_0211, // v_mov_b32 v1, s17
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 1 << 8 | 2, // buffer_store_dword v1, v2, s[8:11], 0 offen
    ];
    let jump = [
        0xBE8E_1F00, // s_getpc_b64 s[14:15]
        0x800E_FF0E,
        4 * (4 + gate.len() as u32), // s_add_u32 s14, s14, the way to the end
        0x820F_800F, // s_addc_u32 s15, s15, 0
        0xBE80_200E, // s_setpc_b64 s[14:15]
    ];
    let mut words = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF89_0000 | (extra.len() + jump.len()) as u32, // s_cbranch_execnz over the jump
    ];
    words.extend_from_slice(extra);
    words.extend_from_slice(&jump);
    words.extend_from_slice(&gate);
    if work_at_end {
        words.push(0x7E06_0281); // v_mov_b32 v3, 1
    }
    native_of(&words, true, 128)
}

fn branches_named(p: &ir::Program, name: &str) -> usize {
    p.blocks.iter().filter(|b| b.insts.last().is_some_and(|i| i.name() == name)).count()
}

/// What the gate of [`far_early_out`] stores in each of 128 threads.
fn gate_expected(below: u32, failing: u32) -> Vec<u32> {
    (0..128u32)
        .map(|t| {
            let some_fail = failing < below && failing / 64 == t / 64;
            match (t < below, some_fail) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            }
        })
        .collect()
}

#[test]
fn a_far_early_out_is_left_out_and_the_gate_counts_the_lanes_of_both_halves() {
    let native = far_early_out(&[], false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1);
    lower::take_needs();
    let kept = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&kept, Err(ShaderError::Unsupported { what, .. }) if what.ends_with("where not every lane runs")),
        "{:?}",
        kept.err()
    );
    for (name, form) in [("early-outs", ir::without_early_outs(&p)), ("skips", ir::without_skips(&p, false))] {
        let form = form.unwrap_or_else(|| panic!("without {name}: the far early-out stays"));
        assert_eq!(branches_named(&form, "s_cbranch_execnz"), 0, "without {name}");
    }
    let form = ir::without_early_outs(&p).expect("left out");
    let shader = lowered(&native, &form, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (threads below s0 are in bounds; the one thread s1 fails the test) A failing thread of the
    // upper half gives 2 to the lower half's threads as well, and a failing thread out of
    // bounds counts for nothing
    for (below, failing) in [(128u32, 40u32), (128, 100), (128, 63), (40, 50), (40, 10), (33, 32), (1, 0), (0, 5)] {
        let Some(got) = whole_uav(&shader, [below, failing], 128) else { return };
        assert_eq!(got, gate_expected(below, failing), "{below} threads in bounds, thread {failing} fails");
    }
    eprintln!("ran on the hardware device: the gate's count over both halves of each console wave");
}

#[test]
fn a_far_jump_that_does_work_is_not_an_early_out() {
    // work in the jump's block, and work between the jump's target and the end
    for (name, native) in [
        ("work in the jump", far_early_out(&[0xBE94_0385], false)), // s_mov_b32 s20, 5
        ("work at the target", far_early_out(&[], true)),
    ] {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1, "{name}");
        assert!(ir::without_early_outs(&p).is_none(), "{name}");
        assert!(ir::without_skips(&p, false).is_none(), "{name}");
        assert!(ir::without_skips(&p, true).is_none(), "{name}");
    }
}

/// `if (t < s0) { park s[20:21]; if (s1 == 0) {..} else {..}; take it back }` and a read of
/// s[20:21] after the join, as the console's compiler leaves a parked scalar across an inner
/// branch. `then` is the inner branch's first arm; the second one leaves the parked scalar alone.
fn parked_across_an_inner_branch(then: u32) -> ir::Program {
    let body = [
        0xBE96_0414, // s_mov_b64 s[22:23], s[20:21]
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0002, // s_cbranch_scc1 to the second arm
        then,
        0xBF82_0001, // s_branch to the join
        0xBE98_0382, // s_mov_b32 s24, 2
        0xBE94_0416, // s_mov_b64 s[20:21], s[22:23]
    ];
    let mut words = vec![
        0xBE94_0406, // s_mov_b64 s[20:21], s[6:7]
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | body.len() as u32, // s_cbranch_execz past the body
    ];
    words.extend_from_slice(&body);
    words.extend_from_slice(&[
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_0214, // v_mov_b32 v1, s20
    ]);
    let native = native(&words);
    ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build")
}

#[test]
fn a_skip_whose_parked_scalars_pass_an_inner_branch_unchanged_is_left_out() {
    let p = parked_across_an_inner_branch(0xBE96_0314); // s_mov_b32 s22, s20
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    // (s22 comes back through a phi of the inner join whose two arguments are copies of one
    // value: only `deep` follows it)
    assert!(ir::without_skips(&p, false).is_none());
    let deep = ir::without_skips(&p, true).expect("left out");
    assert_eq!(branches_named(&deep, "s_cbranch_execz"), 0);
}

#[test]
fn a_skip_whose_parked_scalar_an_inner_branch_changes_is_kept() {
    let p = parked_across_an_inner_branch(0xBE96_0387); // s_mov_b32 s22, 7
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    assert!(ir::without_skips(&p, false).is_none());
    assert!(ir::without_skips(&p, true).is_none());
}

/// `v_writelane_b32 vN, sX, K`.
fn writelane(n: u32, x: u32, lane: u32) -> Vec<u32> {
    vec![0xD761_0000 | n, (128 + lane) << 9 | x]
}

/// `v_readlane_b32 sX, vN, K`.
fn readlane(x: u32, n: u32, lane: u32) -> Vec<u32> {
    vec![0xD760_0000 | x, (128 + lane) << 9 | (256 + n)]
}

fn parked(words: &[Vec<u32>]) -> ir::Program {
    let native = native(&words.concat());
    ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build")
}

fn instructions<'a>(p: &'a ir::Program, name: &str) -> Vec<&'a ir::Inst> {
    p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == name).collect()
}

fn regs<T>(of: &[(ir::Reg, T)]) -> Vec<ir::Reg> {
    of.iter().map(|r| r.0).collect()
}

#[test]
fn a_pair_parked_in_lanes_that_hold_other_scalars_elsewhere_moves_as_a_pair() {
    // s[20:21] goes into lanes 4 and 5 of v10 and comes back into s[22:23]; later lane 4
    // holds s30 for a while: no lane of the two is the pair's alone
    let p = parked(&[
        writelane(10, 20, 4),
        writelane(10, 21, 5),
        vec![0x7E04_0281], // v_mov_b32 v2, 1
        readlane(22, 10, 4),
        readlane(23, 10, 5),
        writelane(10, 30, 4),
        readlane(31, 10, 4),
    ]);
    let wide = instructions(&p, "s_mov_b64");
    let [save, restore] = wide[..] else { panic!("one pair save and one pair restore: {} moves", wide.len()) };
    assert_eq!(regs(&save.reads), [ir::Reg::S(20), ir::Reg::S(21)]);
    assert_eq!(regs(&restore.writes), [ir::Reg::S(22), ir::Reg::S(23)]);
    assert_eq!(regs(&restore.reads), regs(&save.writes));
    // the single scalar has its own lane register, not the pair's
    let narrow = instructions(&p, "s_mov_b32");
    let lone_save = narrow.iter().find(|i| regs(&i.reads) == [ir::Reg::S(30)]).expect("the save of s30");
    let lone_restore = narrow.iter().find(|i| regs(&i.writes) == [ir::Reg::S(31)]).expect("the restore into s31");
    assert_eq!(regs(&lone_restore.reads), regs(&lone_save.writes));
    assert!(regs(&lone_save.writes).iter().all(|r| !regs(&save.writes).contains(r)));
}

#[test]
fn a_parked_pair_another_save_or_restore_shares_stays_two_scalars() {
    let cases = [
        (
            "a lone restore of the lane",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
                readlane(24, 10, 4),
            ],
        ),
        (
            "another save of the lane on one path to the restore",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                vec![0xBF06_8001, 0xBF85_0002], // s_cmp_eq_u32 s1, 0 and s_cbranch_scc1 over the save
                writelane(10, 30, 4),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
            ],
        ),
    ];
    for (name, words) in cases {
        let p = parked(&words);
        assert!(instructions(&p, "s_mov_b64").is_empty(), "{name}");
        assert!(!instructions(&p, "s_mov_b32").is_empty(), "{name}");
    }
}

// ---- the paired form: a host wave of 32 for each console wave, two lanes a thread ----

// Operands as the hardware numbers them: SGPR n is n, VCC 106 (its high dword 107), EXEC 126,
// an inline integer n 128 + n (-1: 193), a literal (the next dword) 255, VGPR n 256 + n.
const VCC: u32 = 106;
const EXEC: u32 = 126;
const LIT: u32 = 255;

const fn v(n: u32) -> u32 {
    256 + n
}

const fn k(n: u32) -> u32 {
    128 + n
}

const fn sop1(op: u32, sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | src0
}

const fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | src1 << 8 | src0
}

/// A branch by `imm` dwords from the next instruction (or `s_barrier`, `imm` 0).
const fn sopp(op: u32, imm: i16) -> u32 {
    0xBF80_0000 | op << 16 | imm as u16 as u32
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}

const fn vop3(op: u32, dst: u32, src0: u32, src1: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | dst, src0 | src1 << 9]
}

const fn ds(op: u32, vdst: u32, addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [0xD800_0000 | op << 18 | offset, vdst << 24 | data << 8 | addr]
}

/// `buffer_store_dword v<data>, v<addr>, s[8:11], 0 offen offset:<offset>`
const fn store(data: u32, addr: u32, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x8002_0000 | data << 8 | addr]
}

/// `v<regs>` stored as each thread's dwords of the UAV, the thread's index (v0) times 16 on.
fn stores(regs: [u32; 4]) -> Vec<u32> {
    let mut w = vec![vop2(0x1A, 15, k(4), 0)]; // v_lshlrev_b32 v15, 4, v0
    for (n, r) in regs.into_iter().enumerate() {
        w.extend(store(r, 15, 4 * n as u32));
    }
    w
}

/// `native` in the paired form on a host of 32-lane waves, validated by `dxil.dll` when
/// present. Where no other form gives the host the program (each still asks for 64-lane
/// waves, or fails), it is also what [`super::emit`] gives it.
fn paired(native: &NativeProgram) -> HostShader {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = super::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let pairs = super::TEST_PAIRS.replace(Some(1));
    let others = super::emit_forms(&c, native, &p, &st, &io, &res);
    let shader = super::paired(&c, native, &p, &io, &res);
    let chosen = super::emit(&c, native, &p, &st, &io, &res);
    super::TEST_PAIRS.set(pairs);
    lower::TEST_HOST_WAVE.set(was);
    let (shader, wave) = shader.expect("the paired form");
    assert_eq!(wave, Some(32));
    if !matches!(others, Ok((_, wave)) if wave != Some(64)) {
        assert_eq!(chosen.expect("emit").dxil, shader.dxil, "emit's choice");
    }
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// `shader` on the hardware device: one group, root constants `s0..s3`, a raw UAV of `dwords`
/// zeroed dwords, which come back; None (and a line) without a device that takes it.
fn run_paired(shader: &HostShader, constants: [u32; 4], dwords: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=3) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let mut out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out.swap_remove(0))
}

/// Panics at the first dword of `got` that is not the console's (`want`), naming the thread
/// and which of its four dwords.
fn same_as_console(got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len());
    if let Some(n) = (0..want.len()).find(|&n| got[n] != want[n]) {
        panic!("thread {}, dword {}: {:#x}, the console's {:#x}", n / 4, n % 4, got[n], want[n]);
    }
}

/// One console wave of 64 threads with 256 bytes of LDS. The even lanes write their dword in
/// one arm of a per-lane branch; the odd lanes theirs in the other arm, then, in that arm and
/// with no barrier, read their mirror lane's (63 - n, an even lane's); the even lanes read
/// theirs (an odd lane's) after the join. Then lanes 5 and 40 are read (`v_readlane_b32`), the
/// lanes holding more than 250 are counted (`s_bcnt1_i32_b64` of the compare's mask) and
/// counted below each lane (`v_mbcnt_lo/hi`): each of these takes lanes of both halves.
#[test]
fn paired_lanes_share_lds_and_lanes_across_halves_without_barriers() {
    let mut w = vec![vop2(0x1A, 1, k(2), 0)]; // v_lshlrev_b32 v1, 2, v0: this lane's dword
    w.extend(vop3(0x169, 2, v(0), k(7))); // v_mul_lo_u32 v2, v0, 7
    w.extend([
        vop2(0x26, 5, k(63), 0), // v_sub_nc_u32 v5, 63, v0: the mirror lane
        vop2(0x1A, 5, k(2), 5),  // v_lshlrev_b32 v5, 2, v5: its dword
        vop2(0x1B, 3, k(1), 0),  // v_and_b32 v3, 1, v0
        vopc(0xC2, k(0), 3),     // v_cmp_eq_u32 vcc, 0, v3: the even lanes
        sop1(0x24, 12, VCC),     // s_and_saveexec_b64 s[12:13], vcc
        sopp(0x08, 4),           // s_cbranch_execz past the even lanes' arm
        vop2(0x25, 4, LIT, 2),   // v_add_nc_u32 v4, 100, v2
        100,
    ]);
    w.extend(ds(0x0D, 0, 1, 4, 0)); // ds_write_b32 v1, v4
    w.extend([
        sop2(0x15, EXEC, 12, EXEC), // s_andn2_b64 exec, s[12:13], exec: the odd lanes
        sopp(0x08, 6),              // s_cbranch_execz past their arm
        vop2(0x25, 4, LIT, 2),      // v_add_nc_u32 v4, 200, v2
        200,
    ]);
    w.extend(ds(0x0D, 0, 1, 4, 0)); // ds_write_b32 v1, v4
    w.extend(ds(0x36, 6, 5, 0, 0)); // ds_read_b32 v6, v5: an even lane's, from the other arm
    w.extend([
        sop1(0x04, EXEC, 12), // s_mov_b64 exec, s[12:13]
        sop1(0x24, 12, VCC),  // s_and_saveexec_b64 s[12:13], vcc: the even lanes again
    ]);
    w.extend(ds(0x36, 6, 5, 0, 0)); // ds_read_b32 v6, v5: an odd lane's
    w.push(sop1(0x04, EXEC, 12)); // s_mov_b64 exec, s[12:13]
    w.extend(vop3(0x360, 14, v(6), k(5))); // v_readlane_b32 s14, v6, 5
    w.extend(vop3(0x360, 15, v(6), k(40))); // v_readlane_b32 s15, v6, 40
    w.extend([
        sop2(0x00, 14, 14, 15), // s_add_u32 s14, s14, s15
        vopc(0xC1, LIT, 6),     // v_cmp_lt_u32 vcc, 250, v6
        250,
        sop1(0x10, 16, VCC), // s_bcnt1_i32_b64 s16, vcc
    ]);
    w.extend(vop3(0x365, 7, VCC, k(0))); // v_mbcnt_lo_u32_b32 v7, vcc_lo, 0
    w.extend(vop3(0x366, 7, VCC + 1, v(7))); // v_mbcnt_hi_u32_b32 v7, vcc_hi, v7
    w.extend([
        vop1(0x01, 9, 14),  // v_mov_b32 v9, s14
        vop1(0x01, 10, 16), // v_mov_b32 v10, s16
    ]);
    w.extend(stores([6, 9, 10, 7]));
    let shader = paired(&native_with(&w, true, 64, 256));
    // the console: lane n's dword is 7n + 100 (even n) or 7n + 200, and lane n reads 63 - n's
    let dword = |n: u32| 7 * n + if n.is_multiple_of(2) { 100 } else { 200 };
    let read: Vec<u32> = (0..64).map(|n| dword(63 - n)).collect();
    let big = (0..64).filter(|&n| read[n] > 250).fold(0u64, |m, n| m | 1 << n);
    assert!(big as u32 != 0 && big >> 32 != 0, "lanes of both halves counted");
    let want: Vec<u32> = (0..64)
        .flat_map(|n| [read[n], read[5] + read[40], big.count_ones(), (big & ((1 << n) - 1)).count_ones()])
        .collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(got) = run_paired(&shader, [0; 4], 256) else { return };
    same_as_console(&got, &want);
    eprintln!("ran on the hardware device: LDS, lane reads and masks across the halves as on the console");
}

/// Two console waves of 64 in a group of 128 (two host waves of 32, 512 bytes of LDS). In
/// each, lane 0 zeroes the wave's dword of LDS; every lane loops (lane & 3) + 1 + wave times,
/// adding its lane number to its sum and 1 to the wave's dword each round (`ds_add_u32`; the
/// loop's branch is the wave's: it goes round while some lane is left); after the loop each
/// lane reads the wave's total, with no barrier; lanes 40-63 read their first lane's sum
/// (`v_readfirstlane_b32`: lane 40, an upper lane), then lanes 20-63 (lane 20, a lower one,
/// though upper lanes have one too); past the barrier, each lane reads the other wave's total.
#[test]
fn paired_lanes_loop_apart_and_meet_the_other_wave_at_the_barrier() {
    let mut w = vec![
        vop2(0x16, 1, k(6), 0),  // v_lshrrev_b32 v1, 6, v0: the console wave
        vop2(0x1B, 2, k(63), 0), // v_and_b32 v2, 63, v0: the lane in it
        vop2(0x1A, 11, k(2), 1), // v_lshlrev_b32 v11, 2, v1: the wave's dword
        vop1(0x01, 12, k(0)),    // v_mov_b32 v12, 0
        sop1(0x04, 22, EXEC),    // s_mov_b64 s[22:23], exec
        vopc(0xD2, k(0), 2),     // v_cmpx_eq_u32 exec, 0, v2: lane 0
    ];
    w.extend(ds(0x0D, 0, 11, 12, 0)); // ds_write_b32 v11, v12
    w.extend([
        sop1(0x04, EXEC, 22),   // s_mov_b64 exec, s[22:23]
        vop2(0x1B, 3, k(3), 2), // v_and_b32 v3, 3, v2
        vop2(0x25, 3, k(1), 3), // v_add_nc_u32 v3, 1, v3
        vop2(0x25, 3, v(1), 3), // v_add_nc_u32 v3, v1, v3: the rounds
        vop1(0x01, 4, k(0)),    // v_mov_b32 v4, 0
        vop1(0x01, 13, k(1)),   // v_mov_b32 v13, 1
        sop1(0x04, 20, EXEC),   // s_mov_b64 s[20:21], exec
        vop2(0x25, 4, v(2), 4), // loop: v_add_nc_u32 v4, v2, v4
    ]);
    w.extend(ds(0x00, 0, 11, 13, 0)); // ds_add_u32 v11, v13
    w.extend([
        vop2(0x25, 3, 193, 3),       // v_add_nc_u32 v3, -1, v3
        vopc(0xC5, k(0), 3),         // v_cmp_ne_u32 vcc, 0, v3
        sop2(0x0F, EXEC, EXEC, VCC), // s_and_b64 exec, exec, vcc
        sopp(0x09, -7),              // s_cbranch_execnz loop
        sop1(0x04, EXEC, 20),        // s_mov_b64 exec, s[20:21]
    ]);
    w.extend(ds(0x36, 5, 11, 0, 0)); // ds_read_b32 v5, v11: the wave's total
    w.extend([
        sop1(0x04, 24, EXEC), // s_mov_b64 s[24:25], exec
        vopc(0xD1, k(39), 2), // v_cmpx_lt_u32 exec, 39, v2: lanes 40-63
        vop1(0x02, 6, v(4)),  // v_readfirstlane_b32 s6, v4
        sop1(0x04, EXEC, 24), // s_mov_b64 exec, s[24:25]
        vopc(0xD1, k(19), 2), // v_cmpx_lt_u32 exec, 19, v2: lanes 20-63
        vop1(0x02, 7, v(4)),  // v_readfirstlane_b32 s7, v4
        sop1(0x04, EXEC, 24), // s_mov_b64 exec, s[24:25]
        vop1(0x01, 6, 6),     // v_mov_b32 v6, s6
        vop1(0x01, 9, 7),     // v_mov_b32 v9, s7
        0xD400_0000 | 0x346 << 16 | 6, // v_lshl_add_u32 v6, v9, 16, v6
        v(9) | k(16) << 9 | v(6) << 18,
        sopp(0x0A, 0),            // s_barrier
        vop2(0x1D, 14, k(4), 11), // v_xor_b32 v14, 4, v11: the other wave's dword
    ]);
    w.extend(ds(0x36, 7, 14, 0, 0)); // ds_read_b32 v7, v14
    w.extend(stores([4, 5, 6, 7]));
    let shader = paired(&native_with(&w, true, 128, 512));
    let rounds = |wave: u32, lane: u32| (lane & 3) + 1 + wave;
    let total = |wave: u32| (0..64).map(|lane| rounds(wave, lane)).sum::<u32>();
    let first = |wave: u32, lane: u32| lane * rounds(wave, lane);
    let want: Vec<u32> = (0..128)
        .flat_map(|t| {
            let (wave, lane) = (t / 64, t % 64);
            [first(wave, lane), total(wave), first(wave, 20) << 16 | first(wave, 40), total(1 - wave)]
        })
        .collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(got) = run_paired(&shader, [0; 4], 512) else { return };
    same_as_console(&got, &want);
    eprintln!("ran on the hardware device: two console waves, their loops and LDS as on the console");
}

/// One console wave: `ds_bpermute_b32` from the mirror lane; a DPP row shift whose row mask
/// leaves rows 0 and 3 alone (rows 2 and 3 are lanes 32-63: rows are counted in console lanes); a
/// `ds_swizzle_b32` swapping the two 16-lane rows of each 32 lanes; `v_writelane_b32` of s0
/// into lane 45.
#[test]
fn paired_lanes_permute_shift_and_write_lanes_of_both_halves() {
    let mut w = vop3(0x169, 1, v(0), k(3)).to_vec(); // v_mul_lo_u32 v1, v0, 3
    w.extend([
        vop2(0x25, 1, k(1), 1),  // v_add_nc_u32 v1, 1, v1
        vop2(0x26, 2, k(63), 0), // v_sub_nc_u32 v2, 63, v0
        vop2(0x1A, 2, k(2), 2),  // v_lshlrev_b32 v2, 2, v2: the mirror lane's address
    ]);
    w.extend(ds(0xB3, 3, 2, 1, 0)); // ds_bpermute_b32 v3, v2, v1
    w.extend([
        vop1(0x01, 4, LIT), // v_mov_b32 v4, 1000
        1000,
        vop1(0x01, 4, 0xFA), // v_mov_b32 v4, v1 row_shr:1 row_mask:0x6 bank_mask:0xf
        0x6 << 28 | 0xF << 24 | 0x111 << 8 | 1,
    ]);
    w.extend(ds(0x35, 5, 1, 0, 0x401F)); // ds_swizzle_b32 v5, v1 offset:swizzle(BITMASK_PERM, xor 16)
    w.push(vop1(0x01, 6, v(0))); // v_mov_b32 v6, v0
    w.extend(vop3(0x361, 6, 0, k(45))); // v_writelane_b32 v6, s0, 45
    w.extend(stores([3, 4, 5, 6]));
    let shader = paired(&native_with(&w, true, 64, 0));
    let s0 = 0xABCD_1234;
    let x = |n: u32| 3 * n + 1;
    let want: Vec<u32> = (0..64)
        .flat_map(|n| {
            let shifted = if matches!(n >> 4, 1 | 2) && n & 15 != 0 { x(n - 1) } else { 1000 };
            let swizzled = x(n & 32 | (n & 31) ^ 16);
            [x(63 - n), shifted, swizzled, if n == 45 { s0 } else { n }]
        })
        .collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(got) = run_paired(&shader, [s0, 0, 0, 0], 256) else { return };
    same_as_console(&got, &want);
    eprintln!("ran on the hardware device: permutes, row masks, swizzles and lane writes as on the console");
}

/// [`program`]'s wave OR inside a per-lane branch, in the paired form: the OR of both halves'
/// lanes, whichever take the branch; nothing stored when none does.
#[test]
fn paired_lanes_or_a_wave_inside_a_lane_branch() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        let shader = paired(&program(skip));
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let cases = [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1), (0, 0)];
        for (below, expected) in cases {
            let Some(got) = on_the_card(&shader, [below, 0]) else { return };
            assert_eq!(got, expected, "{name}: {below} threads in the branch");
        }
    }
    eprintln!("ran on the hardware device: the OR of both halves in every case");
}

/// One console wave of 64 threads, thread t holding the bit `1 << (t >> 1)`: the threads below
/// s0 OR theirs over the wave inside `if (t < s0) { ... }` ([`super::wave::WAVE_OR_V7_TO_S7`]
/// into s7, which holds 0x77 before), and every thread stores s7 after the branch: the wave's
/// OR, or 0x77 when no thread took the branch and the wave skipped it. A wave-wide value used
/// past a per-lane branch, as the title's tile classification and light clustering programs
/// use theirs: no form in two host waves takes it (they would meet inside the branch, and the
/// skip cannot be left out: s7 would no longer keep 0x77), and the approximate form, each host
/// wave a wave of its own, gives each half its own OR, 0x77 to the upper half while s0 <= 32.
/// The title's 39 such programs ran approximate; [`super::emit`] now gives the paired form.
#[test]
fn a_wave_value_used_past_a_lane_branch_takes_the_paired_form_not_an_approximate_one() {
    let mut w = vec![
        sop1(0x03, 7, LIT), // s_mov_b32 s7, 0x77
        0x77,
        vop1(0x01, 5, k(1)),    // v_mov_b32 v5, 1
        vop2(0x16, 6, k(1), 0), // v_lshrrev_b32 v6, 1, v0
        vop2(0x1A, 7, v(6), 5), // v_lshlrev_b32 v7, v6, v5
        vopc(0xC4, 0, 0),       // v_cmp_gt_u32 vcc, s0, v0
        sop1(0x24, 12, VCC),    // s_and_saveexec_b64 s[12:13], vcc
        sopp(0x08, 20),         // s_cbranch_execz past the OR
    ];
    w.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    w.extend([
        sop1(0x04, EXEC, 12), // s_mov_b64 exec, s[12:13]
        vop1(0x01, 8, 7),     // v_mov_b32 v8, s7
    ]);
    w.extend(stores([8, 7, 6, 0]));
    let native = native_with(&w, true, 64, 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = super::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let pairs = super::paired(&c, &native, &p, &io, &res);
    let mode = super::TEST_PAIRS.replace(Some(1));
    let chosen = super::emit(&c, &native, &p, &st, &io, &res);
    // (`last`, and unset: the paired form only where no other form takes the program)
    super::TEST_PAIRS.set(Some(2));
    let approximate = super::emit(&c, &native, &p, &st, &io, &res);
    super::TEST_PAIRS.set(Some(0));
    let unset = super::emit(&c, &native, &p, &st, &io, &res);
    super::TEST_PAIRS.set(mode);
    lower::TEST_HOST_WAVE.set(was);
    let (pairs, wave) = pairs.expect("the paired form");
    assert_eq!(wave, Some(32));
    let (chosen, approximate) = (chosen.expect("emit"), approximate.expect("an approximate form"));
    assert!(chosen.dxil == pairs.dxil, "emit's choice is not the paired form");
    assert!(approximate.dxil != pairs.dxil, "without the paired form, emit gives it anyway");
    assert!(unset.expect("an approximate form").dxil == approximate.dxil, "`last` changed a program that translates");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = chosen.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console: every thread stores the OR of the threads below s0, or 0x77 with none
    let want = |s0: u32| -> Vec<u32> {
        let or = (0..64u32).filter(|&t| t < s0).fold(0u32, |m, t| m | 1 << (t >> 1));
        let s7 = if s0 == 0 { 0x77 } else { or };
        (0..64u32).flat_map(|t| [s7, 1 << (t >> 1), t >> 1, t]).collect()
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for s0 in [64u32, 40, 33, 32, 10, 1, 0] {
        let Some(got) = run_paired(&chosen, [s0, 0, 0, 0], 256) else { return };
        same_as_console(&got, &want(s0));
    }
    // each half on its own: with s0 = 10 the upper half took no branch and kept 0x77
    let Some(halves) = run_paired(&approximate, [10, 0, 0, 0], 256) else { return };
    assert_eq!((want(10)[0], want(10)[4 * 40]), (0x1F, 0x1F));
    assert_eq!((halves[0], halves[4 * 40]), (0x1F, 0x77), "the approximate form's lanes 0 and 40");
    eprintln!("ran on the hardware device: the wave's OR past the branch in every lane, not each half's");
}

/// [`half_sum_program`] in the paired form: each half's tree over its 32 lanes, then the two
/// halves' sums, the console's last addition.
#[test]
fn paired_lanes_sum_halves_as_the_consoles_tree() {
    let (native, tree, _) = half_sum_program();
    let shader = paired(&native);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(got) = on_the_card(&shader, [0, 0]) else { return };
    assert_eq!(got, u32::from(tree));
    eprintln!("ran on the hardware device: the sum {tree:#x} of the console's tree");
}

/// One console wave of 64 threads counting the lanes below s0 in doubles, as the title's water
/// volumetrics count theirs (`water_shading:CS_TransmissionVolumetrics_Tiled`): 1.0 in the
/// lanes below s0 and +0.0 in the others, `v_add_f64` of each dword pair moved by DPP, by
/// `v_permlanex16` and from lane 32, the sum taken back as a float (`v_cvt_f32_f64`). In the
/// paired form the host wave sums its lower and its upper lanes and adds the two. The tree is
/// the one of #854's `a_wave_sum_of_doubles_is_the_consoles`, with a constant for each term.
#[test]
fn paired_lanes_sum_doubles_over_both_halves() {
    let mut words = vec![
        vop1(0x01, 29, k(0)), // v_mov_b32 v29, 0
        vop1(0x01, 30, LIT),  // v_mov_b32 v30, 0x3ff00000: v[29:30] is 1.0
        0x3FF0_0000,
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_046A, // s_mov_b64 s[12:13], vcc
        0xBE90_25C1, // s_or_saveexec_b64 s[16:17], -1
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0280, // v_mov_b32 v3, 0
        0x8792_100C, // s_and_b64 s[18:19], s[12:13], s[16:17]
        0xD501_0002,
        0x004A_3B02, // v_cndmask_b32 v2, v2, v29, s[18:19]
        0xD501_0003,
        0x004A_3D03, // v_cndmask_b32 v3, v3, v30, s[18:19]
    ];
    // v_mov_b32 v4, v2 / v5, v3 with each DPP pattern, then v_add_f64 v[2:3], v[4:5], v[2:3]
    for (code, dpp) in [(0xE9, 0xDE54_C100), (0xE9, 0x9360_1200), (0xE9, 0x0009_2400), (0xFA, 0xFF09_4000)] {
        words.extend([0x7E08_0200 | code, dpp | 2, 0x7E0A_0200 | code, dpp | 3, 0xD564_0002, 0x0002_0504]);
    }
    words.extend([
        0xD778_0004,
        0x0201_0102, // v_permlanex16_b32 v4, v2, 0, 0
        0xD778_0005,
        0x0201_0103, // v_permlanex16_b32 v5, v3, 0, 0
        0xD564_0002,
        0x0002_0504, // v_add_f64 v[2:3], v[4:5], v[2:3]
        0xD760_0012,
        0x0001_4102, // v_readlane_b32 s18, v2, 32
        0xD760_0013,
        0x0001_4103, // v_readlane_b32 s19, v3, 32
        0xD564_0002,
        0x0002_0412, // v_add_f64 v[2:3], s[18:19], v[2:3]
        0xD760_0012,
        0x0001_0102, // v_readlane_b32 s18, v2, 0
        0xD760_0013,
        0x0001_0103, // v_readlane_b32 s19, v3, 0
        0xBE94_0312, // s_mov_b32 s20, s18
        0xBE95_0313, // s_mov_b32 s21, s19
        0xBEFE_0410, // s_mov_b64 exec, s[16:17]
        0x7E00_1E14, // v_cvt_f32_f64 v0, s[20:21]
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    // the section leaves the dwords of a 64-bit float sum (in the registers and their copies)
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let dwords = (0..p.blocks.len())
        .flat_map(|b| super::wave::sections(&p, b).into_values())
        .flat_map(|s| s.shapes.into_values())
        .filter(|s| matches!(s, super::wave::Shape::ActiveF64(..)))
        .count();
    assert!(dwords >= 2, "{dwords} dwords of 64-bit sums");
    let shader = paired(&native);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for s0 in [64u32, 40, 33, 32, 1, 0] {
        let Some(got) = on_the_card(&shader, [s0, 0]) else { return };
        assert_eq!(f32::from_bits(got), s0 as f32, "the lanes below {s0}");
    }
    eprintln!("ran on the hardware device: the lanes below s0 counted in doubles over both halves");
}

/// The lens-flare scans' allocation (`lens_flares:CS_ScanMip1`, 0x5c0-0x61c): in a branch
/// of the lanes below s0, the first lane adds the wave's count times a size (s1) to a
/// counter, and each lane takes base + below × size with `v_mad_u32_u24`. That is the
/// idiom a host wave may run alone ([`super::idiom::wave_local`]): each half reserves its own
/// count's slots. The same with the count where the base goes is not.
#[test]
fn an_allocation_in_units_of_a_size_is_the_idiom() {
    let program = |base: u32| -> Vec<u8> {
        let words = [
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0016, // s_cbranch_execz past the allocation
            0xBE82_047E, // s_mov_b64 s[2:3], exec
            0xBE84_147E, // s_ff1_i32_b64 s4, exec
            0xD765_0004,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v4, -1, 0
            0xD766_0004,
            0x0002_08C1, // v_mbcnt_hi_u32_b32 v4, -1, v4: the lane
            0xBE86_047E, // s_mov_b64 s[6:7], exec
            0x7DA4_0804, // v_cmpx_eq_u32 exec, s4, v4: the first lane
            0xBE82_1002, // s_bcnt1_i32_b64 s2, s[2:3]: the count
            0x7E02_0201, // v_mov_b32 v1, s1: the size
            0x160A_0202, // v_mul_u32_u24 v5, s2, v1
            0x7E16_0280, // v_mov_b32 v11, 0
            0xE0C8_6000,
            0x8002_050B, // buffer_atomic_add v5, v11, s[8:11], 0 idxen glc
            0xBEFE_0406, // s_mov_b64 exec, s[6:7]
            0xD765_0004,
            0x0001_007E, // v_mbcnt_lo_u32_b32 v4, exec_lo, 0
            0xD766_0004,
            0x0002_087F, // v_mbcnt_hi_u32_b32 v4, exec_hi, v4: the lanes below
            0x7E0A_0505, // v_readfirstlane_b32 s5, v5: the base
            0xD543_0006,
            0x0002_0304 | base << 18, // v_mad_u32_u24 v6, v4, v1, s<base>
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            S_ENDPGM,
        ];
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    };
    let idiom = |code: &[u8]| {
        let p = ir::build(code, true, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        lower::wave_local(&p, &st)
    };
    // (the multiply-add base is only known with `VICTORY_WAVE_PAIRS=1`)
    assert!(idiom(&program(5)).is_err(), "known without the paired form");
    let mode = super::TEST_PAIRS.replace(Some(1));
    assert_eq!(idiom(&program(5)), Ok(()));
    assert!(idiom(&program(2)).is_err(), "the count as the base");
    super::TEST_PAIRS.set(mode);
}

// ---- a wave's lanes after a loop they leave in different rounds ----

/// A loop some lanes leave before others, in the shape the console's compiler gives one
/// (0x268-0x698 of the title's `water_shading:CS_TransmissionVolumetrics_GenerateTiles`, the
/// rounds over a tile's light slices): the round's test takes the lanes that are done out of
/// the mask of those still in the loop (`s[12:13]`), `s_cbranch_scc1` goes back while some lane
/// is left, to a latch that restores EXEC and falls into the header. A lane takes v7 + 1
/// rounds and counts them in v9; v10 is what it found (nothing: 0, from its own number, so
/// that no one knows before the loop). EXEC is kept in `s[20:21]` and put back after the loop.
/// `b64`: the masks of a wave64 program.
fn lane_loop(b64: bool) -> Vec<u32> {
    let (mov, and, andn2, saveexec) = if b64 { (0x04, 0x0F, 0x15, 0x24) } else { (0x03, 0x0E, 0x14, 0x3C) };
    let mut w = vec![
        vop1(0x01, 9, k(0)),  // v_mov_b32 v9, 0: the rounds taken
        sop1(0x03, 14, k(0)), // s_mov_b32 s14, 0: the round
        sop1(mov, 20, EXEC),  // s_mov_b64 s[20:21], exec
        sop1(mov, 12, EXEC),  // s_mov_b64 s[12:13], exec: the lanes still in the loop
        sopp(0x02, 2),        // s_branch into the loop, past its latch
    ];
    let latch = w.len() as i32;
    w.extend([
        sop2(and, EXEC, 22, 12),  // latch: s_and_b64 exec, s[22:23], s[12:13]
        sopp(0x00, 0),            // s_nop
        sop1(mov, 22, EXEC),      // header: s_mov_b64 s[22:23], exec
        vop2(0x25, 9, k(1), 9),   // v_add_nc_u32 v9, 1, v9
        vop2(0x16, 10, k(31), 0), // v_lshrrev_b32 v10, 31, v0
        sop1(mov, EXEC, 22),      // s_mov_b64 exec, s[22:23]
        sop2(0x02, 14, 14, k(1)), // s_add_i32 s14, s14, 1
    ]);
    w.extend(vop3(0xC4, 22, 14, v(7))); // v_cmp_gt_u32 s[22:23], s14, v7: done after its last round
    w.extend([
        sop1(saveexec, 22, 22),    // s_and_saveexec_b64 s[22:23], s[22:23]: EXEC = the lanes done
        sop2(andn2, 12, 12, EXEC), // s_andn2_b64 s[12:13], s[12:13], exec
    ]);
    w.push(sopp(0x05, (latch - w.len() as i32 - 1) as i16)); // s_cbranch_scc1 latch
    w.push(sop1(mov, EXEC, 20)); // s_mov_b64 exec, s[20:21]
    w
}

/// The lanes below s0 take a round more of [`lane_loop`] than the others (v7: 2 and 1).
fn rounds_by_lane() -> [u32; 4] {
    [
        vop1(0x01, 7, k(1)),    // v_mov_b32 v7, 1
        vop1(0x01, 8, k(2)),    // v_mov_b32 v8, 2
        vopc(0xC4, 0, 0),       // v_cmp_gt_u32 vcc, s0, v0: the lanes below s0
        vop2(0x01, 7, v(7), 8), // v_cndmask_b32 v7, v7, v8, vcc
    ]
}

fn count_of(p: &ir::Program, name: &str) -> usize {
    p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == name).count()
}

/// A 32-lane console wave whose lanes leave a loop in different rounds (the lanes below s0 a
/// round after the others), then count the wave: each lane stores the bit count of a mask made
/// after the loop (every lane is in it), the lanes of it below its own, and its rounds. On the
/// console the wave is one after the loop, whatever round a lane left in: 32, and the lane's
/// number.
fn a_count_after_a_lane_loop() -> NativeProgram {
    let mut w = rounds_by_lane().to_vec();
    w.extend(lane_loop(false));
    w.extend([
        vopc(0xD2, k(0), 10), // v_cmpx_eq_u32 exec, 0, v10: the lanes that found nothing (all)
        sop1(0x0F, 27, EXEC), // s_bcnt1_i32_b32 s27, exec_lo
    ]);
    w.extend(vop3(0x365, 6, EXEC, k(0))); // v_mbcnt_lo_u32_b32 v6, exec_lo, 0
    w.push(vop1(0x01, 5, 27)); // v_mov_b32 v5, s27
    w.extend(stores([5, 6, 9, 0]));
    native_of(&w, false, 32)
}

#[test]
fn lanes_that_leave_a_loop_in_different_rounds_are_one_wave_after_it() {
    let native = a_count_after_a_lane_loop();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    for name in ["s_cbranch_scc1", "s_and_saveexec_b32", "s_andn2_b32", "s_and_b32", "s_bcnt1_i32_b32"] {
        assert_eq!(count_of(&p, name), 1, "{name}");
    }
    let form = |one_exit: bool| {
        let shader = loops_one_exit(one_exit, || lowered(&native, &p, &HashSet::new())).expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    };
    let (before, shader) = (form(false), form(true));
    assert_ne!(before.dxil, shader.dxil, "the loop's limit moves into the branch");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below `split` leave the loop a round after the others; 0: all together)
    let faults = |shader: &HostShader| -> Option<Vec<String>> {
        let mut wrong = Vec::new();
        for split in [0u32, 6, 19, 31] {
            let want: Vec<u32> = (0..32).flat_map(|t| [32, t, if t < split { 3 } else { 2 }, t]).collect();
            for run in 0..4 {
                let got = run_paired(shader, [split, 0, 0, 0], 128)?;
                if got != want {
                    // the counts the lanes saw, and the first lane that saw each
                    let mut seen: Vec<(u32, u32)> = Vec::new();
                    for t in 0..32u32 {
                        let count = got[4 * t as usize];
                        if !seen.iter().any(|s| s.0 == count) {
                            seen.push((count, t));
                        }
                    }
                    wrong.push(format!("lanes below {split} a round more, run {run}: (count, from lane) {seen:?}"));
                    break;
                }
            }
        }
        Some(wrong)
    };
    let Some(wrong) = faults(&shader) else { return };
    assert!(wrong.is_empty(), "the console counts 32 lanes in every lane:\n{}", wrong.join("\n"));
    eprintln!("ran on the hardware device: 32 lanes counted after the loop, whatever round a lane left in");
    // What the limit's way out of the program gave (it depends on the host: one that brings a
    // wave together at post-dominators counts each part of the wave apart).
    let old = faults(&before).unwrap_or_default();
    eprintln!("  with the loop's way out of the program, as before: {}", as_before(&old));
}

/// `f` with `VICTORY_LOOP_ONE_EXIT` off or `1` for this thread.
fn loops_one_exit<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = lower::TEST_LOOP_ONE_EXIT.replace(Some(on));
    let r = f();
    lower::TEST_LOOP_ONE_EXIT.set(was);
    r
}

fn as_before(faults: &[String]) -> String {
    if faults.is_empty() { "the console's too, on this device".into() } else { format!("\n    {}", faults.join("\n    ")) }
}

/// A loop of [`lane_loop`]'s shape whose test never lets a lane go (no round is the last): at
/// the iteration limit a lane leaves by the loop's own exit and the store after the loop
/// happens, with 4,096 rounds taken; with the limit's way out of the program, as before, it
/// stores nothing. No wave operation in it: the software adapter runs it too.
#[test]
fn a_loop_at_its_limit_leaves_by_its_own_exit() {
    let mut w = vec![vop1(0x01, 7, 193)]; // v_mov_b32 v7, -1
    w.extend(lane_loop(false));
    w.extend(stores([9, 0, 9, 0]));
    let native = native_of(&w, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(count_of(&p, "s_cbranch_scc1"), 1);
    let form = |one_exit: bool| {
        let shader = loops_one_exit(one_exit, || lowered(&native, &p, &HashSet::new())).expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    };
    let (before, shader) = (form(false), form(true));
    // (a program on the shader cache's list gets the same form: `VICTORY_LOOP_ONE_EXIT_ONLY`)
    let listed = super::with_loop_one_exit(true, || lowered(&native, &p, &HashSet::new())).expect("lower");
    assert_eq!(listed.dxil, shader.dxil, "a listed program's loops");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(got) = run_paired(&shader, [0; 4], 128) else { return };
    let want: Vec<u32> = (0..32).flat_map(|t| [4096, t, 4096, t]).collect();
    same_as_console(&got, &want);
    let Some(got) = run_paired(&before, [0; 4], 128) else { return };
    assert!(got.iter().all(|&x| x == 0), "a lane at the limit left the program");
    eprintln!("ran on the device: 4,096 rounds, then the store after the loop");
}

/// The dword of the UAV where [`a_list_after_a_lane_loop`] stores its count.
const COUNT_AT: u32 = 200;

/// One console wave of 64 in the title's way of making a list
/// (`water_shading:CS_TransmissionVolumetrics_GenerateTiles`: the tiles the water's volumetrics
/// passes are dispatched over): the lanes below s2 are in bounds, the others leave at once;
/// [`lane_loop`], which the lanes below s0 leave a round after the others; then the allocation
/// of 0x6a8-0x700: the first lane takes the wave's count of slots from a counter (here it
/// stores the count at [`COUNT_AT`] and takes s1 as the base) and each lane's slot is the base
/// plus the lanes below it (`v_mbcnt` over EXEC, `v_readfirstlane` of the base). Each lane
/// stores its number + 1 at its slot.
fn a_list_after_a_lane_loop() -> NativeProgram {
    let mut first = vec![
        sop1(0x10, 27, 24),  // s_bcnt1_i32_b64 s27, s[24:25]: the count
        vop1(0x01, 11, 27),  // v_mov_b32 v11, s27
        vop1(0x01, 13, LIT), // v_mov_b32 v13, the count's place
        4 * COUNT_AT,
    ];
    first.extend(store(11, 13, 0));
    first.push(vop1(0x01, 5, 1)); // v_mov_b32 v5, s1: the base (the title's atomic add gives it)
    let mut alloc = vop3(0x365, 5, 193, k(0)).to_vec(); // v_mbcnt_lo_u32_b32 v5, -1, 0
    alloc.extend([
        sop1(0x04, 24, EXEC), // s_mov_b64 s[24:25], exec
        sop1(0x14, 26, EXEC), // s_ff1_i32_b64 s26, exec
        sop1(0x04, 12, EXEC), // s_mov_b64 s[12:13], exec
    ]);
    alloc.extend(vop3(0x366, 6, 193, v(5))); // v_mbcnt_hi_u32_b32 v6, -1, v5: the lane's number
    alloc.extend([
        vop1(0x01, 5, k(0)),            // v_mov_b32 v5, 0
        vopc(0x92, 26, 6),              // v_cmpx_eq_i32 exec, s26, v6: the first lane
        sopp(0x08, first.len() as i16), // s_cbranch_execz past its part
    ]);
    alloc.extend(first);
    alloc.push(sop1(0x04, EXEC, 12)); // s_mov_b64 exec, s[12:13]
    alloc.extend(vop3(0x365, 6, EXEC, k(0))); // v_mbcnt_lo_u32_b32 v6, exec_lo, 0
    alloc.push(vop1(0x02, 28, v(5))); // v_readfirstlane_b32 s28, v5
    alloc.extend(vop3(0x366, 5, EXEC + 1, v(6))); // v_mbcnt_hi_u32_b32 v5, exec_hi, v6
    alloc.push(vop2(0x25, 5, 28, 5)); // v_add_nc_u32 v5, s28, v5: the lane's slot

    let mut body = rounds_by_lane().to_vec();
    body.extend(lane_loop(true));
    body.extend([
        sop1(0x04, 16, EXEC),           // s_mov_b64 s[16:17], exec
        vopc(0xD2, k(0), 10),           // v_cmpx_eq_u32 exec, 0, v10: the lanes that found nothing (all)
        sopp(0x08, alloc.len() as i16), // s_cbranch_execz past the allocation
    ]);
    body.extend(alloc);
    body.extend([
        sop1(0x04, EXEC, 16),   // s_mov_b64 exec, s[16:17]
        vop2(0x25, 9, k(1), 0), // v_add_nc_u32 v9, 1, v0
        vop2(0x1A, 5, k(2), 5), // v_lshlrev_b32 v5, 2, v5
    ]);
    body.extend(store(9, 5, 0));
    let mut w = vec![
        vopc(0xC4, 2, 0),              // v_cmp_gt_u32 vcc, s2, v0: the lanes in bounds
        sop1(0x24, 18, VCC),           // s_and_saveexec_b64 s[18:19], vcc
        sopp(0x08, body.len() as i16), // s_cbranch_execz to the end
    ];
    w.extend(body);
    native_with(&w, true, 64, 0)
}

/// `native` (wave64) as [`super::emit`]'s forms give it to a host of 32-lane waves, without the
/// paired form; validated by `dxil.dll` when present.
fn in_waves_of_32(native: &NativeProgram) -> HostShader {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = super::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let pairs = super::TEST_PAIRS.replace(Some(0));
    let made = super::emit_forms(&c, native, &p, &st, &io, &res);
    super::TEST_PAIRS.set(pairs);
    lower::TEST_HOST_WAVE.set(was);
    let (shader, wave) = made.expect("a form for the host");
    assert_eq!(wave, Some(32), "in waves of 32");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// What a run of [`a_list_after_a_lane_loop`] left of the console's list: nothing, or the
/// lanes in bounds that are in no slot and the count stored.
fn list_faults(got: &[u32], base: u32, bound: u32) -> Option<String> {
    let mut want = vec![0u32; got.len()];
    for n in 0..bound {
        want[(base + n) as usize] = n + 1;
    }
    want[COUNT_AT as usize] = bound;
    if got == want {
        return None;
    }
    let lost: Vec<u32> = (0..bound).filter(|n| !got[..COUNT_AT as usize].contains(&(n + 1))).collect();
    Some(format!("lanes in no slot {lost:?}, count {}", got[COUNT_AT as usize]))
}

#[test]
fn a_list_written_after_a_lane_loop_holds_every_lane() {
    let native = a_list_after_a_lane_loop();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    for (name, n) in [
        ("s_cbranch_scc1", 1),
        ("s_and_saveexec_b64", 2),
        ("s_andn2_b64", 1),
        ("v_cndmask_b32", 1),
        ("v_cmpx_eq_u32", 1),
        ("v_cmpx_eq_i32", 1),
        ("v_mbcnt_lo_u32_b32", 2),
        ("v_mbcnt_hi_u32_b32", 2),
        ("s_ff1_i32_b64", 1),
        ("s_bcnt1_i32_b64", 1),
        ("v_readfirstlane_b32", 1),
        ("buffer_store_dword", 2),
    ] {
        assert_eq!(count_of(&p, name), n, "{name}");
    }
    let before = loops_one_exit(false, || in_waves_of_32(&native));
    let shader = loops_one_exit(true, || in_waves_of_32(&native));
    assert_ne!(before.dxil, shader.dxil, "the loop's limit moves into the branch");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below `split` leave the loop a round after the others; lanes below `bound` are in
    // bounds: 16 is the bottom row of the title's tiles, where a wave has two rows of them)
    let faults = |shader: &HostShader| -> Option<Vec<String>> {
        let mut wrong = Vec::new();
        for (split, bound) in [(0u32, 64u32), (6, 64), (19, 64), (40, 64), (0, 16), (4, 16)] {
            let base = 10;
            for run in 0..4 {
                let got = run_paired(shader, [split, base, bound, 0], 256)?;
                if let Some(fault) = list_faults(&got, base, bound) {
                    wrong.push(format!("lanes below {split} a round more, {bound} in bounds, run {run}: {fault}"));
                    break;
                }
            }
        }
        Some(wrong)
    };
    let Some(wrong) = faults(&shader) else { return };
    assert!(wrong.is_empty(), "the console's list holds every lane in bounds:\n{}", wrong.join("\n"));
    eprintln!("ran on the hardware device: every lane in the list, whatever round it left the loop in");
    // What the limit's way out of the program gave: the water's missing tiles.
    let old = faults(&before).unwrap_or_default();
    eprintln!("  with the loop's way out of the program, as before: {}", as_before(&old));
}

// ---- the title's own wave64 programs a 32-lane host refuses, by hash ----
//
// The title's code is not in this tree: each test reads its program's container from the folder
// `VICTORY_TITLE_CONTAINERS` (loose files `<...><16-digit hash>.cdxil`, as a run's log names a shader; the pack
// tool writes one: `VICTORY_TRANSLATE_ONLY=<hash> VICTORY_DUMP_MATCH='<folder>;#<hash>' victory translate <the
// title's shaders.rpf>`). So they are asked for by name (`--ignored`) and fail without their file. With
// `VICTORY_WARP=1` they translate and validate; without it they also make the pipeline on the hardware device,
// which is what the host refused (only through `gpu_slot.sh`).

/// The title's container named for `hash` in `VICTORY_TITLE_CONTAINERS`.
fn title_container(hash: &str) -> Vec<u8> {
    let dir = std::env::var_os("VICTORY_TITLE_CONTAINERS")
        .expect("VICTORY_TITLE_CONTAINERS: the folder of the title's loose shader containers");
    let path = std::fs::read_dir(&dir)
        .expect("the folder of VICTORY_TITLE_CONTAINERS")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.extension().is_some_and(|e| e == "cdxil") && path.file_name().is_some_and(|n| n.to_string_lossy().contains(hash))
        })
        .unwrap_or_else(|| panic!("no container named for {hash} in VICTORY_TITLE_CONTAINERS"));
    std::fs::read(&path).expect("the container's bytes")
}

/// The title's compute program `hash` (a console wave64 program of `group` threads a group) as a host of 32-lane
/// waves gets it when the program is on `VICTORY_WAVE_PAIRS_ONLY`: the forms tried first, then the paired form, as
/// `emit` goes; with `one_exit`, also on `VICTORY_LOOP_ONE_EXIT_ONLY`. The paired form must be made, with waves of
/// 32, and validate; returned with what the other forms gave (their wave, or why not).
fn title_in_pairs(hash: &str, group: u32, one_exit: bool) -> (HostShader, String) {
    let bytes = title_container(hash);
    let c = super::Container::parse(&bytes).expect("a shader container");
    let dxil = c.part(super::FourCC::DXIL).expect("its DXIL part");
    let native = crate::native_programs(dxil.data)
        .expect("the console's programs")
        .into_iter()
        .find(|p| p.stage == HwStage::Cs)
        .expect("a compute program");
    assert!(native.wave64, "{hash}: a console wave64 program");
    let StageIo::Cs(cs) = &native.io else {
        panic!("{hash}: a compute program's description");
    };
    assert_eq!(cs.threads.iter().product::<u32>(), group, "{hash}: threads a group ({:?})", cs.threads);
    let p = crate::spill::build(&native).expect("the program's IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    // (2: the paired form tried last, which is what the list asks for.)
    let pairs = super::TEST_PAIRS.replace(Some(2));
    let (others, made) = super::with_loop_one_exit(one_exit, || {
        let others = match super::emit_forms(&c, &native, &p, &st, &io, &res) {
            Ok((_, wave)) => format!("waves of {wave:?}"),
            Err(e) => format!("none ({e})"),
        };
        (others, super::paired(&c, &native, &p, &io, &res))
    });
    super::TEST_PAIRS.set(pairs);
    lower::TEST_HOST_WAVE.set(was);
    let (shader, wave) = made.unwrap_or_else(|e| panic!("{hash}: the paired form is not made: {e}"));
    assert_eq!(wave, Some(32), "{hash}: the paired form in waves of 32");
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).unwrap_or_else(|e| panic!("{hash}: DXIL validation failed: {e}"));
        }
        Err(_) => eprintln!("{hash}: no dxil.dll: not validated"),
    }
    (shader, others)
}

/// One of the title's refused wave64 programs: the paired form takes it, kept to one loop exit or not (said: whether
/// that changes the program), and the hardware device makes its pipeline.
fn the_paired_form_takes(name: &str, hash: &str, group: u32) {
    let (plain, others) = title_in_pairs(hash, group, false);
    let (one_exit, _) = title_in_pairs(hash, group, true);
    eprintln!(
        "{name} {hash}: the other forms give a 32-lane host {others}; the paired form: waves of 32, {} bytes of DXIL; with \
         loops kept to one exit: {}",
        plain.dxil.len(),
        if one_exit.dxil == plain.dxil { "the same program (no loop of that shape)" } else { "another program (it has such a loop)" }
    );
    if std::env::var("VICTORY_WARP").is_ok_and(|v| v == "1") {
        eprintln!("  software adapter: translated and validated only; the pipeline is the card's to make (gpu_slot.sh)");
        return;
    }
    let host = Host::new(false).expect("a hardware device");
    for (form, shader) in [("the paired form", &plain), ("the paired form with loops kept to one exit", &one_exit)] {
        if let Err(e) = host.compute_pipeline(shader) {
            panic!("{name} {hash}: the hardware device does not take {form}: {e}");
        }
    }
    eprintln!("  the hardware device makes both pipelines");
}

/// GPU particle visibility: a group of 64, LDS read and written in one lane-branch region.
#[test]
#[ignore = "the title's container 369cbe906ea72764 (VICTORY_TITLE_CONTAINERS); without VICTORY_WARP=1 only through gpu_slot.sh"]
fn the_paired_form_takes_the_titles_particle_visibility() {
    the_paired_form_takes("GpuParticleUpdate:CS_Visibility", "369cbe906ea72764", 64);
}

/// The reflection tiles of opaque surfaces: a group of 64, LDS, a mask used as data, `v_mbcnt`.
#[test]
#[ignore = "the title's container 2cc4c197ee29e291 (VICTORY_TITLE_CONTAINERS); without VICTORY_WARP=1 only through gpu_slot.sh"]
fn the_paired_form_takes_the_titles_reflection_tiling() {
    the_paired_form_takes("sr_tracing:CS_Tiling_Generate_Opaque", "2cc4c197ee29e291", 64);
}

/// The VFX heap's defrag: a group of 128, two console waves, LDS, a mask used as data, `v_mbcnt`, `v_readlane`.
#[test]
#[ignore = "the title's container 02384a60fda6f2d0 (VICTORY_TITLE_CONTAINERS); without VICTORY_WARP=1 only through gpu_slot.sh"]
fn the_paired_form_takes_the_titles_vfx_heap_defrag() {
    the_paired_form_takes("vfx_triangleClip:CS_DefragHeap_ComputeRelocations", "02384a60fda6f2d0", 128);
}

/// The water's transmission volumetrics under water: a group of 64, LDS, `v_readlane`.
#[test]
#[ignore = "the title's container 926c46bab3b86bd6 (VICTORY_TITLE_CONTAINERS); without VICTORY_WARP=1 only through gpu_slot.sh"]
fn the_paired_form_takes_the_titles_underwater_volumetrics() {
    the_paired_form_takes("water_shading:CS_TransmissionVolumetricsSubmerged", "926c46bab3b86bd6", 64);
}

/// The water's transmission volumetrics seen through volume portals: a group of 64, LDS, `v_readlane`. Never bound
/// in a test scene; refused in the owner's first open-world session (11-27), its dispatches dropped.
#[test]
#[ignore = "the title's container a10179ab7eda0dc3 (VICTORY_TITLE_CONTAINERS); without VICTORY_WARP=1 only through gpu_slot.sh"]
fn the_paired_form_takes_the_titles_volume_portal_volumetrics() {
    the_paired_form_takes("water_shading:CS_TransmissionVolumetrics_VolumePortalsOnly", "a10179ab7eda0dc3", 64);
}

/// A console wave of 64 threads with LDS. Every thread clears LDS[0]; the threads below s0
/// take a lane branch, where the thread whose number is s1 raises the flag (LDS[0] = 1) and
/// the others read it (`inside`: more code for those others); after the branch (`after`:
/// more code for every thread) every thread reads the flag and stores it to dword 0 of the
/// UAV. The shape of the title's reflection tiling (sr_tracing CS_Tiling_Generate_Opaque,
/// 2cc4c197ee29e291): an LDS read and write in one lane-branch region, which two host waves
/// cannot order, and which only raises a flag.
fn flag_region(inside: &[u32], after: &[u32]) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0280, // v_mov_b32 v5, 0: the flag's address
        0x7E0C_0281, // v_mov_b32 v6, 1: what raises it
        0xD834_0000,
        0x0000_0505, // ds_write_b32 v5, v5: LDS[0] = 0
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | (8 + inside.len() as u32), // s_cbranch_execz to the restore of EXEC
        0x7D84_0001, // v_cmp_eq_u32 vcc, s1, v0
        0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
        0xD834_0000,
        0x0000_0605, // ds_write_b32 v5, v6: the thread s1 raises the flag
        0x8AFE_7E0E, // s_andn2_b64 exec, s[14:15], exec: the others
        0xD8D8_0000,
        0x0700_0005, // ds_read_b32 v7, v5: they read it
    ];
    words.extend_from_slice(inside);
    words.extend_from_slice(&[
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    words.extend_from_slice(after);
    words.extend_from_slice(&[
        0xD8D8_0000,
        0x0000_0005, // ds_read_b32 v0, v5
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let mut native = native(&words);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// `flag_region` lowered for a host of 32-lane waves with `VICTORY_LDS_FLAGS` as given.
fn flag_region_lowered(native: &NativeProgram, flags: bool) -> Result<lower::Lowered, ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let _flags = super::quad_tests::Switch::set(&lower::TEST_LDS_FLAGS, flags);
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    lowered
}

#[test]
fn a_lane_branch_region_that_only_raises_an_lds_flag_runs_as_two_host_waves() {
    let native = flag_region(&[], &[]);
    // (the test's own encodings, as the decoder reads them)
    let text: Vec<String> = crate::gfx10::decode(&native.code)
        .unwrap()
        .iter()
        .map(|i| i.text(true))
        .collect();
    for want in [
        "ds_write_b32 v5, v5",
        "s_cbranch_execz",
        "v_cmp_eq_u32 vcc, s1, v0",
        "ds_write_b32 v5, v6",
        "s_andn2_b64 exec, s[14:15], exec",
        "ds_read_b32 v7, v5",
        "s_mov_b64 exec, s[14:15]",
        "s_mov_b64 exec, s[12:13]",
        "ds_read_b32 v0, v5",
    ] {
        assert!(text.iter().any(|t| t.starts_with(want)), "no `{want}` in {text:?}");
    }
    // Without the switch the region is refused: the program keeps the console's 64 lanes.
    let off = flag_region_lowered(&native, false).expect("lower");
    assert_eq!(off.wave_size, Some(64));
    // With it: two host waves of 32.
    let on = flag_region_lowered(&native, true).expect("lower");
    assert_eq!(on.wave_size, Some(32));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: on.dxil,
        user_data: on.user_data,
        samplers: on.samplers,
        static_samplers: Vec::new(),
        root_cbvs: on.root_cbvs,
        root_srvs: on.root_srvs,
        root_uavs: on.root_uavs,
        root_indexed_views: Vec::new(),
        half_views: on.half_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32: the flag is up exactly when a thread below s0 has
    // the number s1, in whichever host wave that thread and its readers are.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (below, raiser, expected) in [(64u32, 3u32, 1u32), (64, 35, 1), (40, 39, 1), (40, 40, 0), (33, 32, 1), (20, 50, 0), (0, 0, 0), (1, 0, 1)] {
        let Some(flag) = on_the_card(&shader, [below, raiser]) else {
            break;
        };
        assert_eq!(flag, expected, "{below} threads in the branch, thread {raiser} raises the flag");
        ran += 1;
    }
    if ran > 0 {
        eprintln!("ran on the hardware device: the flag as the console leaves it in all {ran} cases");
    }
}

#[test]
fn a_region_that_does_more_than_raise_one_flag_stays_refused() {
    let cases: [(&str, Vec<u32>, Vec<u32>); 4] = [
        (
            "a second word both read and written",
            vec![
                0xD834_0004,
                0x0000_0605, // ds_write_b32 v5, v6 offset:4
                0xD8D8_0004,
                0x0800_0005, // ds_read_b32 v8, v5 offset:4
            ],
            vec![],
        ),
        (
            "two different values stored",
            vec![
                0x7E10_0282, // v_mov_b32 v8, 2
                0xD834_0000,
                0x0000_0805, // ds_write_b32 v5, v8
            ],
            vec![],
        ),
        (
            "a buffer store inside",
            vec![
                0x38 << 26 | 0x1C << 18,
                0x80 << 24 | 2 << 16 | 6 << 8, // buffer_store_dword v6, off, s[8:11], 0
            ],
            vec![],
        ),
        (
            "a value of the region used after it",
            vec![],
            vec![0x7E0C_0307], // v_mov_b32 v6, v7: what the region read
        ),
    ];
    for (name, inside, after) in &cases {
        let native = flag_region(inside, after);
        let on = flag_region_lowered(&native, true).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(on.wave_size, Some(64), "{name}");
    }
}
