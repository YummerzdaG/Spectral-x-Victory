//! End-to-end tests of synthetic GFX10 VALU shaders lowered to DXIL, validated
//! by `dxil.dll` when present, and executed on the host GPU and WARP.
//!
//! Covers RDNA2 hardware semantics that differ from naive DXIL lowering:
//! `v_med3_f32`/`v_med3_f16` with NaN operands, `v_fract_f32`/`v_fract_f16`
//! near `1.0`, turn-range reduction for `v_sin_*`/`v_cos_*`, and denormal
//! operands of `v_mul_legacy_f32`, the exact rounding of `v_cvt_pknorm_*`, the
//! LDS float atomics `ds_min_f32`/`ds_max_f32`, the layouts
//! `tbuffer_store_format_*` writes.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
};

const S_ENDPGM: u32 = 0xBF81_0000;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SOP2 `op sdst, src0, src1`.
const fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000
        | (op as u32 & 0x7F) << 23
        | (sdst as u32 & 0x7F) << 16
        | (src1 as u32) << 8
        | src0 as u32
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], offset` (soffset = null).
const fn s_load_dwordx4_at(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25 | (offset & 0x1F_FFFF),
    ]
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    s_load_dwordx4_at(dst, base, 0)
}

/// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP3 `op vdst, src0, src1, src2` (no modifiers).
const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
    ]
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOPC `op vcc, src0, vsrc1`.
const fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    0x7C00_0000 | (op as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// SOP1 `op sdst, src0`.
const fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | (op as u32) << 8 | src0 as u32
}

/// DS `ds_bpermute_b32 vdst, vaddr, vdata0 offset:off`.
const fn ds_bpermute_b32(vdst: u8, vaddr: u8, vdata0: u8, offset: u16) -> [u32; 2] {
    [
        0xD800_0000 | (0x0B3 << 18) | offset as u32,
        (vdst as u32) << 24 | (vdata0 as u32) << 8 | vaddr as u32,
    ]
}

/// MUBUF `buffer_store_dword vdata, vaddr, s[srsrc:srsrc+3], 0 offen`.
const fn buffer_store_dword_offen(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// MUBUF `buffer_store_short` / `buffer_store_short_d16_hi`.
const fn buffer_store_short(vdata: u8, srsrc: u8, byte_off: u16, high: bool) -> [u32; 2] {
    [
        0x38 << 26 | (if high { 0x1B } else { 0x1A }) << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// DS `ds_swizzle_b32 vdst, vsrc offset:offset`.
const fn ds_swizzle_b32(vdst: u8, vsrc: u8, offset: u16) -> [u32; 2] {
    [
        0x36 << 26 | 0x35 << 18 | offset as u32,
        (vdst as u32) << 24 | vsrc as u32,
    ]
}

/// MUBUF `buffer_store_dwordx4 v[vdata:vdata+3], off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dwordx4(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1E << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// MTBUF `tbuffer_load_format_{x,xy,xyz,xyzw}` with `offen`, `soffset = 0`, `offset = 0`.
const fn tbuffer_load_format(op: u8, format: u8, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16 | 1 << 12,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

const fn sgpr(n: u8) -> u16 {
    n as u16
}

const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// Builds and lowers a 1-thread synthetic RDNA2 compute shader that receives
/// 4 dwords of root constants in `s0..s3`, runs `body` (leaving its result in
/// `v0`), and stores `v0` to dword 0 of the raw UAV at heap index 0.
fn build_valu_cs(body: &[u32]) -> HostShader {
    build_valu_cs_with_store(body, buffer_store_dword(0, 8, 0))
}

/// Builds a synthetic compute shader with a caller-selected final MUBUF store.
fn build_valu_cs_with_store(body: &[u32], store: [u32; 2]) -> HostShader {
    build_valu_cs_with_stores(body, &[store])
}

/// Builds and lowers a synthetic compute shader with an ordered sequence of
/// caller-selected MUBUF stores.
fn build_valu_cs_with_stores(body: &[u32], stores: &[[u32; 2]]) -> HostShader {
    build_cs_with(body, stores, 1, 0)
}

/// [`build_valu_cs`] with `threads` threads in x (thread index in `v0`
/// on entry, before `body`) and `lds_bytes` of LDS (a multiple of 512) (#628).
fn build_cs(body: &[u32], threads: u32, lds_bytes: u32) -> HostShader {
    build_cs_with(body, &[buffer_store_dword(0, 8, 0)], threads, lds_bytes)
}

/// The prelude of the synthetic VALU shaders (descriptor table, root constants
/// into v1..v4), `body`, then `stores` and `s_endpgm`.
fn build_cs_with(body: &[u32], stores: &[[u32; 2]], threads: u32, lds_bytes: u32) -> HostShader {
    try_build_cs_with(body, stores, threads, lds_bytes).expect("lower")
}

/// [`build_valu_cs`], with the lowering's refusal as an error (#707).
fn try_build_valu_cs(body: &[u32]) -> Result<HostShader, String> {
    try_build_cs_with(body, &[buffer_store_dword(0, 8, 0)], 1, 0)
}

/// [`build_cs_with`], with the lowering's refusal as an error.
fn try_build_cs_with(
    body: &[u32],
    stores: &[[u32; 2]],
    threads: u32,
    lds_bytes: u32,
) -> Result<HostShader, String> {
    let mut words = Vec::new();
    // s[4:5] = descriptor table address (heap index 0 -> byte offset 0).
    words.push(s_mov_b32(5, 0x80)); // inline constant 0
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    // Copy root constants s0..s3 into v1..v4 so VALU instructions operate on
    // VGPRs just as they do in real shaders.
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, sgpr(i))); // v_mov_b32
    }
    words.extend_from_slice(body);
    for store in stores {
        words.extend_from_slice(store);
    }
    words.push(S_ENDPGM);
    try_build_raw_cs(&words, threads, lds_bytes)
}

/// Lowers a synthetic RDNA2 compute shader of `threads` threads in one row
/// (thread id in `v0`): 4 dwords of root constants in `s0..s3`, the
/// descriptor table address in `s4`, a raw UAV at heap index 0, `lds_bytes`
/// of LDS.
fn build_raw_cs(words: &[u32], threads: u32, lds_bytes: u32) -> HostShader {
    try_build_raw_cs(words, threads, lds_bytes).expect("lower")
}

/// [`build_raw_cs`], with the lowering's refusal as an error.
fn try_build_raw_cs(words: &[u32], threads: u32, lds_bytes: u32) -> Result<HostShader, String> {
    try_build_raw_cs_vgprs(words, threads, lds_bytes, 8)
}

/// [`try_build_raw_cs`] with `vgprs` VGPRs allocated.
fn try_build_raw_cs_vgprs(
    words: &[u32],
    threads: u32,
    lds_bytes: u32,
    vgprs: u16,
) -> Result<HostShader, String> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs,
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
            rsrc2: (5 << 1) | ((lds_bytes / 512) << 15), // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code,
    };

    try_lower_compute(&native)
}

fn lower_compute(native: &NativeProgram) -> HostShader {
    lower_synthetic_compute(&native)
}

fn lower_synthetic_compute(native: &NativeProgram) -> HostShader {
    try_lower_compute(native).expect("lower")
}

/// [`lower_compute`], with the lowering's refusal as an error (#707).
pub(super) fn try_lower_compute(native: &NativeProgram) -> Result<HostShader, String> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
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
        target: super::Target::ANY,
        console_cf: false,
        per_lane_only: false,
        linked_cols: None,
        crumbs: None,
    })
    .map_err(|e| format!("{e:?}"))?;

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
    };

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        let ours = copy[4..20].to_vec();
        v.validate(&mut copy).expect("DXIL validation failed");
        assert_eq!(copy[4..20], ours[..], "container hash mismatch");
    }

    Ok(shader)
}

/// One GPU test at a time. With these tests on the hardware adapter and WARP
/// from several test threads at once, now and then none of their dispatches
/// ever completes and the test binary hangs; and two GPU tests at once on
/// WARP can end the test process with an access violation. Other GPU test
/// modules take this lock too.
pub(super) static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runs `shader` on every available SM 6.6 host (hardware GPU and WARP) for
/// each 4-dword input set and invokes `check(backend, case_index, inputs, result_dword)`.
fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, usize, [u32; 4], u32)) {
    run_cases_on(shader, cases, &[("hardware", false), ("warp", true)], check);
}

/// `run_cases` on the given backends only (WARP cannot pin a wave size, which
/// the lane-aware programs ask for).
fn run_cases_on(
    shader: &HostShader,
    cases: &[[u32; 4]],
    devices: &[(&str, bool)],
    mut check: impl FnMut(&str, usize, [u32; 4], u32),
) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for &(label, warp) in devices {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for (i, &inputs) in cases.iter().enumerate() {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => inputs[u.dword as usize],
                    (RootType::Table, 1) => 0,
                    other => panic!("unexpected user data {other:?}"),
                };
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
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            check(label, i, inputs, out[0][0]);
        }
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device available ({devices:?})");
}

#[test]
fn scalar_buffer_load_uses_byte_offsets_with_a_raw_host_view() {
    let input = s_load_dwordx4(4, 0);
    let mut output = s_load_dwordx4(8, 0);
    output[1] |= 32; // second heap slot
    let store = buffer_store_dword(0, 8, 0);
    let words = [
        s_mov_b32(1, 0x80),
        input[0],
        input[1],
        output[0],
        output[1],
        // s_buffer_load_dword s12, s[4:7], 20
        0x3D << 26 | 0x08 << 18 | 12 << 6 | 2,
        125 << 25 | 20,
        vop1(0x001, 0, sgpr(12)),
        store[0],
        store[1],
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                stride: 16,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                stride: 0,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let shader = lower_compute(&native);
    let data = [81, 82, 83, 84, 85, 86, 87, 88];
    let host = Host::new(false)
        .or_else(|_| Host::new(true))
        .expect("SM 6.6 device");
    let (root, pipeline) = host.compute_pipeline(&shader).unwrap();
    let out = host
        .dispatch(
            &root,
            &pipeline,
            &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords() as usize]))],
                views: &[
                    View::Buffer {
                        data: &data,
                        stride: Stride::Raw,
                    },
                    View::RawUav(1),
                ],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch scalar load");
    assert_eq!(out[0], [86], "byte offset 20 in the raw host view");
}

/// A uniform branch joins a restored VGPR spill with a directly computed
/// mask. Each branch selects a different set of lanes in the same workgroup.
#[test]
fn wave32_spilled_mask_at_join() {
    const THREADS: usize = 64;
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend(s_load_dwordx4(8, 4));
    words.extend([
        vop1(0x001, 10, vgpr(0)), // keep the thread ID
        vop1(0x001, 0, 0x81),     // unselected lanes store 1
    ]);
    words.extend(vop3(0x0C4, 6, 128 + 40, vgpr(10), 0)); // s6 = thread ID < 40
    words.extend(vop3(0x361, 20, sgpr(6), 0x81, 0)); // spill s6 into v20 lane 1
    words.extend(vop3(0x0C4, 14, 128 + 24, vgpr(10), 0)); // s14 = thread ID < 24
    words.extend([
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0003, // s_cbranch_scc0 to the direct mask
    ]);
    words.extend(vop3(0x360, 12, vgpr(20), 0x81, 0)); // restore s12
    words.extend([
        0xBF82_0001,              // s_branch to the join
        s_mov_b32(12, 14),        // direct mask on the other edge
        0xBE90_3C0C,              // s_and_saveexec_b32 s16, s12
        vop1(0x001, 0, 0x85),     // selected lanes store 5
        sop2(0x10, 126, 126, 16), // s_or_b32 exec_lo, exec_lo, s16
        0x3412_1482,              // v_lshlrev_b32 v9, 2, v10
    ]);
    let [lo, hi] = buffer_store_dword(0, 8, 0);
    words.extend([lo | 1 << 12, hi | 9, S_ENDPGM]); // offen, byte address in v9
    let shader = try_build_raw_cs_vgprs(&words, THREADS as u32, 0, 32).expect("build");
    let branch = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Constants && u.slot == 0 && u.dword == 0)
        .expect("the shader reads the branch selector")
        .index as usize;
    let mut data = vec![0; shader.user_data_dwords().max(1) as usize];

    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("WARP", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("{label}: no SM 6.6 device for the Wave32 mask-join test");
            continue;
        };
        let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        // SAFETY: the feature query writes the matching options structure.
        let support = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut waves).cast(),
                size_of_val(&waves) as u32,
            )
        };
        if support.is_err()
            || !waves.WaveOps.as_bool()
            || !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&32)
        {
            eprintln!("{label}: Wave32 unavailable for the mask-join test");
            continue;
        }
        let (root, pipeline) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for (selector, cutoff) in [(0, 40), (1, 24)] {
            data[branch] = selector;
            let out = host
                .dispatch(
                    &root,
                    &pipeline,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(data.clone()))],
                        views: &[View::RawUav(THREADS as u32)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            for (lane, &value) in out[0][..THREADS].iter().enumerate() {
                let expected = if lane < cutoff { 5 } else { 1 };
                assert_eq!(value, expected, "{label}: branch {selector}, lane {lane}");
            }
            eprintln!("{label}: branch {selector}, all {THREADS} lane values matched");
        }
    }
}

fn is_f16_nan(bits: u16) -> bool {
    (bits & 0x7FFF) > 0x7C00
}

#[test]
fn a_branch_to_fallthrough_keeps_both_values_at_a_join() {
    let shader = build_valu_cs(&[
        0xBF06_0100,            // s_cmp_eq_u32 s0, s1
        0xBF85_0002,            // s_cbranch_scc1 -> the s2 = 1 path
        s_mov_b32(2, 128),      // s2 = 0
        0xBF82_0002,            // s_branch -> the join
        s_mov_b32(2, 129),      // s2 = 1
        0xBF85_0000,            // s_cbranch_scc1 -> the following instruction
        vop1(0x001, 0, sgpr(2)), // join: v0 = s2
    ]);
    run_cases(
        &shader,
        &[[7, 7, 0, 0], [7, 5, 0, 0]],
        |backend, _, inputs, actual| {
            assert_eq!(actual, u32::from(inputs[0] == inputs[1]), "{backend}");
        },
    );
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x3FF;
    let f32_bits = match exp {
        0 => {
            if mant == 0 {
                sign
            } else {
                let mut m = u32::from(mant);
                let mut e = 127 - 14;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x3FF) << 13)
            }
        }
        0x1F => sign | (0xFF << 23) | (u32::from(mant) << 13),
        _ => sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13),
    };
    f32::from_bits(f32_bits)
}

#[test]
fn packed_add_selects_halves_of_inline_constants() {
    // Add the inline constant 1/(2*pi) to v1 (zero) to read back its two halves.
    // The same GFX10 source field (248) has a different bit pattern for a
    // packed floating-point and a packed integer instruction.
    let cases = [
        // v_pk_add_f16 v0, 0x3118, v1
        ([0xcc0f4000, 0x1a0202f8], 0x0000_3118),
        // v_pk_add_f16 v0, 0x3118, v1 op_sel_hi:[0,1] (use low twice)
        ([0xcc0f4000, 0x120202f8], 0x3118_3118),
        // v_pk_add_u16 v0, 0x3e22f983, v1
        ([0xcc0a4000, 0x1a0202f8], 0x3e22_f983),
    ];
    for (words, expected) in cases {
        let shader = build_valu_cs(&words);
        run_cases(&shader, &[[0; 4]], |backend, _, _, got| {
            assert_eq!(got, expected, "{backend}: {words:08x?}");
        });
    }
}

#[test]
fn v_med3_f32_matches_rdna2_with_nan() {
    // v_med3_f32 v0, v1, v2, v3 (VOP3 opcode 0x157)
    let shader = build_valu_cs(&vop3(0x157, 0, vgpr(1), vgpr(2), vgpr(3)));
    let nan = f32::NAN.to_bits();
    let f = f32::to_bits;

    let cases: &[([u32; 4], Option<f32>)] = &[
        // Normal medians (all orderings).
        ([f(1.0), f(2.0), f(3.0), 0], Some(2.0)),
        ([f(3.0), f(1.0), f(2.0), 0], Some(2.0)),
        ([f(-5.0), f(0.0), f(5.0), 0], Some(0.0)),
        ([f(1.0), f(1.0), f(2.0), 0], Some(1.0)),
        // One NaN: RDNA2 returns min3 of the non-NaN operands.
        ([f(1.0), f(2.0), nan, 0], Some(1.0)),
        ([nan, f(1.0), f(0.0), 0], Some(0.0)),
        ([nan, f(0.0), f(1.0), 0], Some(0.0)),
        ([f(2.0), nan, f(1.0), 0], Some(1.0)),
        ([f(-3.0), nan, f(4.0), 0], Some(-3.0)),
        // Two NaNs: returns the sole non-NaN operand.
        ([nan, f(5.0), nan, 0], Some(5.0)),
        ([nan, nan, f(-2.0), 0], Some(-2.0)),
        ([f(7.0), nan, nan, 0], Some(7.0)),
        // Three NaNs: returns NaN.
        ([nan, nan, nan, 0], None),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert_eq!(
                got_f,
                want,
                "{backend}: v_med3_f32({:?}, {:?}, {:?}) = {got_f} ({got:#010x}), want {want}",
                f32::from_bits(inp[0]),
                f32::from_bits(inp[1]),
                f32::from_bits(inp[2]),
            ),
            None => assert!(
                got_f.is_nan(),
                "{backend}: v_med3_f32(NaN, NaN, NaN) = {got_f} ({got:#010x}), want NaN",
            ),
        }
    });
}

/// RDNA2 orders -0 below +0 in its maximums and minimums; DXIL's FMax and
/// FMin compare and select, which can give either zero.
#[test]
fn max_and_min_order_negative_zero_below_positive_zero() {
    let (pz, nz) = (0_u32, 0x8000_0000_u32);
    // Each case has a -0 and a +0 among its first two operands.
    let cases = [
        [nz, pz, nz, 0],
        [pz, nz, nz, 0],
        [nz, pz, pz, 0],
        [pz, nz, pz, 0],
    ];
    let ops = [
        ("v_max_f32", 0x110, pz),
        ("v_min_f32", 0x10F, nz),
        ("v_max3_f32", 0x154, pz),
        ("v_min3_f32", 0x151, nz),
    ];
    for (name, op, want) in ops {
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_cases(&shader, &cases, |backend, _, inp, got| {
            assert_eq!(got, want, "{backend}: {name} {inp:x?}");
        });
    }
}

#[test]
fn v_med3_f16_matches_rdna2_with_nan() {
    // v_med3_f16 v0, v1, v2, v3 (VOP3 opcode 0x357)
    let shader = build_valu_cs(&vop3(0x357, 0, vgpr(1), vgpr(2), vgpr(3)));
    let h0 = 0x0000u32; // 0.0
    let h1 = 0x3C00u32; // 1.0
    let h2 = 0x4000u32; // 2.0
    let h3 = 0x4200u32; // 3.0
    let h5 = 0x4500u32; // 5.0
    let hn2 = 0xC000u32; // -2.0
    let nan = 0x7E00u32;

    let cases: &[([u32; 4], Option<u16>)] = &[
        ([h1, h2, h3, 0], Some(h2 as u16)),
        ([hn2, h0, h3, 0], Some(h0 as u16)),
        ([h1, h2, nan, 0], Some(h1 as u16)),
        ([nan, h1, h0, 0], Some(h0 as u16)),
        ([nan, h0, h1, 0], Some(h0 as u16)),
        ([h2, nan, h1, 0], Some(h1 as u16)),
        ([nan, h5, nan, 0], Some(h5 as u16)),
        ([nan, nan, nan, 0], None),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => assert_eq!(
                got_h, want,
                "{backend}: v_med3_f16({:#06x}, {:#06x}, {:#06x}) = {got_h:#06x}, want {want:#06x}",
                inp[0], inp[1], inp[2],
            ),
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_med3_f16(NaN, NaN, NaN) = {got_h:#06x}, want NaN",
            ),
        }
    });
}

/// `v_cmp_lg_*` is "less or greater": ordered and not equal, so false when
/// either operand is a NaN (RDNA2 ISA; the same on gfx1036 hardware).
#[test]
fn v_cmp_lg_is_false_for_nan() {
    // v_cmp_lg_{f32,f16}_e64 s20, v1, v2 (VOPC 0x005 / 0x0cd in VOP3);
    // v_cndmask_b32_e64 v0, 0, 1, s20 (VOP3 0x101)
    let nan = f32::NAN.to_bits();
    let (inf, ninf) = (f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits());
    let f = f32::to_bits;
    let f32_cases: &[([u32; 4], u32)] = &[
        ([f(1.0), f(2.0), 0, 0], 1),
        ([f(2.0), f(1.0), 0, 0], 1),
        ([f(1.0), f(1.0), 0, 0], 0),
        ([f(0.0), f(-0.0), 0, 0], 0),
        ([inf, ninf, 0, 0], 1),
        ([inf, inf, 0, 0], 0),
        ([nan, f(1.0), 0, 0], 0),
        ([f(1.0), nan, 0, 0], 0),
        ([nan, nan, 0, 0], 0),
        ([0x7F80_0001, f(0.0), 0, 0], 0), // a signalling NaN
    ];
    let f16_cases: &[([u32; 4], u32)] = &[
        ([0x3C00, 0x4000, 0, 0], 1),
        ([0x4000, 0x3C00, 0, 0], 1),
        ([0x3C00, 0x3C00, 0, 0], 0),
        ([0x0000, 0x8000, 0, 0], 0),
        ([0x7C00, 0xFC00, 0, 0], 1),
        ([0x7E00, 0x3C00, 0, 0], 0),
        ([0x3C00, 0x7E00, 0, 0], 0),
        ([0x7E00, 0x7E00, 0, 0], 0),
        ([0x7C01, 0x0000, 0, 0], 0),           // a signalling NaN
        ([0xABCD_3C00, 0x1234_7E00, 0, 0], 0), // only the low halves are read
    ];
    for (op, what, cases) in [
        (0x005u16, "v_cmp_lg_f32", f32_cases),
        (0x0cd, "v_cmp_lg_f16", f16_cases),
    ] {
        let mut body = vop3(op, 20, vgpr(1), vgpr(2), 0x80).to_vec();
        body.extend_from_slice(&vop3(0x101, 0, 0x80, 0x81, sgpr(20)));
        let shader = build_valu_cs(&body);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
        run_cases(&shader, &inputs, |backend, i, inp, got| {
            let want = cases[i].1;
            assert_eq!(
                got, want,
                "{backend}: {what}({:#010x}, {:#010x}) = {got}, want {want}",
                inp[0], inp[1],
            );
        });
    }
}

/// `v_cmp_f_*` is false and `v_cmp_tru_*` true whatever the operands, NaNs
/// included (RDNA2 ISA). As `fcmp false`/`fcmp true` WARP removed its device
/// at the first dispatch.
#[test]
fn float_compares_that_are_always_false_or_true() {
    let nan = f32::NAN.to_bits();
    let f = f32::to_bits;
    let f32_inputs = [
        [f(1.0), f(2.0), 0, 0],
        [f(1.0), f(1.0), 0, 0],
        [nan, f(1.0), 0, 0],
        [nan, nan, 0, 0],
    ];
    let f16_inputs = [
        [0x3C00, 0x4000, 0, 0],
        [0x3C00, 0x3C00, 0, 0],
        [0x7E00, 0x3C00, 0, 0],
        [0x7E00, 0x7E00, 0, 0],
    ];
    // v_cmp_*_e64 s20, v1, v2; v_cndmask_b32_e64 v0, 0, 1, s20
    for (op, what, inputs, want) in [
        (0x000u16, "v_cmp_f_f32", f32_inputs, 0),
        (0x00f, "v_cmp_tru_f32", f32_inputs, 1),
        (0x0c8, "v_cmp_f_f16", f16_inputs, 0),
        (0x0ef, "v_cmp_tru_f16", f16_inputs, 1),
    ] {
        let mut body = vop3(op, 20, vgpr(1), vgpr(2), 0x80).to_vec();
        body.extend_from_slice(&vop3(0x101, 0, 0x80, 0x81, sgpr(20)));
        let shader = build_valu_cs(&body);
        run_cases(&shader, &inputs, |backend, _, inp, got| {
            assert_eq!(
                got, want,
                "{backend}: {what}({:#010x}, {:#010x}) = {got}, want {want}",
                inp[0], inp[1],
            );
        });
    }
}

#[test]
fn v_fma_legacy_f32_follows_the_d3d9_zero_rule() {
    // v_fma_legacy_f32 v0, v1, v2, v3 (VOP3 opcode 0x140 on RDNA2)
    let shader = build_valu_cs(&vop3(0x140, 0, vgpr(1), vgpr(2), vgpr(3)));
    let f = f32::to_bits;
    let cases: &[([u32; 4], u32)] = &[
        ([f(2.0), f(3.0), f(1.0), 0], f(7.0)),
        // A zero factor gives a zero product, whatever the other one is.
        ([0, f(f32::INFINITY), f(1.5), 0], f(1.5)),
        ([f(f32::NAN), 0, f(-2.0), 0], f(-2.0)),
    ];
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, _, got| {
        let want = cases[i].1;
        assert_eq!(got, want, "{backend}: case {i}: {got:#x}, want {want:#x}");
    });
}

/// The f16 nearest to `x`, ties to even, as the console's conversions
/// round (MODE's default); found by search over the f16 values, so it does
/// not share the lowering's bit arithmetic.
fn f16_nearest_reference(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7E00;
    }
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = f64::from(x.abs());
    if a >= 65520.0 {
        return sign | 0x7C00;
    }
    // The largest finite half at or below `a` (halves order as their bits).
    let (mut lo, mut hi) = (0u16, 0x7BFF);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if f64::from(f16_to_f32(mid)) <= a {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let below = f64::from(f16_to_f32(lo));
    let above = if lo == 0x7BFF {
        65536.0
    } else {
        f64::from(f16_to_f32(lo + 1))
    };
    let pick = if a - below < above - a || (a - below == above - a && lo % 2 == 0) {
        lo
    } else {
        lo + 1
    };
    sign | pick
}

#[test]
fn f32_to_f16_rounds_to_nearest_even() {
    // Midpoints between neighbouring halves (ties), the f32 next to them, and
    // a spread of f32 values from below the smallest subnormal to past 65504.
    let mut inputs: Vec<f32> = Vec::new();
    for h in (0x0000u16..0x7BFF)
        .step_by(613)
        .chain([0x0000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0x3C01, 0x7BFE])
    {
        let mid = ((f64::from(f16_to_f32(h)) + f64::from(f16_to_f32(h + 1))) / 2.0) as f32;
        inputs.extend([
            mid,
            -mid,
            f32::from_bits(mid.to_bits() + 1),
            f32::from_bits(mid.to_bits() - 1),
        ]);
    }
    let mut bits = 0x3280_0000u32; // 2^-26
    while bits < 0x4790_0000 {
        inputs.push(f32::from_bits(bits));
        bits += 0x0013_3F7D;
    }
    inputs.extend([
        65504.0,
        65519.99,
        65520.0,
        1.0e6,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.0,
        2.0f32.powi(-25),
        f32::MIN_POSITIVE,
    ]);
    // v_mov_b32 v0, 0; v_cvt_f16_f32 v0, v1 (VOP1 0x00a).
    let shader = build_valu_cs(&[vop1(0x001, 0, 128), vop1(0x00A, 0, vgpr(1))]);
    let cases: Vec<[u32; 4]> = inputs.iter().map(|x| [x.to_bits(), 0, 0, 0]).collect();
    run_cases(&shader, &cases, |backend, i, _, got| {
        let (x, want) = (inputs[i], f16_nearest_reference(inputs[i]));
        let got_h = got as u16;
        if is_f16_nan(want) {
            assert!(
                is_f16_nan(got_h),
                "{backend}: v_cvt_f16_f32({x:e}) = {got_h:#06x}, want NaN"
            );
        } else {
            assert_eq!(
                got_h,
                want,
                "{backend}: v_cvt_f16_f32({x:e} = {:#010x}) = {got_h:#06x}, want {want:#06x}",
                x.to_bits()
            );
        }
    });
    // f16 arithmetic narrows the same way: 1 + 2^-10 plus 2^-11 is a tie
    // that goes to the even 1 + 2^-9 (toward zero would give 1 + 2^-10).
    let mut body = vec![vop1(0x001, 0, 128)];
    body.extend_from_slice(&vop3(0x132, 0, vgpr(1), vgpr(2), 0)); // v_add_f16 v0, v1, v2
    let add = build_valu_cs(&body);
    run_cases(
        &add,
        &[[0x3C01, 0x1000, 0, 0], [0x7BFF, 0x5000, 0, 0]],
        |backend, i, _, got| {
            let want = [0x3C02u32, 0x7C00][i];
            assert_eq!(
                got, want,
                "{backend}: v_add_f16 case {i} = {got:#06x}, want {want:#06x}"
            );
        },
    );
    // v_cvt_pkrtz_f16_f32 still rounds toward zero: 1 + 3/2048 to 1 + 2^-10,
    // 1e6 to the largest finite half, -1e-8 to -0.
    let pkrtz = build_valu_cs(&vop3(0x12F, 0, vgpr(1), vgpr(2), 0));
    let (a, b) = ((1.0f32 + 3.0 / 2048.0).to_bits(), 1.0e6f32.to_bits());
    run_cases(
        &pkrtz,
        &[[a, b, 0, 0], [(-1.0e-8f32).to_bits(), a, 0, 0]],
        |backend, i, _, got| {
            let want = [0x7BFF_3C01u32, 0x3C01_8000][i];
            assert_eq!(
                got, want,
                "{backend}: v_cvt_pkrtz_f16_f32 case {i} = {got:#010x}, want {want:#010x}"
            );
        },
    );
}

#[test]
fn v_fract_f32_never_returns_one() {
    // v_fract_f32 v0, v1 (VOP1 opcode 0x020)
    let shader = build_valu_cs(&[vop1(0x020, 0, vgpr(1))]);
    let f = f32::to_bits;
    let below_one = 0x3F7F_FFFFu32;

    let cases: &[(u32, Option<u32>)] = &[
        // Tiny negatives: must clamp strictly below 1.0 (not 0x3f800000).
        (f(-1e-10), Some(below_one)),
        (f(-1e-8), Some(below_one)),
        (f(-2.0f32.powi(-25)), Some(below_one)),
        (f(-2.0f32.powi(-24)), Some(below_one)),
        // Normal values.
        (f(0.0), Some(f(0.0))),
        (f(-0.0), Some(f(0.0))),
        (f(0.25), Some(f(0.25))),
        (f(3.75), Some(f(0.75))),
        (f(-0.25), Some(f(0.75))),
        (f(-3.25), Some(f(0.75))),
        (f(1.0), Some(f(0.0))),
        (f(-1.0), Some(f(0.0))),
        // Non-finite inputs yield NaN.
        (f(f32::NAN), None),
        (f(f32::INFINITY), None),
        (f(f32::NEG_INFINITY), None),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|&(x, _)| [x, 0, 0, 0]).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        match expect {
            Some(want) => assert_eq!(
                got,
                want,
                "{backend}: v_fract_f32({:?} / {:#010x}) = {got:#010x} ({:?}), want {want:#010x}",
                f32::from_bits(inp[0]),
                inp[0],
                f32::from_bits(got),
            ),
            None => assert!(
                f32::from_bits(got).is_nan(),
                "{backend}: v_fract_f32({:?}) = {got:#010x}, want NaN",
                f32::from_bits(inp[0]),
            ),
        }
    });
}

#[test]
fn v_fract_f16_never_returns_one() {
    // v_fract_f16 v0, v1 (VOP1 opcode 0x05f)
    let shader = build_valu_cs(&[vop1(0x05f, 0, vgpr(1))]);
    let below_one = 0x3BFFu16; // 1.0 - 2^-11

    assert_eq!(f16_to_f32(0x9400), -2.0f32.powi(-10));
    assert_eq!(f16_to_f32(0x9000), -2.0f32.powi(-11));
    assert_eq!(f16_to_f32(0x8C00), -2.0f32.powi(-12));

    let cases: &[(u16, Option<u16>)] = &[
        // Negatives in (-2^-11, 0): must clamp to 0x3BFF, never 0x3C00 (1.0).
        (0x8C00, Some(below_one)), // -2^-12
        (0x8400, Some(below_one)), // -2^-14
        (0x8001, Some(below_one)), // -2^-24 (smallest negative f16 subnormal)
        (0x9000, Some(below_one)), // -2^-11 (exact 1 - 2^-11 = 0x3BFF)
        (0x9400, Some(0x3BFE)),    // -2^-10 (exact 1 - 2^-10 = 0x3BFE)
        // Normal values.
        (0x0000, Some(0x0000)), // 0.0 -> 0.0
        (0x3400, Some(0x3400)), // 0.25 -> 0.25
        (0xB400, Some(0x3A00)), // -0.25 -> 0.75
        (0x4300, Some(0x3800)), // 3.5 -> 0.5
        (0x3C00, Some(0x0000)), // 1.0 -> 0.0
        // Non-finite inputs yield NaN.
        (0x7E00, None), // NaN
        (0x7C00, None), // +inf
        (0xFC00, None), // -inf
    ];

    let inputs: Vec<[u32; 4]> = cases
        .iter()
        .map(|&(x, _)| [u32::from(x), 0, 0, 0])
        .collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => assert_eq!(
                got_h, want,
                "{backend}: v_fract_f16({:#06x}) = {got_h:#06x}, want {want:#06x}",
                inp[0],
            ),
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_fract_f16({:#06x}) = {got_h:#06x}, want NaN",
                inp[0],
            ),
        }
    });
}

/// RDNA2's flt16_to_snorm16 / flt16_to_unorm16: clamp, scale by 32767 or
/// 65535, round the exact product to nearest even; NaN gives 0.
fn cvt_norm16_reference(bits: u16, signed: bool) -> u16 {
    let x = f16_to_f32(bits);
    if x.is_nan() {
        return 0;
    }
    let (lo, scale) = if signed {
        (-1.0, 32767.0)
    } else {
        (0.0, 65535.0)
    };
    // f64 holds the product of an f16 and a 16-bit scale exactly.
    let p = f64::from(x.clamp(lo, 1.0)) * scale;
    p.round_ties_even() as i32 as u16
}

#[test]
fn v_cvt_norm_i16_and_u16_f16_round_the_exact_product() {
    // Every 251st f16 pattern, plus the values where an f32 product would
    // round before the rounding to an integer, ties, and the edges.
    let mut bits: Vec<u16> = (0..=u16::MAX).step_by(251).collect();
    bits.extend([
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3800, 0xB800, 0x3801, 0xB801, 0x37FF,
        0x3BFF, 0xBBFF, 0x3C00, 0xBC00, 0x3C01, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01,
        0x3A9B, 0xBA9B, 0x2E66, 0x1400,
    ]);
    for (op, signed, what) in [
        (0x063u16, true, "v_cvt_norm_i16_f16"),
        (0x064, false, "v_cvt_norm_u16_f16"),
    ] {
        // v_cvt_norm_*16_f16 v0, v1 (VOP1); v0's high half starts at 0.
        let shader = build_valu_cs(&[vop1(0x001, 0, 128), vop1(op, 0, vgpr(1))]);
        let inputs: Vec<[u32; 4]> = bits.iter().map(|&b| [u32::from(b), 0, 0, 0]).collect();
        run_cases(&shader, &inputs, |backend, i, _, got| {
            let want = cvt_norm16_reference(bits[i], signed);
            assert_eq!(
                got,
                u32::from(want),
                "{backend}: {what}({:#06x}) = {got:#010x}, want {want:#06x}",
                bits[i],
            );
        });
    }
}

#[test]
fn v_sin_and_v_cos_f32_reduce_large_turns() {
    let sin_shader = build_valu_cs(&[vop1(0x035, 0, vgpr(1))]);
    let cos_shader = build_valu_cs(&[vop1(0x036, 0, vgpr(1))]);
    let f = f32::to_bits;
    let half_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

    let sin_cases: &[(f32, Option<f32>)] = &[
        (0.0, Some(0.0)),
        (0.25, Some(1.0)),
        (255.0, Some(0.0)),
        (255.25, Some(1.0)),
        (255.5, Some(0.0)),
        (-255.25, Some(-1.0)),
        (10_000.125, Some(half_sqrt2)),
        (f32::NAN, None),
        (f32::INFINITY, None),
        (f32::NEG_INFINITY, None),
    ];
    let sin_inputs: Vec<[u32; 4]> = sin_cases.iter().map(|&(x, _)| [f(x), 0, 0, 0]).collect();
    run_cases(&sin_shader, &sin_inputs, |backend, i, inp, got| {
        let expect = sin_cases[i].1;
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert!(
                (got_f - want).abs() < 1e-5,
                "{backend}: v_sin_f32({}) = {got_f}, want {want} (err = {})",
                f32::from_bits(inp[0]),
                (got_f - want).abs(),
            ),
            None => assert!(
                got_f.is_nan(),
                "{backend}: v_sin_f32({}) = {got_f}, want NaN",
                f32::from_bits(inp[0]),
            ),
        }
    });

    let cos_cases: &[(f32, Option<f32>)] = &[
        (0.0, Some(1.0)),
        (0.25, Some(0.0)),
        (255.0, Some(1.0)),
        (255.25, Some(0.0)),
        (255.5, Some(-1.0)),
        (-255.5, Some(-1.0)),
        (10_000.125, Some(half_sqrt2)),
        (f32::NAN, None),
        (f32::INFINITY, None),
        (f32::NEG_INFINITY, None),
    ];
    let cos_inputs: Vec<[u32; 4]> = cos_cases.iter().map(|&(x, _)| [f(x), 0, 0, 0]).collect();
    run_cases(&cos_shader, &cos_inputs, |backend, i, inp, got| {
        let expect = cos_cases[i].1;
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert!(
                (got_f - want).abs() < 1e-5,
                "{backend}: v_cos_f32({}) = {got_f}, want {want} (err = {})",
                f32::from_bits(inp[0]),
                (got_f - want).abs(),
            ),
            None => assert!(
                got_f.is_nan(),
                "{backend}: v_cos_f32({}) = {got_f}, want NaN",
                f32::from_bits(inp[0]),
            ),
        }
    });

    // Main's `trig_turns` preserves sin(-0.0) = -0.0 and produces exact +0.0 at
    // half-turns (sin) and quarter-turns (cos).
    let exact_sin: &[(u32, u32)] = &[
        (0x8000_0000, 0x8000_0000), // sin(-0.0) = -0.0
        (f(255.0), 0),              // sin(255.0) = +0.0
        (f(255.5), 0),              // sin(255.5) = +0.0
    ];
    let exact_sin_in: Vec<[u32; 4]> = exact_sin.iter().map(|&(x, _)| [x, 0, 0, 0]).collect();
    run_cases(&sin_shader, &exact_sin_in, |backend, i, inp, got| {
        let want = exact_sin[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_sin_f32({:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0],
        );
    });
    let exact_cos: &[(u32, u32)] = &[
        (f(0.25), 0),   // cos(0.25) = +0.0
        (f(255.25), 0), // cos(255.25) = +0.0
    ];
    let exact_cos_in: Vec<[u32; 4]> = exact_cos.iter().map(|&(x, _)| [x, 0, 0, 0]).collect();
    run_cases(&cos_shader, &exact_cos_in, |backend, i, inp, got| {
        let want = exact_cos[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cos_f32({:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0],
        );
    });
}

#[test]
fn v_cvt_u16_and_i16_f16_saturate() {
    // v_mov_b32 v0, 0; v_cvt_u16_f16 / v_cvt_i16_f16 v0, v1 (VOP1 0x052 / 0x053).
    let cases: &[(u16, u16, u16)] = &[
        // (f16 input, u16 result, i16 result)
        (0x0000, 0, 0),          // 0
        (0x8000, 0, 0),          // -0
        (0x3E00, 1, 1),          // 1.5 -> 1 (toward zero)
        (0xBE00, 0, 0xFFFF),     // -1.5 -> 0 / -1
        (0x57D0, 125, 125),      // 125.0
        (0x7800, 32768, 32767),  // 32768 saturates i16
        (0x77FF, 32752, 32752),  // 32752, the largest f16 below 32768
        (0xF800, 0, 0x8000),     // -32768 fits i16
        (0xF801, 0, 0x8000),     // -32800 saturates i16
        (0x7BFF, 65504, 32767),  // max finite f16
        (0xFBFF, 0, 0x8000),     // -65504
        (0x7C00, 0xFFFF, 32767), // +inf
        (0xFC00, 0, 0x8000),     // -inf
        (0x7E00, 0, 0),          // NaN
        (0xFE00, 0, 0),          // -NaN
        (0x0001, 0, 0),          // smallest subnormal
    ];
    for (op, what, pick) in [
        (0x052u16, "v_cvt_u16_f16", 0usize),
        (0x053, "v_cvt_i16_f16", 1),
    ] {
        let shader = build_valu_cs(&[vop1(0x001, 0, 128), vop1(op, 0, vgpr(1))]);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| [u32::from(c.0), 0, 0, 0]).collect();
        run_cases(&shader, &inputs, |backend, i, _, got| {
            let want = if pick == 0 { cases[i].1 } else { cases[i].2 };
            assert_eq!(
                got,
                u32::from(want),
                "{backend}: {what}({:#06x}) = {got:#010x}, want {want:#06x}",
                cases[i].0,
            );
        });
    }
}

#[test]
fn v_sin_and_v_cos_f16_reduce_large_turns() {
    let sin_shader = build_valu_cs(&[vop1(0x060, 0, vgpr(1))]);
    let cos_shader = build_valu_cs(&[vop1(0x061, 0, vgpr(1))]);

    // Sanity-check the f16 bit encodings of large turns.
    assert_eq!(f16_to_f32(0x5BF8), 255.0);
    assert_eq!(f16_to_f32(0x5BFA), 255.25);
    assert_eq!(f16_to_f32(0x5BFC), 255.5);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);

    let sin_cases: &[(u16, Option<f32>)] = &[
        (0x5BF8, Some(0.0)),  // 255.0
        (0x5BFA, Some(1.0)),  // 255.25
        (0x5BFC, Some(0.0)),  // 255.5
        (0xDBFA, Some(-1.0)), // -255.25
        (0x7BFF, Some(0.0)),  // 65504.0 (largest finite f16, exact integer)
        (0x7E00, None),       // NaN
        (0x7C00, None),       // +inf
        (0xFC00, None),       // -inf
    ];
    let sin_inputs: Vec<[u32; 4]> = sin_cases
        .iter()
        .map(|&(x, _)| [u32::from(x), 0, 0, 0])
        .collect();
    run_cases(&sin_shader, &sin_inputs, |backend, i, inp, got| {
        let expect = sin_cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => {
                let got_f = f16_to_f32(got_h);
                assert!(
                    (got_f - want).abs() < 1e-3,
                    "{backend}: v_sin_f16({:#06x} = {}) = {got_f} ({got_h:#06x}), want {want}",
                    inp[0],
                    f16_to_f32(inp[0] as u16),
                );
            }
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_sin_f16({:#06x}) = {got_h:#06x}, want NaN",
                inp[0],
            ),
        }
    });

    let cos_cases: &[(u16, Option<f32>)] = &[
        (0x5BF8, Some(1.0)),  // 255.0
        (0x5BFA, Some(0.0)),  // 255.25
        (0x5BFC, Some(-1.0)), // 255.5
        (0x7BFF, Some(1.0)),  // 65504.0 (largest finite f16, exact integer)
        (0x7E00, None),       // NaN
        (0x7C00, None),       // +inf
        (0xFC00, None),       // -inf
    ];
    let cos_inputs: Vec<[u32; 4]> = cos_cases
        .iter()
        .map(|&(x, _)| [u32::from(x), 0, 0, 0])
        .collect();
    run_cases(&cos_shader, &cos_inputs, |backend, i, inp, got| {
        let expect = cos_cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => {
                let got_f = f16_to_f32(got_h);
                assert!(
                    (got_f - want).abs() < 1e-3,
                    "{backend}: v_cos_f16({:#06x} = {}) = {got_f} ({got_h:#06x}), want {want}",
                    inp[0],
                    f16_to_f32(inp[0] as u16),
                );
            }
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_cos_f16({:#06x}) = {got_h:#06x}, want NaN",
                inp[0],
            ),
        }
    });
}

/// A 32-bit literal in a signed 64-bit operand is sign-extended (an
/// unsigned one's is zero-extended): -100 compared with `v[1:2]`, and
/// shifted by `s_ashr_i64`.
#[test]
fn signed_64_bit_operands_sign_extend_their_literal() {
    const MINUS_100: u32 = -100_i32 as u32;
    let check = |name: &str, body: &[u32], cases: &[([u32; 4], u32)]| {
        let shader = build_valu_cs(body);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
        run_cases(&shader, &inputs, |backend, i, inp, got| {
            let want = cases[i].1;
            assert_eq!(got, want, "{backend}: {name} {inp:x?}");
        });
    };
    // v_cmp_*_i64 s6, v[1:2], -100 (VOP3, literal src1), then
    // v_cndmask_b32 v0, 0, 1, s6.
    let compare = |op: u16| {
        let [a, b] = vop3(op, 6, vgpr(1), 255, 0);
        let [c, d] = vop3(0x101, 0, 0x80, 0x81, sgpr(6));
        [a, b, MINUS_100, c, d]
    };
    // An i64 as the two input dwords of `v[1:2]`.
    let pair = |n: i64| [n as u32, (n >> 32) as u32, 0, 0];
    let eq = [(pair(-100), 1), ([MINUS_100, 0, 0, 0], 0), (pair(0), 0)];
    check("v_cmp_eq_i64", &compare(0x0A2), &eq);
    let lt = [(pair(-200), 1), (pair(-50), 0), (pair(0), 0)];
    check("v_cmp_lt_i64", &compare(0x0A1), &lt);
    // s_ashr_i64 s[6:7], -100, 4; v_mov_b32 v0, s7: the high dword.
    let ashr = [sop2(0x23, 6, 255, 0x84), MINUS_100, vop1(0x001, 0, sgpr(7))];
    check("s_ashr_i64", &ashr, &[([0; 4], u32::MAX)]);
}

/// VOP3P `op vdst, src0, src1, src2` with its packed modifiers: `op_sel` and
/// `op_sel_hi` pick each source's half for the low and high lanes of the
/// operation (bit k for source k), `neg_lo`/`neg_hi` negate them.
#[allow(clippy::too_many_arguments)]
const fn vop3p_mods(
    op: u8,
    vdst: u8,
    [src0, src1, src2]: [u16; 3],
    op_sel: u8,
    op_sel_hi: u8,
    neg_lo: u8,
    neg_hi: u8,
    clamp: bool,
) -> [u32; 2] {
    [
        0x33 << 26
            | (op as u32 & 0x7F) << 16
            | (clamp as u32) << 15
            | (op_sel_hi as u32 >> 2 & 1) << 14
            | (op_sel as u32 & 7) << 11
            | (neg_hi as u32 & 7) << 8
            | vdst as u32,
        (src0 as u32 & 0x1FF)
            | (src1 as u32 & 0x1FF) << 9
            | (src2 as u32 & 0x1FF) << 18
            | (op_sel_hi as u32 & 3) << 27
            | (neg_lo as u32 & 7) << 29,
    ]
}

/// Inputs `[src0, src1, src2, _]` and the f32 bits RDNA2 gives for
/// `src0.f16[0] * src1.f16[0] + src0.f16[1] * src1.f16[1] + src2.f32`: f16
/// products are exact in f32, so 65504 * 65504 does not overflow as it would
/// in f16.
const DOT2_F32_F16_CASES: &[([u32; 4], u32)] = &[
    // (1, 2) . (3, 4) + 0.5 = 11.5
    ([0x4000_3c00, 0x4400_4200, 0x3f00_0000, 0], 0x4138_0000),
    // (-1.5, 0.25) . (2, -8) - 1 = -6
    ([0x3400_be00, 0xc800_4000, 0xbf80_0000, 0], 0xc0c0_0000),
    // (65504, 65504) . (65504, 0) + 0 = 4290774016
    ([0x7bff_7bff, 0x0000_7bff, 0, 0], 0x4f7f_c004),
    // (inf, 0) . (1, 0) + 0 = inf
    ([0x0000_7c00, 0x0000_3c00, 0, 0], 0x7f80_0000),
];

#[test]
fn v_dot2_f32_f16_sums_f16_products_in_f32() {
    // v0 = v_dot2_f32_f16 v1, v2, v3 (no modifiers: op_sel_hi = 0b111)
    let body = vop3p_mods(0x13, 0, [vgpr(1), vgpr(2), vgpr(3)], 0, 0b111, 0, 0, false);
    let shader = build_valu_cs(&body);
    let inputs: Vec<[u32; 4]> = DOT2_F32_F16_CASES.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = DOT2_F32_F16_CASES[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_dot2_f32_f16({:#010x}, {:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });
}

#[test]
fn v_dot2_f32_f16_applies_op_sel_and_negation_per_half() {
    // src0's halves swapped (op_sel bit 0 set, op_sel_hi bit 0 clear), src1's
    // low half negated (neg_lo bit 1), src0's high-lane half negated (neg_hi
    // bit 0): (1, 2) . (3, 4) + 0.5 becomes 2 * -3 + -1 * 4 + 0.5 = -9.5.
    let body = vop3p_mods(
        0x13,
        0,
        [vgpr(1), vgpr(2), vgpr(3)],
        0b001,
        0b110,
        0b010,
        0b001,
        false,
    );
    let shader = build_valu_cs(&body);
    let cases: &[([u32; 4], u32)] = &[
        ([0x4000_3c00, 0x4400_4200, 0x3f00_0000, 0], 0xc118_0000),
        // (-1.5, 0.25) . (2, -8) - 1 with the same modifiers:
        // 0.25 * -2 + 1.5 * -8 - 1 = -13.5
        ([0x3400_be00, 0xc800_4000, 0xbf80_0000, 0], 0xc158_0000),
    ];
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_dot2_f32_f16 with modifiers({:#010x}, {:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });
}

#[test]
fn v_dot2_f32_f16_clamps_to_zero_one() {
    let body = vop3p_mods(0x13, 0, [vgpr(1), vgpr(2), vgpr(3)], 0, 0b111, 0, 0, true);
    let shader = build_valu_cs(&body);
    let cases: &[([u32; 4], u32)] = &[
        // 11.5 clamps to 1.0, -6 to 0.0
        ([0x4000_3c00, 0x4400_4200, 0x3f00_0000, 0], 0x3f80_0000),
        ([0x3400_be00, 0xc800_4000, 0xbf80_0000, 0], 0),
    ];
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_dot2_f32_f16 clamp({:#010x}, {:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });
}

#[test]
fn v_dot2c_f32_f16_accumulates_into_its_destination() {
    // v3 = v_dot2c_f32_f16 v1, v2 (v3 += v1 . v2), then v0 = v3.
    let body = [vop2(0x02, 3, vgpr(1), 2), vop1(0x001, 0, vgpr(3))];
    let shader = build_valu_cs(&body);
    let inputs: Vec<[u32; 4]> = DOT2_F32_F16_CASES.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = DOT2_F32_F16_CASES[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_dot2c_f32_f16({:#010x}, {:#010x}) + {:#010x} = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });
}

#[test]
fn bfe_signed_and_unsigned_match_rdna2() {
    // v_bfe_i32 v0, v1, v2, v3 (VOP3 opcode 0x149)
    let v_signed = build_valu_cs(&vop3(0x149, 0, vgpr(1), vgpr(2), vgpr(3)));
    // v_bfe_u32 v0, v1, v2, v3 (VOP3 opcode 0x148)
    let v_unsigned = build_valu_cs(&vop3(0x148, 0, vgpr(1), vgpr(2), vgpr(3)));
    // s_bfe_i32 s6, s0, s1 (SOP2 opcode 0x28: s1 = off[4:0] | width[22:16]); v_mov_b32 v0, s6
    let s_signed = build_valu_cs(&[sop2(0x28, 6, 0, 1), vop1(0x001, 0, sgpr(6))]);

    let signed_cases: &[([u32; 4], u32)] = &[
        // Field crosses bit 31: extends from bit 31.
        ([0xd2f9_0159, 28, 16, 0], 0xffff_fffd),
        ([0x8000_0000, 31, 4, 0], 0xffff_ffff),
        ([0x7000_0000, 28, 8, 0], 0x0000_0007),
        // Normal fields inside 32 bits.
        ([0x0000_0080, 4, 4, 0], 0xffff_fff8),
        ([0x0000_0070, 4, 4, 0], 0x0000_0007),
        // Edge widths: 0 yields 0; v_bfe masks width to 5 bits (32 -> 0),
        // while 31 extracts all remaining bits from offset 4.
        ([0xffff_ffff, 4, 0, 0], 0),
        ([0x8000_0000, 4, 31, 0], 0xf800_0000),
    ];
    let v_in: Vec<[u32; 4]> = signed_cases.iter().map(|c| c.0).collect();
    run_cases(&v_signed, &v_in, |backend, i, inp, got| {
        let want = signed_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_bfe_i32({:#010x}, {}, {}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });
    // v_bfe_i32 width is 5-bit (src2[4:0]), so width=32 wraps to 0.
    run_cases(
        &v_signed,
        &[[0x8000_0000, 4, 32, 0]],
        |backend, _, _, got| {
            assert_eq!(got, 0, "{backend}: v_bfe_i32 width 32 should mask to 0");
        },
    );

    // s_bfe_i32 width is 7-bit (src1[22:16]), so width=32 keeps all 32 bits.
    let mut s_cases = signed_cases.to_vec();
    s_cases.push(([0x8000_0000, 4, 32, 0], 0xf800_0000));
    let s_in: Vec<[u32; 4]> = s_cases
        .iter()
        .map(|&(inp, _)| [inp[0], (inp[1] & 31) | ((inp[2] & 0x7F) << 16), 0, 0])
        .collect();
    run_cases(&s_signed, &s_in, |backend, i, inp, got| {
        let want = s_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: s_bfe_i32({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });

    let unsigned_cases: &[([u32; 4], u32)] = &[
        ([0xd2f9_0159, 28, 16, 0], 0x0000_000d),
        ([0x8000_0000, 31, 4, 0], 0x0000_0001),
        ([0xffff_ffff, 4, 0, 0], 0),
        ([0x8000_0000, 4, 31, 0], 0x0800_0000),
    ];
    let u_in: Vec<[u32; 4]> = unsigned_cases.iter().map(|c| c.0).collect();
    run_cases(&v_unsigned, &u_in, |backend, i, inp, got| {
        let want = unsigned_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_bfe_u32({:#010x}, {}, {}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });
}

#[test]
fn v_cmp_class_f16_matches_rdna2() {
    // v_cmp_class_f16_e64 s6, v1, v2 (VOP3 opcode 0x08f); v_cndmask_b32_e64 v0, 0, 1, s6
    let cmp_lo = build_valu_cs(&[
        vop3(0x08f, 6, vgpr(1), vgpr(2), 0)[0],
        vop3(0x08f, 6, vgpr(1), vgpr(2), 0)[1],
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[0],
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[1],
    ]);
    // Same with op_sel:[1,0] (high half of v1) + neg on src0 (bit 29 of w1).
    let [mut w0, mut w1] = vop3(0x08f, 6, vgpr(1), vgpr(2), 0);
    w0 |= 1 << 11; // opsel[0] = 1 (high half)
    w1 |= 1 << 29; // neg[0] = 1
    let cmp_hi_neg = build_valu_cs(&[
        w0,
        w1,
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[0],
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[1],
    ]);

    // All 10 IEEE-754 binary16 classes: bit k corresponds to class k.
    let classes: &[(u32, u32)] = &[
        (0x7C01, 0), // sNaN (+sNaN, quiet bit 0x0200 clear)
        (0xFDFF, 0), // -sNaN (sign ignored for NaNs)
        (0x7E00, 1), // +qNaN
        (0xFE01, 1), // -qNaN
        (0xFC00, 2), // -inf
        (0xBC00, 3), // -normal (-1.0)
        (0x8001, 4), // -denormal
        (0x8000, 5), // -0.0
        (0x0000, 6), // +0.0
        (0x0001, 7), // +denormal
        (0x3C00, 8), // +normal (+1.0)
        (0x7C00, 9), // +inf
    ];
    let mut cases = Vec::new();
    for &(bits, cls) in classes {
        // Exact class bit -> true; complement of class bit across all 10 bits -> false.
        cases.push(([bits, 1u32 << cls, 0, 0], 1u32));
        cases.push(([bits, 0x3FF & !(1u32 << cls), 0, 0], 0u32));
    }
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&cmp_lo, &inputs, |backend, i, inp, got| {
        let want = cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cmp_class_f16({:#06x}, {:#05x}) = {got}, want {want}",
            inp[0], inp[1],
        );
    });

    // High half with neg: high half 0x3C00 (+1.0) negated -> -normal (class 3);
    // high half 0x7C01 (+sNaN) negated -> still sNaN (class 0, not quieted).
    let hi_cases: &[([u32; 4], u32)] = &[
        ([0x3C00_0000, 1 << 3, 0, 0], 1),
        ([0x3C00_0000, 1 << 8, 0, 0], 0),
        ([0x7C01_FFFF, 1 << 0, 0, 0], 1),
        ([0x7C01_FFFF, 1 << 1, 0, 0], 0),
    ];
    let hi_in: Vec<[u32; 4]> = hi_cases.iter().map(|c| c.0).collect();
    run_cases(&cmp_hi_neg, &hi_in, |backend, i, inp, got| {
        let want = hi_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cmp_class_f16(-hi({:#010x}), {:#05x}) = {got}, want {want}",
            inp[0], inp[1],
        );
    });
}

#[test]
fn v_mul_legacy_f32_treats_denormals_as_zero() {
    // v_mul_legacy_f32 v0, v1, v2 (VOP2 opcode 0x007 in its VOP3 encoding)
    let shader = build_valu_cs(&vop3(0x107, 0, vgpr(1), vgpr(2), vgpr(0)));
    let f = f32::to_bits;
    let (denorm, neg_denorm, min_normal) = (0x0000_0001u32, 0x8040_0000u32, 0x0080_0000u32);

    let cases: &[(u32, u32, u32)] = &[
        // Zero or denormal times anything, non-finite included, is +0.
        (f(0.0), f(f32::INFINITY), f(0.0)),
        (f(-0.0), f(f32::NAN), f(0.0)),
        (f(f32::NAN), f(0.0), f(0.0)),
        (denorm, f(f32::INFINITY), f(0.0)),
        (f(f32::NAN), neg_denorm, f(0.0)),
        (denorm, f(2.0f32.powi(100)), f(0.0)),
        // The smallest normal is not zero.
        (min_normal, f(2.0), f(f32::MIN_POSITIVE * 2.0)),
        // Ordinary products.
        (f(1.5), f(-4.0), f(-6.0)),
        (f(3.0), f(0.5), f(1.5)),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|&(a, b, _)| [a, b, 0, 0]).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = cases[i].2;
        assert_eq!(
            got, want,
            "{backend}: v_mul_legacy_f32({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });
}

/// Builds, validates and runs a single-wave compute shader (`32` threads in
/// Wave32, `64` in Wave64, with zero LDS allocated) where `body` leaves each
/// lane's result in `v3`, stored to dword `threadIdInGroup.x` of a raw UAV.
fn run_wave_cs(wave64: bool, body: &[u32], mut check: impl FnMut(&str, &[u32])) {
    let wave = if wave64 { 64 } else { 32 };
    let mut words = Vec::new();
    // s[4:5] = descriptor table address (heap index 0 -> byte offset 0).
    words.push(s_mov_b32(5, 0x80)); // inline constant 0
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(body);
    // v7 = v0 << 2 (per-lane byte offset in the output UAV).
    words.push(vop2(0x1A, 7, 0x80 + 2, 0)); // v_lshlrev_b32 v7, 2, v0
    words.extend_from_slice(&buffer_store_dword_offen(3, 7, 8));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 12,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs, lds_bytes = 0
            threads: [wave, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let res = resource::track(&p, &native.layout, native.stage, None).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let st = structure::structure(&p).expect("structure");
    let lowered = lower::lower(&lower::Parts {
        crumbs: None,
        linked_cols: None,
        per_lane_only: false,
        console_cf: false,
        target: super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");

    let shader = HostShader {
        stride_table: false,
        bvh_window: lowered.bvh_window,
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
    };

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }

    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = match host.compute_pipeline(&shader) {
            Ok(p) => p,
            // WARP does not support fixed WaveSize, and 32-lane GPUs reject WaveSize(64).
            Err(e) if warp || wave64 => {
                eprintln!("{label}: skipped fixed wave size {wave} ({e})");
                continue;
            }
            Err(e) => panic!("{label}: compute_pipeline failed: {e}"),
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(wave)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        check(label, &out[0]);
        ran += 1;
    }
    if ran == 0 {
        eprintln!("no SM 6.6 Wave{wave} device available; DXIL validation only");
    }
}

#[test]
fn ds_bpermute_b32_gathers_with_offset_and_wrap() {
    // Lane t (v0 = 0..31):
    //   v1 = 0x1000 + t          (source payload)
    //   v2 = ((31 - t) << 2) | (t & 3)  (reversed byte addr + low sub-dword bits)
    //   ds_bpermute_b32 v3, v2, v1 offset:12  (adds +3 lanes and wraps mod 32)
    let mut body = vec![
        vop2(0x25, 1, 0xFF, 0),      // v_add_nc_u32 v1, 0x1000, v0
        0x1000,                      // literal
        vop2(0x26, 2, 0x80 + 31, 0), // v_sub_nc_u32 v2, 31, v0
        vop2(0x1A, 2, 0x80 + 2, 2),  // v_lshlrev_b32 v2, 2, v2
        vop2(0x1B, 4, 0x80 + 3, 0),  // v_and_b32 v4, 3, v0
        vop2(0x1C, 2, vgpr(4), 2),   // v_or_b32 v2, v4, v2
    ];
    body.extend_from_slice(&ds_bpermute_b32(3, 2, 1, 12));

    run_wave_cs(false, &body, |backend, got| {
        for (t, &val) in got.iter().enumerate() {
            let src = ((31 - t as u32) + 3) & 31;
            let want = 0x1000 + src;
            assert_eq!(
                val, want,
                "{backend}: lane {t} got {val:#x}, want {want:#x} (from lane {src})",
            );
        }
    });
}

#[test]
fn ds_bpermute_b32_zeroes_inactive_source_and_preserves_inactive_dst() {
    // Lane t (v0 = 0..31):
    //   v1 = 0x2000 + t          (source payload)
    //   v3 = 0xDEAD_0000 + t     (pre-existing destination value)
    //   v2 = (t + 8) << 2        (pulls from lane (t + 8) & 31)
    // Narrow EXEC to t < 16:
    //   - lanes 0..7  pull from active lanes 8..15   -> 0x2000 + t + 8
    //   - lanes 8..15 pull from inactive lanes 16..23 -> 0
    //   - lanes 16..31 are inactive during bpermute  -> preserve 0xDEAD_0000 + t
    let mut body = vec![
        vop2(0x25, 1, 0xFF, 0),     // v_add_nc_u32 v1, 0x2000, v0
        0x2000,                     // literal
        vop2(0x25, 3, 0xFF, 0),     // v_add_nc_u32 v3, 0xDEAD_0000, v0
        0xDEAD_0000,                // literal
        vop2(0x25, 2, 0x80 + 8, 0), // v_add_nc_u32 v2, 8, v0
        vop2(0x1A, 2, 0x80 + 2, 2), // v_lshlrev_b32 v2, 2, v2
        vop1(0x001, 5, 0x80 + 16),  // v_mov_b32 v5, 16
        vopc(0xC1, vgpr(0), 5),     // v_cmp_lt_u32 vcc, v0, v5
        sop1(0x3C, 6, 0x6A),        // s_and_saveexec_b32 s6, vcc_lo
    ];
    body.extend_from_slice(&ds_bpermute_b32(3, 2, 1, 0));
    body.push(sop1(0x03, 0x7E, 6)); // s_mov_b32 exec_lo, s6

    run_wave_cs(false, &body, |backend, got| {
        for (t, &val) in got.iter().enumerate() {
            let t = t as u32;
            let want = if t < 8 {
                0x2000 + t + 8
            } else if t < 16 {
                0
            } else {
                0xDEAD_0000 + t
            };
            assert_eq!(
                val, want,
                "{backend}: lane {t} got {val:#010x}, want {want:#010x}",
            );
        }
    });
}

#[test]
fn ds_bpermute_b32_divergent_branch_zeroes_skipped_lanes() {
    // Same mask as above, but with `s_cbranch_execz` around `ds_bpermute_b32`
    // so structurisation emits a per-lane CFG branch rather than a guard.
    let mut body = vec![
        vop2(0x25, 1, 0xFF, 0),     // v_add_nc_u32 v1, 0x3000, v0
        0x3000,                     // literal
        vop2(0x25, 3, 0xFF, 0),     // v_add_nc_u32 v3, 0xBEEF_0000, v0
        0xBEEF_0000,                // literal
        vop2(0x25, 2, 0x80 + 8, 0), // v_add_nc_u32 v2, 8, v0
        vop2(0x1A, 2, 0x80 + 2, 2), // v_lshlrev_b32 v2, 2, v2
        vop1(0x001, 5, 0x80 + 16),  // v_mov_b32 v5, 16
        vopc(0xC1, vgpr(0), 5),     // v_cmp_lt_u32 vcc, v0, v5
        sop1(0x3C, 6, 0x6A),        // s_and_saveexec_b32 s6, vcc_lo
        0xBF88_0002,                // s_cbranch_execz +2 (skip the 2-dword DS op)
    ];
    body.extend_from_slice(&ds_bpermute_b32(3, 2, 1, 0));
    body.push(sop1(0x03, 0x7E, 6)); // s_mov_b32 exec_lo, s6

    run_wave_cs(false, &body, |backend, got| {
        for (t, &val) in got.iter().enumerate() {
            let t = t as u32;
            let want = if t < 8 {
                0x3000 + t + 8
            } else if t < 16 {
                0
            } else {
                0xBEEF_0000 + t
            };
            assert_eq!(
                val, want,
                "{backend}: lane {t} got {val:#010x}, want {want:#010x}",
            );
        }
    });
}

#[test]
fn ds_bpermute_b32_wave64_stays_within_each_32_lane_half() {
    // RDNA 2 wave64 permutes lanes 0..31 and 32..63 independently (section 10.4):
    //   v1 = 0x4000 + t
    //   v2 = (t & 31) << 2    (lane 32 passes byte addr 0)
    //   ds_bpermute_b32 v3, v2, v1 offset:12
    // Lower half wraps 29..31 -> 0..2; upper half gathers 35..63 and wraps 61..63 -> 32..34.
    let mut body = vec![
        vop2(0x25, 1, 0xFF, 0),      // v_add_nc_u32 v1, 0x4000, v0
        0x4000,                      // literal
        vop2(0x1B, 2, 0x80 + 31, 0), // v_and_b32 v2, 31, v0
        vop2(0x1A, 2, 0x80 + 2, 2),  // v_lshlrev_b32 v2, 2, v2
    ];
    body.extend_from_slice(&ds_bpermute_b32(3, 2, 1, 12));

    run_wave_cs(true, &body, |backend, got| {
        for (t, &val) in got.iter().enumerate() {
            let t = t as u32;
            let src = (t & !31) | ((t + 3) & 31);
            let want = 0x4000 + src;
            assert_eq!(
                val, want,
                "{backend}: wave64 lane {t} got {val:#x}, want {want:#x} (from lane {src})",
            );
        }
    });
}

#[test]
fn ds_bpermute_b32_wave64_exec_mask_per_half() {
    // Active lanes 0..39 in wave64:
    //   v1 = 0x5000 + t, v3 = 0xCAFE_0000 + t, v2 = ((t + 8) & 31) << 2
    //   - lanes 0..31:  all active, gather from lower half (t + 8) & 31
    //   - lanes 32..39: active, pull from upper-half lanes 40..47 (inactive -> 0,
    //                   even though lower-half lanes 8..15 are active)
    //   - lanes 40..63: inactive -> preserve 0xCAFE_0000 + t
    let mut body = vec![
        vop2(0x25, 1, 0xFF, 0),      // v_add_nc_u32 v1, 0x5000, v0
        0x5000,                      // literal
        vop2(0x25, 3, 0xFF, 0),      // v_add_nc_u32 v3, 0xCAFE_0000, v0
        0xCAFE_0000,                 // literal
        vop2(0x25, 2, 0x80 + 8, 0),  // v_add_nc_u32 v2, 8, v0
        vop2(0x1B, 2, 0x80 + 31, 2), // v_and_b32 v2, 31, v2
        vop2(0x1A, 2, 0x80 + 2, 2),  // v_lshlrev_b32 v2, 2, v2
        vop1(0x001, 5, 0x80 + 40),   // v_mov_b32 v5, 40
        vopc(0xC1, vgpr(0), 5),      // v_cmp_lt_u32 vcc, v0, v5
        sop1(0x24, 6, 0x6A),         // s_and_saveexec_b64 s[6:7], vcc
    ];
    body.extend_from_slice(&ds_bpermute_b32(3, 2, 1, 0));
    body.push(sop1(0x04, 0x7E, 6)); // s_mov_b64 exec, s[6:7]

    run_wave_cs(true, &body, |backend, got| {
        for (t, &val) in got.iter().enumerate() {
            let t = t as u32;
            let want = if t < 32 {
                0x5000 + ((t + 8) & 31)
            } else if t < 40 {
                0
            } else {
                0xCAFE_0000 + t
            };
            assert_eq!(
                val, want,
                "{backend}: wave64 lane {t} got {val:#010x}, want {want:#010x}",
            );
        }
    });
}

#[test]
fn buffer_store_short_preserves_the_adjacent_high_halfword() {
    // Seed both halves, then replace only the low half. A widened dword store
    // would clobber the high sentinel and fail this readback.
    let stores = [
        buffer_store_dword(1, 8, 0),
        buffer_store_short(2, 8, 0, false),
    ];
    let shader = build_valu_cs_with_stores(&[], &stores);
    let cases = &[
        [0xaabb_ccdd, 0x1234_5678, 0, 0],
        [0xfedc_ba98, 0xdead_beef, 0, 0],
        [0x1357_9bdf, 0xffff_0001, 0, 0],
    ];
    run_cases(&shader, cases, |backend, i, inputs, result| {
        let expected = (inputs[0] & 0xffff_0000) | (inputs[1] & 0xffff);
        assert_eq!(
            result, expected,
            "{backend} case {i}: buffer_store_short must update only the low 16 bits"
        );
    });
}

#[test]
fn buffer_store_short_d16_hi_preserves_the_adjacent_low_halfword() {
    // Seed both halves, then replace only the high half. A widened dword store
    // would clobber the low sentinel and fail this readback.
    let stores = [
        buffer_store_dword(1, 8, 0),
        buffer_store_short(2, 8, 2, true),
    ];
    let shader = build_valu_cs_with_stores(&[], &stores);
    let cases = &[
        [0xaabb_ccdd, 0x1234_5678, 0, 0],
        [0xfedc_ba98, 0xdead_beef, 0, 0],
        [0x1357_9bdf, 0xffff_0001, 0, 0],
    ];
    run_cases(&shader, cases, |backend, i, inputs, result| {
        let expected = (inputs[0] & 0x0000_ffff) | (inputs[1] & 0xffff_0000);
        assert_eq!(
            result, expected,
            "{backend} case {i}: buffer_store_short_d16_hi must update only the high 16 bits"
        );
    });
}

/// Indexed vector loads from a CBV, stored to a raw UAV for comparison with host data.
fn build_indexed_cbv_cs(load_op: u32, byte_offset: u16, dynamic: bool) -> HostShader {
    let store_op = load_op + 16; // The matching dword width in the MUBUF store opcodes.
    let mut words = vec![s_mov_b32(1, 0x80), s_mov_b32(3, 0x80)];
    words.extend(s_load_dwordx4(8, 0));
    words.extend(s_load_dwordx4(12, 2));
    // v0/v1 hold the input row and optional byte offset, v2 the output offset.
    words.push(vop1(1, 1, sgpr(4)));
    words.extend([
        0x3404_0084,         // v_lshlrev_b32 v2, 4, v0
        vop1(1, 3, sgpr(5)), // v_mov_b32 v3, s5; group ID
        0x3406_0689,         // v_lshlrev_b32 v3, 9, v3; output group base
        0x4a04_0503,         // v_add_nc_u32 v2, v3, v2
        0xE000_2000 | (load_op << 18) | (u32::from(dynamic) << 12) | u32::from(byte_offset),
        0x8002_0400, // buffer_load_dword[xN] v4..., v0 or v[0:1], s[8:11]
        0xE000_1000 | (store_op << 18),
        0x8003_0402, // buffer_store_dword[xN] v4..., v2, s[12:15], 0 offen
        S_ENDPGM,
    ]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 1,
            },
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 2,
            },
        ],
        used: [(ResourceType::Cbv, 0, 0), (ResourceType::Uav, 2, 1)]
            .into_iter()
            .map(|(kind, user_data, slot)| UsedResource {
                kind,
                user_data,
                slot,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
            })
            .collect(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 7,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    lower_synthetic_compute(&native)
}

#[test]
fn indexed_cbv_loads_match_their_byte_addresses() {
    let input: Vec<u32> = (0u32..192)
        .map(|i| (i + 1).wrapping_mul(0x91de_2f71).rotate_left(i % 32))
        .collect();
    // The opcode order is dword, dwordx2, dwordx4, dwordx3.
    let variants = [(12, 1), (13, 2), (15, 3), (14, 4)]
        .into_iter()
        .flat_map(|(op, count)| {
            (0..=28)
                .step_by(4)
                .map(|offset| (offset, false))
                .chain([(0, true)])
                .map(move |(offset, dynamic)| {
                    (
                        count,
                        offset,
                        dynamic,
                        build_indexed_cbv_cs(op, offset, dynamic),
                    )
                })
        })
        .collect::<Vec<_>>();
    let mut ran = false;

    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        ran = true;
        for (count, offset, dynamic, shader) in &variants {
            let (root, pso) = host.compute_pipeline(shader).expect("compute pipeline");
            let byte_offsets: &[u32] = if *dynamic { &[0, 4, 12, 16] } else { &[0] };
            for &dynamic_offset in byte_offsets {
                let mut ud = vec![0u32; shader.user_data_dwords() as usize];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Table, 0) => 0,
                        (RootType::Table, 1) => 32,
                        (RootType::Constants, 2) => dynamic_offset,
                        other => panic!("unexpected user data {other:?}"),
                    };
                }
                let actual = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &[View::Cbv(&input), View::RawUav(256)],
                            samplers: &[],
                            groups: [2, 1, 1],
                        },
                    )
                    .expect("compute dispatch");
                let dword = (usize::from(*offset) + dynamic_offset as usize) / 4;
                assert_eq!(actual[0].len(), 256);
                for (group_index, group) in actual[0].as_chunks::<128>().0.iter().enumerate() {
                    for (lane, got) in group.as_chunks::<4>().0.iter().enumerate() {
                        let first = lane * 4 + dword;
                        assert_eq!(
                            &got[..*count],
                            &input[first..first + count],
                            "{label}: {count} dwords at byte offset {} + {dynamic_offset}, group {group_index}, lane {lane}",
                            offset
                        );
                    }
                }
            }
        }
    }
    assert!(ran, "neither hardware nor WARP SM 6.6 device available");
}

/// A 16-bit snorm (`signed`) or unorm of `x`, as the RDNA2 ISA reference
/// gives `v_cvt_pknorm_*`: clamped, scaled, rounded to nearest even from the
/// exact product (exact in f64), NaN as 0.
fn norm16_ref(x: f32, signed: bool) -> u16 {
    if x.is_nan() {
        return 0;
    }
    let (lo, k) = if signed {
        (-1.0, 32767.0)
    } else {
        (0.0, 65535.0)
    };
    let n = (f64::from(x.clamp(lo, 1.0)) * k).round_ties_even() as i32;
    n as u16
}

/// Inputs in [0.5, 1) and near 0.001 whose f32 product with the scale lands
/// exactly on a tie although the exact product does not: a translation that
/// multiplies in f32 rounds them the wrong way.
fn f32_tie_traps(signed: bool) -> Vec<f32> {
    let k: f32 = if signed { 32767.0 } else { 65535.0 };
    let mut traps = Vec::new();
    for start in [0.5f32, 0.001] {
        let first = start.to_bits();
        for b in first..first + 4_000_000 {
            let x = f32::from_bits(b);
            let p = x * k;
            if p.fract() == 0.5 && f64::from(x) * f64::from(k) != f64::from(p) {
                traps.push(x);
                if traps.len() % 3 == 0 {
                    break;
                }
            }
        }
    }
    traps
}

fn pknorm_f32_inputs(signed: bool) -> Vec<f32> {
    let mut xs = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        0.5,
        -0.5,
        0.25,
        1.0 / 3.0,
        -0.7,
        0.999_99,
        f32::MIN_POSITIVE,
        1e-6,
        -1e-6,
        f32::from_bits(1), // denormal
        1.0 / 65535.0,
        0.5 / 65535.0,
        1.5 / 32767.0,
        f32::from_bits(0x3F7F_FFFF), // just below 1
    ];
    xs.extend(f32_tie_traps(signed));
    xs
}

#[test]
fn v_cvt_pknorm_f32_rounds_the_exact_product() {
    for (op, signed, what) in [
        (0x368u16, true, "v_cvt_pknorm_i16_f32"),
        (0x369, false, "v_cvt_pknorm_u16_f32"),
    ] {
        // The traps must tell an f32 product apart from the exact one.
        let k: f32 = if signed { 32767.0 } else { 65535.0 };
        let f32_product = |x: f32| (x * k).round_ties_even() as i32 as u16;
        let traps = f32_tie_traps(signed);
        assert!(
            traps
                .iter()
                .any(|&x| f32_product(x) != norm16_ref(x, signed)),
            "{what}: no input separates an f32 product from the exact one"
        );
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), 0));
        let xs = pknorm_f32_inputs(signed);
        // Each input once in each half, paired with its neighbour.
        let cases: Vec<[u32; 4]> = (0..xs.len())
            .map(|i| [xs[i].to_bits(), xs[(i + 1) % xs.len()].to_bits(), 0, 0])
            .collect();
        run_cases(&shader, &cases, |backend, _, inp, got| {
            let (a, b) = (f32::from_bits(inp[0]), f32::from_bits(inp[1]));
            let want = u32::from(norm16_ref(a, signed)) | u32::from(norm16_ref(b, signed)) << 16;
            assert_eq!(
                got, want,
                "{backend}: {what}({a:e} [{:#010x}], {b:e} [{:#010x}]) = {got:#010x}, want {want:#010x}",
                inp[0], inp[1],
            );
        });
    }
}

#[test]
fn v_cvt_pknorm_f16_rounds_the_exact_product() {
    let halves: Vec<u16> = vec![
        0x0000, 0x8000, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x7C00, 0xFC00, 0x7E00, 0xFE00,
        0x3800, // 0.5: a tie in both scales
        0xB800, 0x3555, 0x0001, // smallest denormal
        0x8001, 0x0400, // smallest normal
        0x3BFF, // just below 1
        0x1001, 0x2E66, 0xB266, 0x3A00, 0x3401,
        // Large denormals, which scale to 1 or 2: kept, not flushed (the
        // FP16 input-denormal mode RDNA2 measurements matched).
        0x03D6, 0x83D6, 0x823F, 0x03FF,
    ];
    // Measured on RDNA2 (gfx1036) with FP16 input denormals kept.
    assert_eq!(norm16_ref(f16_to_f32(0x83D6), true), 0xFFFE);
    assert_eq!(norm16_ref(f16_to_f32(0x823F), true), 0xFFFF);
    for (op, signed, what) in [
        (0x312u16, true, "v_cvt_pknorm_i16_f16"),
        (0x313, false, "v_cvt_pknorm_u16_f16"),
    ] {
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), 0));
        let cases: Vec<[u32; 4]> = (0..halves.len())
            .map(|i| {
                let next = halves[(i + 1) % halves.len()];
                // Junk in the high halves: only the low halves are read.
                [
                    u32::from(halves[i]) | 0xABCD_0000,
                    u32::from(next) | 0x1234_0000,
                    0,
                    0,
                ]
            })
            .collect();
        run_cases(&shader, &cases, |backend, _, inp, got| {
            let (a, b) = (inp[0] as u16, inp[1] as u16);
            let (fa, fb) = (f16_to_f32(a), f16_to_f32(b));
            let want = u32::from(norm16_ref(fa, signed)) | u32::from(norm16_ref(fb, signed)) << 16;
            assert_eq!(
                got, want,
                "{backend}: {what}({a:#06x}, {b:#06x}) = {got:#010x}, want {want:#010x}",
            );
        });
    }
}

/// Runs VOP1 `op` on each input and compares the result dword.
fn check_cvt(name: &str, op: u16, cases: &[(u32, u32)]) {
    let shader = build_valu_cs(&[vop1(op, 0, vgpr(1))]);
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| [c.0, 0, 0, 0]).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = cases[i].1;
        assert_eq!(
            got,
            want,
            "{backend}: {name}({:#010x} = {:e}) = {got:#010x}, want {want:#010x}",
            inp[0],
            f32::from_bits(inp[0]),
        );
    });
}

#[test]
fn v_cvt_rpi_i32_f32_rounds_to_nearest() {
    // floor(x + 0.5) of the exact sum: an f32 sum rounds to even first, so
    // it is 1 too high just below 0.5 and for odd integers from 2^23 up.
    check_cvt(
        "v_cvt_rpi_i32_f32",
        0x00C,
        &[
            (0x0000_0000, 0),
            (0x3EFF_FFFF, 0), // 0.5 - 2^-25
            (0x3F00_0000, 1), // 0.5: ties go up
            (0xBF00_0000, 0), // -0.5
            (0xBF00_0001, 0xFFFF_FFFF),
            (0x3FC0_0000, 2),           // 1.5
            (0x4020_0000, 3),           // 2.5
            (0xBFC0_0000, 0xFFFF_FFFF), // -1.5
            (0xC020_0000, 0xFFFF_FFFE), // -2.5
            (0x0000_0001, 0),           // denormals, flushed or not
            (0x8000_0001, 0),
            (0x4A80_0001, 0x0040_0001), // 2^22 + 0.5
            (0x4B00_0001, 0x0080_0001), // 2^23 + 1
            (0x4B7F_FFFF, 0x00FF_FFFF), // 2^24 - 1
            (0xCB00_0001, 0xFF7F_FFFF), // -(2^23 + 1)
            (0xCB7F_FFFF, 0xFF00_0001),
            (0x4EFF_FFFF, 0x7FFF_FF80),
            (0x4F00_0000, 0x7FFF_FFFF), // 2^31 and up saturate
            (0x7F80_0000, 0x7FFF_FFFF),
            (0xCF00_0000, 0x8000_0000),
            (0xCF00_0001, 0x8000_0000),
            (0xFF80_0000, 0x8000_0000),
        ],
    );
}

#[test]
fn v_cvt_flr_i32_f32_rounds_down() {
    check_cvt(
        "v_cvt_flr_i32_f32",
        0x00D,
        &[
            (0x0000_0000, 0),
            (0x8000_0000, 0),
            (0x3FC0_0000, 1),           // 1.5
            (0xBFC0_0000, 0xFFFF_FFFE), // -1.5
            (0x3F7F_FFFF, 0),
            (0xBF80_0000, 0xFFFF_FFFF), // -1
            (0xB300_0000, 0xFFFF_FFFF), // -2^-25
            (0x4B7F_FFFF, 0x00FF_FFFF),
            (0x4F00_0000, 0x7FFF_FFFF),
            (0x7F80_0000, 0x7FFF_FFFF),
            (0xCF00_0001, 0x8000_0000),
            (0xFF80_0000, 0x8000_0000),
        ],
    );
}

#[test]
fn v_cvt_flr_and_rpi_i32_f32_saturate_nan_by_sign() {
    // Unlike v_cvt_i32_f32 (NaN gives 0), these saturate whatever has an
    // exponent above 30, a NaN too: to the largest or the smallest integer
    // by its sign.
    let cases = [
        (0x7FC0_0000, 0x7FFF_FFFF),
        (0x7F80_0001, 0x7FFF_FFFF),
        (0x7FFF_FFFF, 0x7FFF_FFFF),
        (0xFFC0_0000, 0x8000_0000),
        (0xFF80_0001, 0x8000_0000),
        (0xFFFF_FFFF, 0x8000_0000),
    ];
    check_cvt("v_cvt_rpi_i32_f32", 0x00C, &cases);
    check_cvt("v_cvt_flr_i32_f32", 0x00D, &cases);
    // v_cvt_i32_f32 keeps giving 0.
    check_cvt(
        "v_cvt_i32_f32",
        0x008,
        &[(0x7FC0_0000, 0), (0xFFC0_0000, 0), (0x7F80_0001, 0)],
    );
}

/// One wave of 32 lanes holding 1..=32 (the input of the ISA's examples)
/// through `ds_swizzle_b32` with `offset`: what each lane reads.
fn swizzle_32(offset: u16) -> Vec<Vec<u32>> {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.push(vop2(0x25, 1, 129, 0)); // v_add_nc_u32 v1, 1, v0
    words.extend_from_slice(&ds_swizzle_b32(2, 1, offset));
    words.push(vop2(0x1A, 3, 130, 0)); // v_lshlrev_b32 v3, 2, v0
    words.extend_from_slice(&buffer_store_dword_offen(2, 3, 8));
    words.push(S_ENDPGM);
    let shader = build_raw_cs(&words, 32, 0);

    let mut out = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = match host.compute_pipeline(&shader) {
            Ok(p) => p,
            // A host without 32-lane waves cannot run it.
            Err(e) if warp => {
                eprintln!("{label}: no pipeline ({e}); skipped");
                continue;
            }
            Err(e) => panic!("{label}: compute_pipeline failed: {e}"),
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let uavs = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(32)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        out.push(uavs[0].clone());
    }
    if out.is_empty() {
        eprintln!("no SM 6.6 device with 32-lane waves; skipped");
    }
    out
}

/// The basic modes: a quad permutation and a 32-lane and/or/xor mapping.
#[test]
fn ds_swizzle_basic_modes() {
    // offset[15]: lanes of each quad read lanes 3, 2, 1, 0 of it.
    let reversed: Vec<u32> = (0..32).map(|i| (i ^ 3) + 1).collect();
    // and 0x1f, or 0, xor 0x10: the halves swap.
    let swapped: Vec<u32> = (0..32).map(|i| (i ^ 16) + 1).collect();
    for (offset, want) in [(0x801B, reversed), (0x401F, swapped)] {
        for got in swizzle_32(offset) {
            assert_eq!(got, want, "offset {offset:#06x}");
        }
    }
}

/// Offsets from 0xE000: the FFT orders, as the ISA lists them for inputs
/// 1..=0x20 (RDNA2 ISA, 12.13.1).
#[test]
fn ds_swizzle_fft_mode() {
    let cases: [(u16, [u32; 32]); 3] = [
        (
            0xE000,
            [
                0x01, 0x11, 0x09, 0x19, 0x05, 0x15, 0x0d, 0x1d, 0x03, 0x13, 0x0b, 0x1b, 0x07, 0x17,
                0x0f, 0x1f, 0x02, 0x12, 0x0a, 0x1a, 0x06, 0x16, 0x0e, 0x1e, 0x04, 0x14, 0x0c, 0x1c,
                0x08, 0x18, 0x10, 0x20,
            ],
        ),
        (
            0xE010,
            [
                0x01, 0x09, 0x05, 0x0d, 0x03, 0x0b, 0x07, 0x0f, 0x02, 0x0a, 0x06, 0x0e, 0x04, 0x0c,
                0x08, 0x10, 0x11, 0x19, 0x15, 0x1d, 0x13, 0x1b, 0x17, 0x1f, 0x12, 0x1a, 0x16, 0x1e,
                0x14, 0x1c, 0x18, 0x20,
            ],
        ),
        // 0x1f: no swizzle.
        (0xE01F, std::array::from_fn(|i| i as u32 + 1)),
    ];
    for (offset, want) in cases {
        for got in swizzle_32(offset) {
            assert_eq!(got, want, "offset {offset:#06x}");
        }
    }
    // The other bits of an FFT offset do not matter.
    for got in swizzle_32(0xFFF0) {
        assert_eq!(got, cases[1].1, "offset 0xfff0");
    }
}

/// Offsets from 0xC000 to 0xDFFF: the wave's 32 lanes rotate left by
/// offset[9:5], or right with offset[10] (RDNA2 ISA, 12.13.1).
#[test]
fn ds_swizzle_rotate_mode() {
    let rotated = |by: u32| -> Vec<u32> { (0..32).map(|i| (i + by) % 32 + 1).collect() };
    for (offset, by) in [
        (0xC000 | 1 << 5, 1),            // the ISA's example: {2, 3, ... 0x20, 1}
        (0xC000 | 1 << 10 | 1 << 5, 31), // and {0x20, 1, ... 0x1f}
        (0xC000, 0),
        (0xC000 | 5 << 5, 5),
        (0xC000 | 1 << 10 | 5 << 5, 27),
        (0xD800 | 31 << 5, 31), // bits 11 and 12 are not read
    ] {
        for got in swizzle_32(offset) {
            assert_eq!(got, rotated(by), "offset {offset:#06x}");
        }
    }
}

/// Rotations with a mask (offset[4:0]): the mask's bits of the lane index
/// stay, the others rotate, as the ISA's pseudocode has it. Its examples for
/// mask 1 list other lanes; the lanes here are the ones measured on RDNA2
/// hardware (gfx1036, by Lyrnc in Marvisak/VIctory#606, who gives the first
/// and last entries of each list and reports the pseudocode matching all 2048
/// offsets 0xC000-0xC7FF, and bits 11 and 12 being ignored).
#[test]
fn ds_swizzle_masked_rotations() {
    // The lane each lane reads.
    let cases: [(u16, [u32; 32]); 4] = [
        // Left by 1, mask 1: 0, 3, 2, 5, 4, 7, 6, 9, 8, ..., 28, 31, 30, 1.
        (
            0xC021,
            [
                0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22,
                25, 24, 27, 26, 29, 28, 31, 30, 1,
            ],
        ),
        // Right by 1, mask 1: 30, 1, 0, 3, 2, 5, 4, ...
        (
            0xC421,
            [
                30, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20,
                23, 22, 25, 24, 27, 26, 29, 28, 31,
            ],
        ),
        // Left by 1, mask 3: 0, 1, 2, 7, 4, 5, 6, 11, ...
        (
            0xC023,
            [
                0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14, 19, 16, 17, 18, 23, 20, 21, 22,
                27, 24, 25, 26, 31, 28, 29, 30, 3,
            ],
        ),
        // Bits 11 and 12 set: as 0xC021.
        (
            0xD821,
            [
                0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22,
                25, 24, 27, 26, 29, 28, 31, 30, 1,
            ],
        ),
    ];
    for (offset, lanes) in cases {
        // Lane i holds i + 1.
        let want: Vec<u32> = lanes.iter().map(|j| j + 1).collect();
        for got in swizzle_32(offset) {
            assert_eq!(got, want, "offset {offset:#06x}");
        }
    }
}

const S_BARRIER: u32 = 0xBF8A_0000;

/// DS `op vdst, addr, data0` at offset 0.
const fn ds(op: u8, vdst: u8, addr: u8, data0: u8) -> [u32; 2] {
    [
        0x36 << 26 | (op as u32) << 18,
        (vdst as u32) << 24 | (data0 as u32) << 8 | addr as u32,
    ]
}

const DS_WRITE_B32: u8 = 0x0D;
const DS_MIN_F32: u8 = 0x12;
const DS_MAX_F32: u8 = 0x13;
const DS_MIN_RTN_F32: u8 = 0x32;
const DS_MAX_RTN_F32: u8 = 0x33;
const DS_READ_B32: u8 = 0x36;

/// What RDNA2 writes for `ds_max_f32` / `ds_min_f32` over a dword holding
/// `old` with `data` (bits), as measured on gfx1036 with f32 denormals kept:
/// an sNaN, data first, then memory, is written quieted; otherwise a NaN
/// loses to a number (two quiet NaNs give the data); numbers compare as
/// floats with -0 below +0.
fn lds_min_max_ref(old: u32, data: u32, max: bool) -> u32 {
    let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
    let snan = |x: u32| nan(x) && x & 0x40_0000 == 0;
    let key = |x: u32| {
        let b = x as i32;
        if b < 0 { b ^ 0x7FFF_FFFF } else { b }
    };
    if snan(data) {
        return data | 0x40_0000;
    }
    if snan(old) {
        return old | 0x40_0000;
    }
    match (nan(data), nan(old)) {
        (true, true) | (false, true) => return data,
        (true, false) => return old,
        (false, false) => {}
    }
    let take = if max {
        key(data) > key(old)
    } else {
        key(data) < key(old)
    };
    if take { data } else { old }
}

#[test]
fn ds_min_max_f32_order_floats_and_return_the_old_value() {
    let values = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -2.5,
        1e-30,
        -1e-30,
        f32::from_bits(1), // denormal
        f32::from_bits(0x8000_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
    ];
    // Quiet and signalling NaNs of both signs, in memory and as data.
    let nans = [
        0x7FC0_0000u32,
        0xFFC0_0000,
        0x7F80_0001,
        0xFFA0_0000,
        0x7FBF_FFFF,
    ];
    let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).chain(nans).collect();
    let mut cases: Vec<[u32; 4]> = Vec::new();
    for &old in &bits {
        for &data in &bits {
            cases.push([old, data, 0, 0]);
        }
    }
    for (rtn, plain, max, what) in [
        (DS_MAX_RTN_F32, DS_MAX_F32, true, "ds_max"),
        (DS_MIN_RTN_F32, DS_MIN_F32, false, "ds_min"),
    ] {
        // v5 = 0; LDS[v5] = v1; the atomic with v2; v0 = the old value
        // (rtn) or the dword afterwards (read back).
        let mut returns_old = vec![vop1(0x001, 5, 0x80)];
        returns_old.extend(ds(DS_WRITE_B32, 0, 5, 1));
        returns_old.extend(ds(rtn, 0, 5, 2));
        let mut returns_new = vec![vop1(0x001, 5, 0x80)];
        returns_new.extend(ds(DS_WRITE_B32, 0, 5, 1));
        returns_new.extend(ds(plain, 0, 5, 2));
        returns_new.extend(ds(DS_READ_B32, 0, 5, 0));
        for (body, old_result) in [(returns_old, true), (returns_new, false)] {
            // One thread with LDS declares WaveSize(32), which WARP's
            // pipeline creation refuses: hardware only (the 64-thread test
            // below runs on WARP too).
            let shader = build_cs(&body, 1, 512);
            run_cases_on(
                &shader,
                &cases,
                &[("hardware", false)],
                |backend, _, inp, got| {
                    let (old, data) = (f32::from_bits(inp[0]), f32::from_bits(inp[1]));
                    let want = if old_result {
                        inp[0]
                    } else {
                        lds_min_max_ref(inp[0], inp[1], max)
                    };
                    assert_eq!(
                        got,
                        want,
                        "{backend}: {what}_f32 on {old:e} [{:#010x}] with {data:e} [{:#010x}] gave {got:#010x}, want {want:#010x} ({})",
                        inp[0],
                        inp[1],
                        if old_result {
                            "old value"
                        } else {
                            "dword after"
                        },
                    );
                },
            );
        }
    }
}

#[test]
fn ds_min_max_f32_are_atomic_across_waves() {
    // 64 threads (two host waves of 32 or one of 64): LDS[0] = v1, then
    // every thread applies (thread - 32) as a float; v0 = LDS[0].
    for (op, max, init, want) in [
        (DS_MAX_F32, true, f32::NEG_INFINITY, 31.0f32),
        (DS_MAX_F32, true, 100.0, 100.0),
        (DS_MIN_F32, false, f32::INFINITY, -32.0),
        (DS_MIN_F32, false, -0.0, -32.0),
    ] {
        let mut body = vec![vop1(0x001, 5, 0x80)];
        body.extend(ds(DS_WRITE_B32, 0, 5, 1));
        body.push(S_BARRIER);
        body.push(vop2(0x26, 6, vgpr(0), 3)); // v_sub_nc_u32 v6, v0, v3
        body.push(vop1(0x005, 6, vgpr(6))); // v_cvt_f32_i32
        body.extend(ds(op, 0, 5, 6));
        body.push(S_BARRIER);
        body.extend(ds(DS_READ_B32, 0, 5, 0));
        let shader = build_cs(&body, 64, 512);
        run_cases(
            &shader,
            &[[init.to_bits(), 0, 32, 0]],
            |backend, _, _, got| {
                assert_eq!(
                    f32::from_bits(got),
                    want,
                    "{backend}: {} from {init} over 64 threads",
                    if max { "max" } else { "min" },
                );
            },
        );
    }
}

/// MUBUF `buffer_load_dword vdata, vaddr, s[srsrc:srsrc+3], 0 offen`.
const fn buffer_load_dword_offen(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | 0x0C << 18 | 1 << 12,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// A root SRV has no bounds on the host: a read past what the host bound
/// reads 0, as a console buffer view past its records does, instead of
/// memory after it (or an unmapped page, which some GPUs stall on).
#[test]
fn root_view_reads_stop_at_the_bound_size() {
    // s0..s3 root constants, s4 the UAV table, s[8:9] the root SRV's address.
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(12, 4));
    // The buffer descriptor built around the root address: all records.
    words.push(s_mov_b32(10, 0xC1));
    words.push(s_mov_b32(11, 0x80));
    words.push(vop1(0x001, 1, sgpr(0))); // v_mov_b32 v1, s0: the byte offset
    words.extend_from_slice(&buffer_load_dword_offen(0, 1, 8));
    words.extend_from_slice(&buffer_store_dword(0, 12, 0));
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let root = |root, sgprs, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, root, user_data, slot| UsedResource {
        kind,
        root,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            root(RootType::Constants, 4, 0, 0),
            root(RootType::Table, 1, 4, 1),
            root(RootType::Descriptor, 2, 8, 2),
        ],
        used: vec![
            used(ResourceType::Uav, RootType::Table, 4, 1),
            used(ResourceType::Srv, RootType::Descriptor, 8, 2),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 10 << 1, // 10 user SGPRs: s0..s9
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let res = resource::track(&p, &native.layout, native.stage, None).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let st = structure::structure(&p).expect("structure");
    let lowered = lower::lower(&lower::Parts {
        crumbs: None,
        linked_cols: None,
        per_lane_only: false,
        console_cf: false,
        target: super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    let shader = HostShader {
        stride_table: false,
        bvh_window: lowered.bvh_window,
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
    };
    assert_eq!(shader.root_srvs, [2]);
    assert!(
        shader
            .user_data
            .iter()
            .any(|u| u.root == RootType::Descriptor && u.slot == 2 && u.index == 8),
        "the root view's size is user data: {:?}",
        shader.user_data
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    // 64 dwords bound, of which the host says 16 (64 bytes) are the view's.
    let data: Vec<u32> = (0..64).map(|i| 0x100 + i).collect();
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
        for (offset, want) in [
            (0, 0x100),
            (60, 0x10F),
            (64, 0),
            (128, 0),
            (u32::MAX - 3, 0),
        ] {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match u.root {
                    RootType::Constants => offset,
                    RootType::Descriptor => 64,
                    _ => 0,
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
                                    data: data.clone(),
                                },
                            ),
                        ],
                        views: &[View::RawUav(1)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(out[0][0], want, "{label}: offset {offset:#x}");
        }
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
}

/// MTBUF `op vdata, v5, s[8:11], 0 format:fmt offset:16` (no offen/idxen;
/// `op` 4..7 stores x..xyzw, 12..15 their d16 forms).
const fn mtbuf_store(op: u8, fmt: u8, vdata: u8) -> [u32; 2] {
    [
        0x3A << 26 | (fmt as u32) << 19 | (op as u32 & 7) << 16 | 16,
        0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (8 >> 2) << 16 | (vdata as u32) << 8 | 5,
    ]
}

/// Runs `shader` once with root constants `inputs` on every available
/// SM 6.6 host and returns the first `dwords` of its raw UAV, per device.
fn run_dwords(shader: &HostShader, inputs: [u32; 4], dwords: u32) -> Vec<(&'static str, Vec<u32>)> {
    let mut out = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match (u.root, u.slot) {
                (RootType::Constants, 0) => inputs[u.dword as usize],
                (RootType::Table, 1) => 0,
                other => panic!("unexpected user data {other:?}"),
            };
        }
        let r = host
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
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        out.push((label, r[0].clone()));
    }
    assert!(
        !out.is_empty(),
        "neither hardware nor WARP SM 6.6 device available"
    );
    out
}

#[test]
fn tbuffer_store_format_writes_the_formats_layout() {
    let f = |x: f32| x.to_bits();
    // (what, op, format, data in v1..v4, dwords 4..8 afterwards)
    type Case = (&'static str, u8, u8, [u32; 4], [u32; 4]);
    let cases: &[Case] = &[
        (
            "32_32_32_32 float xyzw",
            7,
            77,
            [f(1.5), f(-0.0), 0x7FC0_1234, 0x0000_0001],
            [f(1.5), f(-0.0), 0x7FC0_1234, 0x0000_0001],
        ),
        (
            "32_32_32_32 sint xyzw",
            7,
            76,
            [u32::MAX, 0x8000_0000, 7, 0x1234_5678],
            [u32::MAX, 0x8000_0000, 7, 0x1234_5678],
        ),
        (
            "32_32_32 float xyz",
            6,
            74,
            [f(2.0), f(3.0), f(4.0), 0xDEAD_BEEF],
            [f(2.0), f(3.0), f(4.0), 0],
        ),
        (
            "32_32 uint xy",
            5,
            63,
            [0xAABB_CCDD, 9, 0xDEAD_BEEF, 0xDEAD_BEEF],
            [0xAABB_CCDD, 9, 0, 0],
        ),
        (
            "32 float x",
            4,
            22,
            [f(-7.25), 1, 2, 3],
            [f(-7.25), 0, 0, 0],
        ),
        (
            // d16: the halves are stored as they are.
            "16_16 float d16_xy",
            13,
            29,
            [0xBC00_3555, 0xDEAD_BEEF, 0, 0],
            [0xBC00_3555, 0, 0, 0],
        ),
        (
            "16_16_16_16 float d16_xyzw",
            15,
            71,
            [0x1234_5678, 0x7C00_FC00, 0, 0],
            [0x1234_5678, 0x7C00_FC00, 0, 0],
        ),
    ];
    for &(what, op, fmt, inputs, want) in cases {
        let mut body = vec![vop1(0x001, 5, 0x80)]; // v_mov_b32 v5, 0
        body.extend(mtbuf_store(op, fmt, 1));
        let shader = build_valu_cs(&body);
        for (backend, out) in run_dwords(&shader, inputs, 8) {
            assert_eq!(
                out[4..8],
                want,
                "{backend}: tbuffer_store {what}: wrote {:#010x?}, want {want:#010x?}",
                &out[4..8],
            );
        }
    }
}

#[test]
fn tbuffer_store_format_refuses_what_it_does_not_convert() {
    for (what, op, fmt, reason) in [
        ("8_8_8_8 unorm", 7, 56, "a converted or narrow format"),
        ("16_16 uint", 5, 27, "a converted or narrow format"),
        ("16 float", 4, 13, "an element under a dword"),
        (
            "32_32_32_32 float, xy only",
            5,
            77,
            "some of its format's channels",
        ),
        ("32 float d16_x", 12, 22, "a converted or narrow format"),
        // f32 to f16 waits for nearest-even narrowing (#422).
        ("16_16 float xy", 5, 29, "a converted or narrow format"),
        (
            "16_16_16_16 float xyzw",
            7,
            71,
            "a converted or narrow format",
        ),
    ] {
        let mut body = vec![vop1(0x001, 5, 0x80)];
        body.extend(mtbuf_store(op, fmt, 1));
        match try_build_valu_cs(&body) {
            Ok(_) => panic!("tbuffer_store {what} lowered; it should be refused"),
            Err(e) => assert!(e.contains(reason), "tbuffer_store {what}: refused with {e}"),
        }
    }
}

/// A select whose mask is a plain SGPR (here a root constant), so the
/// structure pass does not follow it: this lane takes its own bit of the
/// number. Inline 0 and -1 masks pick src0 and src1 in every lane.
#[test]
fn v_cndmask_on_an_untracked_mask_tests_this_lanes_bit() {
    // v_cndmask_b32_e64 v0, v1, v2, <mask> (VOP3 0x101); s3 holds the mask.
    let from_sgpr = build_valu_cs(&vop3(0x101, 0, vgpr(1), vgpr(2), sgpr(3)));
    let hw = &[("hardware", false)];
    run_cases_on(
        &from_sgpr,
        &[[10, 20, 0, 0], [10, 20, 0, 1], [10, 20, 0, 2], [10, 20, 0, !0]],
        hw,
        |label, i, inp, got| {
            let want = if inp[3] & 1 != 0 { inp[1] } else { inp[0] };
            assert_eq!(got, want, "{label} case {i}");
        },
    );
    for (mask, pick) in [(128u16, 0usize), (193, 1)] {
        let k = build_valu_cs(&vop3(0x101, 0, vgpr(1), vgpr(2), mask));
        run_cases_on(&k, &[[10, 20, 0, 0]], hw, |label, _, inp, got| {
            assert_eq!(got, inp[pick], "{label} inline {mask}");
        });
    }
}

fn build_tbuffer_load_cs(op: u8, format: u8) -> HostShader {
    let mut words = Vec::new();
    // s[4:5] = descriptor table address (heap index 0 = SRV, index 1 = UAV).
    words.push(s_mov_b32(5, 0x80)); // inline constant 0
    words.extend_from_slice(&s_load_dwordx4_at(8, 4, 0));
    words.extend_from_slice(&s_load_dwordx4_at(12, 4, 32));
    // v4 = byte offset (s0); initialize v0..v3 with sentinel (s1) to verify
    // partial loads (_xy, _xyz) do not clobber unloaded VGPRs.
    words.push(vop1(0x001, 4, sgpr(0)));
    for r in 0..4u8 {
        words.push(vop1(0x001, r, sgpr(1)));
    }
    words.extend_from_slice(&tbuffer_load_format(op, format, 0, 4, 8));
    words.extend_from_slice(&buffer_store_dwordx4(0, 12, 0));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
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
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [1, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        per_lane_only: false,
        console_cf: false,
        target: super::Target::ANY,
        linked_cols: None,
        crumbs: None,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");

    let shader = HostShader {
        stride_table: false,
        bvh_window: lowered.bvh_window,
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
    };

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        let ours = copy[4..20].to_vec();
        v.validate(&mut copy).expect("DXIL validation failed");
        assert_eq!(copy[4..20], ours[..], "container hash mismatch");
    }

    shader
}

#[test]
fn tbuffer_load_format_zero_pads_missing_channels() {
    const SENTINEL: u32 = 0xDEAD_BEEF;
    let f = f32::to_bits;

    struct Case<'a> {
        name: &'a str,
        op: u8,
        format: u8,
        data: &'a [u32],
        reads: &'a [(u32, [u32; 4])],
    }

    let suite: &[Case] = &[
        // 1-channel formats (_xyzw): channels 1..4 must be strictly 0 (not 1/1.0 in .w).
        Case {
            name: "8_UNORM_xyzw",
            op: 3,
            format: 1,
            data: &[0x0056_34FF],
            reads: &[(0, [f(1.0), 0, 0, 0]), (3, [f(0.0), 0, 0, 0])],
        },
        Case {
            name: "8_UINT_xyzw",
            op: 3,
            format: 5,
            data: &[0x0000_2A00],
            reads: &[(1, [42, 0, 0, 0])],
        },
        Case {
            name: "8_SINT_xyzw",
            op: 3,
            format: 6,
            data: &[0x00FE_0000],
            reads: &[(2, [(-2i32) as u32, 0, 0, 0])],
        },
        Case {
            name: "16_FLOAT_xyzw",
            op: 3,
            format: 13,
            data: &[0xC000_3C00],
            reads: &[(0, [f(1.0), 0, 0, 0]), (2, [f(-2.0), 0, 0, 0])],
        },
        Case {
            name: "32_UINT_xyzw",
            op: 3,
            format: 20,
            data: &[0x1234_5678],
            reads: &[(0, [0x1234_5678, 0, 0, 0])],
        },
        Case {
            name: "32_SINT_xyzw",
            op: 3,
            format: 21,
            data: &[(-74i32) as u32],
            reads: &[(0, [(-74i32) as u32, 0, 0, 0])],
        },
        Case {
            name: "32_FLOAT_xyzw",
            op: 3,
            format: 22,
            data: &[f(42.5)],
            reads: &[(0, [f(42.5), 0, 0, 0])],
        },
        // 2-channel formats (_xyzw): channels 2..4 must be strictly 0.
        Case {
            name: "8_8_UNORM_xyzw",
            op: 3,
            format: 14,
            data: &[0xFF00_00FF],
            reads: &[(0, [f(1.0), f(0.0), 0, 0]), (2, [f(0.0), f(1.0), 0, 0])],
        },
        Case {
            name: "16_16_SNORM_xyzw",
            op: 3,
            format: 24,
            data: &[0x8000_7FFF],
            reads: &[(0, [f(1.0), f(-1.0), 0, 0])],
        },
        Case {
            name: "16_16_FLOAT_xyzw",
            op: 3,
            format: 29,
            data: &[0xC000_3C00],
            reads: &[(0, [f(1.0), f(-2.0), 0, 0])],
        },
        Case {
            name: "32_32_UINT_xyzw",
            op: 3,
            format: 62,
            data: &[0xDEAD_0001, 0xBEEF_0002],
            reads: &[(0, [0xDEAD_0001, 0xBEEF_0002, 0, 0])],
        },
        Case {
            name: "32_32_FLOAT_xyzw",
            op: 3,
            format: 64,
            data: &[f(1.5), f(-3.25)],
            reads: &[(0, [f(1.5), f(-3.25), 0, 0])],
        },
        // 3-channel formats (_xyzw): channel 3 (.w) must be strictly 0.
        Case {
            name: "10_11_11_FLOAT_xyzw",
            op: 3,
            format: 36,
            data: &[0x7820_0440],
            reads: &[(0, [f(4.0), f(2.0), f(1.0), 0])],
        },
        Case {
            name: "11_11_10_FLOAT_xyzw",
            op: 3,
            format: 43,
            data: &[0x8810_01E0],
            reads: &[(0, [f(1.0), f(2.0), f(4.0), 0])],
        },
        Case {
            name: "32_32_32_UINT_xyzw",
            op: 3,
            format: 72,
            data: &[10, 20, 30],
            reads: &[(0, [10, 20, 30, 0])],
        },
        Case {
            name: "32_32_32_SINT_xyzw",
            op: 3,
            format: 73,
            data: &[(-1i32) as u32, (-2i32) as u32, 3],
            reads: &[(0, [(-1i32) as u32, (-2i32) as u32, 3, 0])],
        },
        Case {
            name: "32_32_32_FLOAT_xyzw",
            op: 3,
            format: 74,
            data: &[f(1.0), f(2.0), f(-3.0)],
            reads: &[(0, [f(1.0), f(2.0), f(-3.0), 0])],
        },
        // Partial loads (_xyz, _xy) and 4-channel controls.
        Case {
            name: "8_UNORM_xyz",
            op: 2,
            format: 1,
            data: &[0x0000_00FF],
            reads: &[(0, [f(1.0), 0, 0, SENTINEL])],
        },
        Case {
            name: "16_16_FLOAT_xyz",
            op: 2,
            format: 29,
            data: &[0xC000_3C00],
            reads: &[(0, [f(1.0), f(-2.0), 0, SENTINEL])],
        },
        Case {
            name: "8_8_8_8_UNORM_xyz",
            op: 2,
            format: 56,
            data: &[0xFF00_FFFF],
            reads: &[(0, [f(1.0), f(1.0), f(0.0), SENTINEL])],
        },
        Case {
            name: "8_UNORM_xy",
            op: 1,
            format: 1,
            data: &[0x0000_00FF],
            reads: &[(0, [f(1.0), 0, SENTINEL, SENTINEL])],
        },
        Case {
            name: "32_32_32_FLOAT_xy",
            op: 1,
            format: 74,
            data: &[f(1.0), f(2.0), f(-3.0)],
            reads: &[(0, [f(1.0), f(2.0), SENTINEL, SENTINEL])],
        },
        Case {
            name: "32_32_32_32_FLOAT_xy",
            op: 1,
            format: 77,
            data: &[f(1.0), f(-2.0), f(3.5), f(-4.25)],
            reads: &[(0, [f(1.0), f(-2.0), SENTINEL, SENTINEL])],
        },
        Case {
            name: "8_8_8_8_UNORM_xyzw",
            op: 3,
            format: 56,
            data: &[0xFF00_FF00],
            reads: &[(0, [f(0.0), f(1.0), f(0.0), f(1.0)])],
        },
        Case {
            name: "32_32_32_32_FLOAT_xyzw",
            op: 3,
            format: 77,
            data: &[f(1.0), f(-2.0), f(3.5), f(-4.25)],
            reads: &[(0, [f(1.0), f(-2.0), f(3.5), f(-4.25)])],
        },
    ];

    let compiled: Vec<(&Case, HostShader)> = suite
        .iter()
        .map(|case| (case, build_tbuffer_load_cs(case.op, case.format)))
        .collect();

    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (backend, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {backend} device; skipped");
            continue;
        };
        for &(case, ref shader) in &compiled {
            let (root, pso) = host.compute_pipeline(shader).unwrap_or_else(|e| {
                panic!("{backend}: {}: compute_pipeline failed: {e}", case.name)
            });
            for &(byte_off, want) in case.reads {
                let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => match u.dword {
                            0 => byte_off,
                            1 => SENTINEL,
                            _ => 0,
                        },
                        (RootType::Table, 1) => 0,
                        other => panic!("unexpected user data {other:?}"),
                    };
                }
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &[
                                View::Buffer {
                                    data: case.data,
                                    stride: Stride::Raw,
                                },
                                View::RawUav(4),
                            ],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{backend}: {}: dispatch failed: {e}", case.name));
                let got: [u32; 4] = out[0][..4].try_into().expect("4 dwords");
                assert_eq!(
                    got, want,
                    "{backend}: {} @ off {byte_off}: got {got:#010x?}, want {want:#010x?}",
                    case.name,
                );
            }
        }
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
}

/// SMEM load (`op`: `0x00` `s_load_dword`, `0x01` `x2`, `0x02` `x4`, `0x03` `x8`,
/// `0x08` `s_buffer_load_dword`, `0x09` `s_buffer_load_dwordx2`).
const fn smem_load(op: u8, sdst: u8, sbase: u8, soffset: u8, imm_off: u32) -> [u32; 2] {
    [
        0x3D << 26 | (op as u32) << 18 | (sdst as u32) << 6 | (sbase as u32 >> 1),
        (soffset as u32) << 25 | (imm_off & 0x1F_FFFF),
    ]
}

/// MIMG `image_load v[vdata], v[vaddr:vaddr+1], s[srsrc:srsrc+7] dmask:0x1 dim:SQ_RSRC_IMG_2D`.
const fn image_load_2d_r(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x3C << 26 | 0x1 << 8 | 0x1 << 3,
        ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | (vaddr as u32),
    ]
}

fn build_and_validate_cs(native: &NativeProgram) -> Result<HostShader, crate::ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    let lowered = lower::lower(&lower::Parts {
        per_lane_only: false,
        console_cf: false,
        target: super::Target::ANY,
        linked_cols: None,
        crumbs: None,
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })?;
    let shader = HostShader {
        stride_table: false,
        bvh_window: lowered.bvh_window,
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        let ours = copy[4..20].to_vec();
        v.validate(&mut copy).expect("DXIL validation failed");
        assert_eq!(copy[4..20], ours[..], "container hash mismatch");
    }
    Ok(shader)
}

#[test]
#[ignore = "#1376 reads a strided descriptor's scalar loads through a structured view; the train's host buffer views are raw (598d2218, scalar_buffer_load_uses_byte_offsets_with_a_raw_host_view)"]
fn s_buffer_load_and_multi_descriptor_data_execute() {
    use super::host::Stride;

    // One `s_load_dwordx16 s[8:23], s[0:1], 0` loads two 32-byte heap slots at once:
    // - s[8:11]  (first=0, heap[0]): StructuredBuffer (stride=16, 3 records = 12 dwords)
    // - s[16:19] (first=8, heap[1]): RawUav (5 dwords = 20 bytes)
    // Reads s10 (num_records=3), s9>>16 (stride=16), s_buffer_load_dwordx2 from
    // record 2 (offset 0x20), and s18 (UAV byte size = 20).
    let mut words = vec![s_mov_b32(1, 0x80)];
    words.extend_from_slice(&smem_load(0x04, 8, 0, 125, 0)); // s_load_dwordx16 s[8:23], s[0:1], 0
    words.push(sop2(0x20, 24, 9, 0x90)); // s_lshr_b32 s24, s9, 16 (stride)
    words.extend_from_slice(&smem_load(0x09, 26, 8, 125, 0x20)); // s_buffer_load_dwordx2 s[26:27], s[8:11], 0x20
    for (k, sreg) in [10u8, 24, 26, 27, 18].into_iter().enumerate() {
        words.push(vop1(0x001, k as u8, sgpr(sreg)));
        words.extend_from_slice(&buffer_store_dword(k as u8, 16, (k * 4) as u16));
    }
    words.push(S_ENDPGM);

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 16,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    let shader = build_and_validate_cs(&native).expect("lower structured s_buffer_load + x8 data");
    let sb_data: [u32; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 0xCAFE_1234, 0xBEEF_5678, 11, 12];
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else { continue };
        let (root, pso) = host.compute_pipeline(&shader).expect(label);
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[
                        View::Buffer {
                            data: &sb_data,
                            stride: Stride::Structured(16),
                        },
                        View::RawUav(5),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect(label);
        assert_eq!(
            out[0],
            vec![3, 16, 0xCAFE_1234, 0xBEEF_5678, 20],
            "{label}: unexpected structured descriptor/s_buffer_load output"
        );
        ran += 1;
    }
    assert!(ran > 0);
}

#[test]
fn root_descriptor_scalar_loads_execute() {
    // s0 = dynamic dword index into Root SRV; s[2:3] = Root CBV (slot 1);
    // s[4:5] = Root SRV (slot 2); s6 = Table (slot 3) with RawUav(2).
    let mut words = vec![s_mov_b32(7, 0x80), sop2(0x1E, 16, 0, 0x82)]; // s16 = s0 << 2
    words.extend_from_slice(&smem_load(0x02, 8, 6, 125, 0)); // s_load_dwordx4 s[8:11], s[6:7], 0
    words.extend_from_slice(&smem_load(0x01, 12, 2, 125, 0x10)); // s_load_dwordx2 s[12:13], s[2:3], 0x10 (Root CBV)
    words.extend_from_slice(&smem_load(0x00, 14, 4, 16, 0x04)); // s_load_dword s14, s[4:5], s16 + 0x04 (Root SRV)
    words.push(sop2(0x00, 15, 12, 13)); // s_add_u32 s15, s12, s13
    words.push(vop1(0x001, 0, sgpr(15)));
    words.push(vop1(0x001, 1, sgpr(14)));
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.extend_from_slice(&buffer_store_dword(1, 8, 4));
    words.push(S_ENDPGM);

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 1,
                user_data: 2,
                slot: 1,
            },
            RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 4,
                slot: 2,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 3,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 1,
                stride: 0,
                dwords: 2,
                user_data: 2,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 2,
                user_data: 4,
                slot: 2,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 6,
                slot: 3,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 7 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    let shader = build_and_validate_cs(&native).expect("lower root CBV/SRV scalar loads");
    assert_eq!(shader.root_cbvs, vec![1]);
    assert_eq!(shader.root_srvs, vec![2]);

    let cbv_words = [10u32, 20, 30, 40, 100, 250, 0, 0];
    let srv_words = [9u32, 8, 7, 0x1234_5678, 0x9ABC_DEF0];
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else { continue };
        let (root, pso) = host.compute_pipeline(&shader).expect(label);
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match (u.root, u.slot) {
                (RootType::Constants, 0) => 3, // (3 << 2) + 4 = 16 -> srv_words[4]
                (RootType::Table, 3) => 0,
                other => panic!("unexpected user data {other:?}"),
            };
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    // Stage user data is root param 0; root_cbvs=[1] is param 1; root_srvs=[2] is param 2.
                    roots: vec![
                        (0, Root::Constants(ud)),
                        (
                            1,
                            Root::View {
                                srv: false,
                                data: cbv_words.to_vec(),
                            },
                        ),
                        (
                            2,
                            Root::View {
                                srv: true,
                                data: srv_words.to_vec(),
                            },
                        ),
                    ],
                    views: &[View::RawUav(2)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect(label);
        assert_eq!(
            out[0],
            vec![350, 0x9ABC_DEF0],
            "{label}: root SMEM mismatch"
        );
        ran += 1;
    }
    assert!(ran > 0);
}

#[test]
fn twin_descriptor_loads_used_metadata_and_dead_desc_phi_edges() {
    use super::host::Stride;

    // 1. Twin bindless `s_load_dwordx8` from ResourceHeap (heap index 1 = 4x2 Texture2D),
    //    plus descriptor-only `s_load_dwordx4` on a Table StructuredBuffer (stride=8, 5 records),
    //    plus a dead descriptor-dword phi edge where physical SGPR s24 holds a real scalar (77)
    //    on the taken path and a clobbered descriptor address dword on the untaken path.
    // s0 = flag (1), s1 = bindless heap index (2), s2 = ResourceHeap base, s3 = Table base.
    let mut words = vec![
        s_mov_b32(4, 2),    // s4 = ResourceHeap base lo
        s_mov_b32(5, 0x80), // s5 = 0
        s_mov_b32(6, 3),    // s6 = Table base lo
        s_mov_b32(7, 0x80), // s7 = 0
    ];
    words.extend_from_slice(&smem_load(0x02, 28, 6, 125, 0)); // s[28:31] = UAV at table offset 0

    // Twin load #1 via v_readfirstlane_b32: reads ONLY image width/height from dwords 1..2!
    words.push(vop1(0x001, 1, sgpr(1))); // v1 = s1 (heap index 1)
    words.push(0x7E00_0000 | (8 << 17) | (0x002 << 9) | vgpr(1) as u32); // v_readfirstlane_b32 s8, v1
    words.push(sop2(0x1E, 8, 8, 0x85)); // s_lshl_b32 s8, s8, 5 (heap byte offset)
    words.extend_from_slice(&smem_load(0x03, 12, 4, 8, 0)); // s_load_dwordx8 s[12:19], s[4:5], s8
    // Extract height - 1 from s14 bits 29:14 -> height - 1 = 1 (for 4x2 texture)
    words.push(sop2(0x20, 20, 14, 0x8E)); // s_lshr_b32 s20, s14, 14

    // Twin load #2 via a separate v_readfirstlane_b32 of v1: performs `image_load`!
    words.push(0x7E00_0000 | (9 << 17) | (0x002 << 9) | vgpr(1) as u32); // v_readfirstlane_b32 s9, v1
    words.push(sop2(0x1E, 9, 9, 0x85)); // s_lshl_b32 s9, s9, 5
    words.extend_from_slice(&smem_load(0x03, 32, 4, 9, 0)); // s_load_dwordx8 s[32:39], s[4:5], s9
    words.push(vop1(0x001, 2, 0x80)); // v2 = 0
    words.push(vop1(0x001, 3, 0x80)); // v3 = 0
    words.extend_from_slice(&image_load_2d_r(4, 2, 32)); // image_load v4, v[2:3], s[32:39]

    // Branch testing dead descriptor-dword phi edge on s24 + descriptor-only UsedResource load:
    // s24 = 77; if (s0 == 0) { s_load_dwordx4 s[24:27], s[6:7], 0x20 }
    words.push(s_mov_b32(24, 0xC1)); // placeholder; set s24 = 77 via literal:
    *words.last_mut().unwrap() = 0xBE80_03FF | (24 << 16);
    words.push(77);
    words.push(0xBF06_8000); // s_cmp_eq_u32 s0, 0
    words.push(0xBF84_0002); // s_cbranch_scc0 +2 (skip 2-dword s_load_dwordx4)
    words.extend_from_slice(&smem_load(0x02, 24, 6, 125, 0x20)); // clobbers s24 with Missing(OTHER) on untaken branch!
    // Join block: also do descriptor-only load into s[40:43] to read UsedResource record count (5) & stride (8)
    words.extend_from_slice(&smem_load(0x02, 40, 6, 125, 0x20));
    words.push(sop2(0x20, 44, 41, 0x90)); // s_lshr_b32 s44, s41, 16 (stride = 8)

    // Store [s20 (height-1 = 1), v4 (texel R bits), s24 (77), s42 (records = 5), s44 (stride = 8)]
    words.push(vop1(0x001, 0, sgpr(20)));
    words.extend_from_slice(&buffer_store_dword(0, 28, 0));
    words.extend_from_slice(&buffer_store_dword(4, 28, 4));
    words.push(vop1(0x001, 0, sgpr(24)));
    words.extend_from_slice(&buffer_store_dword(0, 28, 8));
    words.push(vop1(0x001, 0, sgpr(42)));
    words.extend_from_slice(&buffer_store_dword(0, 28, 12));
    words.push(vop1(0x001, 0, sgpr(44)));
    words.extend_from_slice(&buffer_store_dword(0, 28, 16));
    words.push(S_ENDPGM);

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 1,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 3,
                slot: 2,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 3,
                slot: 2,
            },
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 8,
                dwords: 4,
                user_data: 3,
                slot: 2,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 4 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    let shader = build_and_validate_cs(&native).expect("lower twin + used + dead-phi-edge");
    let texels = [[3.5f32, 0.0, 0.0, 1.0]; 8]; // 4x2 texture -> width=4, height=2
    let sb_words = [0u32; 10]; // 10 dwords = 40 bytes -> 5 records of stride 8
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else { continue };
        let (root, pso) = host.compute_pipeline(&shader).expect(label);
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match (u.root, u.slot, u.dword) {
                (RootType::Constants, 0, 0) => 1, // s0 = 1 (skip untaken clobber)
                (RootType::Constants, 0, 1) => 1, // s1 = heap index 1 (Texture2D)
                (RootType::Table, 2, _) => 0, // table starts at heap index 0 (UAV=0, SB=2 -> offset 0x40? Wait: 0x20 bytes = heap index 1! Put Texture at index 2!)
                other => panic!("unexpected user data {other:?}"),
            };
        }
        // Fix heap layout: Table base = 0 -> offset 0x00 is heap[0] (RawUav), offset 0x20 is heap[1] (SB stride 8);
        // heap[2] is the bindless 4x2 Texture2D, so pass s1 = 2!
        for u in &shader.user_data {
            if (u.root, u.slot, u.dword) == (RootType::Constants, 0, 1) {
                ud[u.index as usize] = 2;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[
                        View::RawUav(5),
                        View::Buffer {
                            data: &sb_words,
                            stride: Stride::Structured(8),
                        },
                        View::Texture(4, 2, &texels),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect(label);
        assert_eq!(
            out[0],
            vec![1, 3.5f32.to_bits(), 77, 5, 8],
            "{label}: twin/used/phi mismatch"
        );
        ran += 1;
    }
    assert!(ran > 0);

    // 2. Reading a descriptor's raw base-address dword (dword 0) unconditionally still fails.
    let bad_words = [
        s_mov_b32(1, 0x80),
        smem_load(0x02, 4, 0, 125, 0)[0],
        smem_load(0x02, 4, 0, 125, 0)[1],
        vop1(0x001, 0, sgpr(4)), // v0 = s4 (dword 0: raw GPU VA!)
        buffer_store_dword(0, 4, 0)[0],
        buffer_store_dword(0, 4, 0)[1],
        S_ENDPGM,
    ];
    let mut bad_native = native.clone();
    bad_native.layout = vec![RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    bad_native.used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    bad_native.io = StageIo::Cs(ComputeIo {
        rsrc2: 1 << 1,
        threads: [1, 1, 1],
    });
    bad_native.code = bad_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let err = build_and_validate_cs(&bad_native).expect_err("raw descriptor address must fail");
    assert_eq!(
        err,
        crate::ShaderError::Unsupported {
            offset: 16,
            what: "a descriptor's address or format read as data",
        }
    );
}

#[test]
fn duplicate_branch_target_critical_edge_produces_valid_dxil() {
    // Block 0 sets s6 = 7 and skips block 1 when s0 != 0. Block 1 sets
    // s6 = 11 and ends with a conditional branch whose taken and fallthrough
    // targets are both the join block.
    let shader = build_valu_cs(&[
        s_mov_b32(6, 0x80 + 7),
        0xBF07_8000, // s_cmp_lg_u32 s0, 0
        0xBF85_0002, // s_cbranch_scc1 -> join
        s_mov_b32(6, 0x80 + 11),
        0xBF84_0000,             // s_cbranch_scc0 +0 -> join (taken == not_taken)
        vop1(0x001, 0, sgpr(6)), // v_mov_b32 v0, s6
    ]);
    let cases = [([0, 0, 0, 0], 11u32), ([1, 0, 0, 0], 7u32)];
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, _, got| {
        assert_eq!(got, cases[i].1, "{backend}: case {i}");
    });
}

#[test]
fn scalar_min_max_set_scc_to_the_comparison() {
    // op s6, s0, s1; s_cselect_b32 s7, 1, 0 (reads SCC); v_mov_b32 v0, s7
    let scc_of = |op: u8| {
        build_valu_cs(&[
            sop2(op, 6, 0, 1),
            sop2(0x0a, 7, 129, 128),
            vop1(0x001, 0, sgpr(7)),
        ])
    };
    // (opcode, name, [s0, s1] -> SCC). The old lowering set SCC to result != 0,
    // which is wrong whenever the picked value is non-zero but the test failed.
    type Cases = &'static [([u32; 2], u32)];
    let ops: &[(u8, &str, Cases)] = &[
        (
            0x06,
            "s_min_i32",
            &[
                ([1, 2], 1),
                ([2, 1], 0),
                ([5, 5], 0),
                ([0xffff_ffff, 1], 1),
                ([0, 3], 1),
            ],
        ),
        (
            0x07,
            "s_min_u32",
            &[([1, 2], 1), ([2, 1], 0), ([0xffff_ffff, 1], 0)],
        ),
        (
            0x08,
            "s_max_i32",
            &[([3, 2], 1), ([2, 3], 0), ([7, 7], 0), ([0xffff_ffff, 1], 0)],
        ),
        (
            0x09,
            "s_max_u32",
            &[([3, 2], 1), ([2, 3], 0), ([0xffff_ffff, 1], 1)],
        ),
    ];
    for &(op, name, cases) in ops {
        let shader = scc_of(op);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| [c.0[0], c.0[1], 0, 0]).collect();
        run_cases(&shader, &inputs, |backend, i, inp, got| {
            let want = cases[i].1;
            assert_eq!(
                got, want,
                "{backend}: {name}({:#x}, {:#x}) SCC = {got}, want {want}",
                inp[0], inp[1]
            );
        });
    }
}

/// Every f32 compare against NaNs, with two registers and with one register
/// compared to itself (`x != x`, the pattern a driver that assumes no NaNs
/// folds away). Ordered compares are false for a NaN, unordered ones true.
#[test]
fn v_cmp_f32_all_predicates_with_nan() {
    let nan = f32::NAN.to_bits();
    let f = f32::to_bits;
    use std::cmp::Ordering::{Equal, Greater, Less};
    // (VOPC opcode, name, expected for how a compares to b; None for a NaN)
    type Want = fn(Option<std::cmp::Ordering>) -> bool;
    let ops: &[(u16, &str, Want)] = &[
        (0x01, "lt", |o| o == Some(Less)),
        (0x02, "eq", |o| o == Some(Equal)),
        (0x03, "le", |o| matches!(o, Some(Less | Equal))),
        (0x04, "gt", |o| o == Some(Greater)),
        (0x06, "ge", |o| matches!(o, Some(Greater | Equal))),
        (0x07, "o", |o| o.is_some()),
        (0x08, "u", |o| o.is_none()),
        (0x09, "nge", |o| !matches!(o, Some(Greater | Equal))),
        (0x0a, "nlg", |o| !matches!(o, Some(Less | Greater))),
        (0x0b, "ngt", |o| o != Some(Greater)),
        (0x0c, "nle", |o| !matches!(o, Some(Less | Equal))),
        (0x0d, "neq", |o| o != Some(Equal)),
        (0x0e, "nlt", |o| o != Some(Less)),
    ];
    let pairs = [
        [f(1.0), f(2.0)],
        [f(2.0), f(2.0)],
        [nan, f(1.0)],
        [f(1.0), nan],
        [nan, nan],
        [0xFFC0_0000, f(0.0)], // a negative quiet NaN
    ];
    for &(op, name, want) in ops {
        // v_cmp_<op>_f32_e64 s20, v1, v2 / v1, v1; v_cndmask_b32_e64 v0, 0, 1, s20
        for (src1, what) in [(vgpr(2), "v1, v2"), (vgpr(1), "v1, v1")] {
            let mut body = vop3(op, 20, vgpr(1), src1, 0x80).to_vec();
            body.extend_from_slice(&vop3(0x101, 0, 0x80, 0x81, sgpr(20)));
            let shader = build_valu_cs(&body);
            let inputs: Vec<[u32; 4]> = pairs.iter().map(|p| [p[0], p[1], 0, 0]).collect();
            run_cases(&shader, &inputs, |backend, _, inp, got| {
                let a = f32::from_bits(inp[0]);
                let b = if src1 == vgpr(1) {
                    a
                } else {
                    f32::from_bits(inp[1])
                };
                let w = u32::from(want(a.partial_cmp(&b)));
                assert_eq!(
                    got, w,
                    "{backend}: v_cmp_{name}_f32({what}) on ({a}, {b}) = {got}, want {w}"
                );
            });
        }
    }
}

/// The 16-bit conversions of a NaN give 0, as on the hardware.
#[test]
fn v_cvt_16_f16_of_nan_is_zero() {
    for (op, name) in [(0x052u16, "v_cvt_u16_f16"), (0x053, "v_cvt_i16_f16")] {
        // op v0, v1
        let shader = build_valu_cs(&[vop1(op, 0, vgpr(1))]);
        let cases = [
            [0x7E00, 0, 0, 0],
            [0xFE00, 0, 0, 0],
            [0x7C01, 0, 0, 0],
            [0x3C00, 0, 0, 0],
        ];
        run_cases(&shader, &cases, |backend, i, inp, got| {
            let want = u32::from(i == 3);
            assert_eq!(
                got & 0xFFFF,
                want,
                "{backend}: {name}({:#06x}) = {got:#x}, want {want}",
                inp[0]
            );
        });
    }
}

/// `v_med3_f32` orders -0 below +0, like the hardware's minimum and maximum,
/// also when a NaN makes it the minimum of three.
#[test]
fn v_med3_f32_orders_negative_zero_below_positive_zero() {
    // v_med3_f32 v0, v1, v2, v3 (VOP3 opcode 0x157)
    let shader = build_valu_cs(&vop3(0x157, 0, vgpr(1), vgpr(2), vgpr(3)));
    let (pz, nz, nan) = (0_u32, 0x8000_0000_u32, f32::NAN.to_bits());
    let (one, m1) = (1.0f32.to_bits(), (-1.0f32).to_bits());
    let cases: &[([u32; 4], u32)] = &[
        ([pz, nz, one, 0], pz),
        ([nz, pz, one, 0], pz),
        ([nz, nz, pz, 0], nz),
        ([pz, pz, nz, 0], pz),
        ([m1, nz, pz, 0], nz),
        ([nz, m1, pz, 0], nz),
        // A NaN: the minimum of the other two.
        ([nan, nz, pz, 0], nz),
        ([pz, nan, nz, 0], nz),
        ([pz, nz, nan, 0], nz),
    ];
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_med3_f32({:#010x}, {:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });
}

/// A loop stopped by the iteration limit leaves the program (see
/// `LOOP_LIMIT`), also when it loops back through a conditional branch: it
/// must not go on past the loop and store what it had so far.
#[test]
fn loop_stopped_by_the_limit_stores_nothing() {
    // s_mov_b32 s6, 0
    // loop: s_add_u32 s6, s6, 1; s_cmp_lg_u32 s0, 0; s_cbranch_scc1 loop
    // v_mov_b32 v0, s6 (then stored)
    let shader = build_valu_cs(&[
        s_mov_b32(6, 0x80),
        sop2(0x00, 6, 6, 0x81),
        0xBF07_8000,          // s_cmp_lg_u32 s0, 0
        0xBF85_0000 | 0xFFFD, // s_cbranch_scc1 -3 dwords: the s_add
        vop1(0x001, 0, sgpr(6)),
    ]);
    // s0 = 0: one pass, stores 1. s0 = 1: never ends on the console; here
    // it stops at the limit and stores nothing (the buffer stays zero).
    run_cases(&shader, &[[0; 4], [1, 0, 0, 0]], |backend, i, _, got| {
        let want = [1, 0][i];
        assert_eq!(
            got, want,
            "{backend}: s0 = {i}: stored {got:#x}, want {want:#x}"
        );
    });
}

/// Builds a 4-thread Wave32 compute shader (fits in one wave on every D3D12
/// host including WARP) that receives 4 root constants in `s0..s3`, runs
/// `body` (leaving its two output dwords in `v0` and `v1`), and writes them
/// to dwords 0 and 1 of the raw UAV at heap index 0.
fn build_wave4_cs(body: &[u32]) -> HostShader {
    let mut words = Vec::new();
    words.push(s_mov_b32(5, 0x80));
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.extend_from_slice(&buffer_store_dword(1, 8, 4));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 12,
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
            rsrc2: 5 << 1,
            threads: [4, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        per_lane_only: false,
        console_cf: false,
        target: super::Target::ANY,
        linked_cols: None,
        crumbs: None,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");

    let shader = HostShader {
        stride_table: false,
        bvh_window: lowered.bvh_window,
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

const fn s_or_saveexec_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x3D << 8 | src0 as u32
}

const fn vop3b(op: u16, vdst: u8, sdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | (sdst as u32 & 0x7F) << 8 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
    ]
}

const fn v_mov_dpp8(vdst: u8, vsrc: u8, sel: u32) -> [u32; 2] {
    [vop1(0x001, vdst, 0xE9), vsrc as u32 | (sel << 8)]
}

const fn v_mov_row_mirror(vdst: u8, vsrc: u8) -> [u32; 2] {
    [
        vop1(0x001, vdst, 0xFA),
        vsrc as u32 | (0x140 << 8) | (1 << 19) | (0xF << 24) | (0xF << 28),
    ]
}

const fn v_add_f16_dpp8(vdst: u8, vsrc0: u8, vsrc1: u8, sel: u32) -> [u32; 2] {
    [
        (0x32u32 << 25) | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | 0xE9,
        vsrc0 as u32 | (sel << 8),
    ]
}

const fn v_add_f16_row_mirror(vdst: u8, vsrc0: u8, vsrc1: u8) -> [u32; 2] {
    [
        (0x32u32 << 25) | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | 0xFA,
        vsrc0 as u32 | (0x140 << 8) | (1 << 19) | (0xF << 24) | (0xF << 28),
    ]
}

fn run_cases2(
    shader: &HostShader,
    cases: &[[u32; 4]],
    mut check: impl FnMut(&str, usize, [u32; 4], [u32; 2]),
) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(p) => p,
            // WARP does not support fixed WaveSize(32) on SM 6.6.
            Err(e) if warp => {
                eprintln!("{label}: compute_pipeline skipped ({e})");
                continue;
            }
            Err(e) => panic!("{label}: compute_pipeline failed: {e}"),
        };
        for (i, &inputs) in cases.iter().enumerate() {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => inputs[u.dword as usize],
                    (RootType::Table, 1) => 0,
                    other => panic!("unexpected user data {other:?}"),
                };
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(2)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            check(label, i, inputs, [out[0][0], out[0][1]]);
        }
        ran += 1;
    }
    if ran == 0 {
        eprintln!("no SM 6.6 device supporting WaveSize(32) available; execution skipped");
    }
}

#[test]
fn whole_wave_u64_sum_carries_across_lanes() {
    let mut body = Vec::new();
    // Per-lane input: v6 = s0 (lo), v7 = s1 (hi).
    body.push(vop1(0x001, 6, sgpr(0)));
    body.push(vop1(0x001, 7, sgpr(1)));
    // Whole-wave 64-bit unsigned sum over Wave32.
    body.push(s_or_saveexec_b32(12, 0xC1)); // s_or_saveexec_b32 s12, -1
    body.extend_from_slice(&vop3(0x101, 2, 0x80, vgpr(6), sgpr(12))); // v2 = mask ? v6 : 0
    body.extend_from_slice(&vop3(0x101, 3, 0x80, vgpr(7), sgpr(12))); // v3 = mask ? v7 : 0
    for sel in [14570689u32, 9658386, 2340] {
        body.extend_from_slice(&v_mov_dpp8(4, 2, sel));
        body.extend_from_slice(&v_mov_dpp8(5, 3, sel));
        body.extend_from_slice(&vop3b(0x30F, 2, 106, vgpr(4), vgpr(2), 0));
        body.extend_from_slice(&vop3b(0x128, 3, 106, vgpr(5), vgpr(3), sgpr(106)));
    }
    body.extend_from_slice(&v_mov_row_mirror(4, 2));
    body.extend_from_slice(&v_mov_row_mirror(5, 3));
    body.extend_from_slice(&vop3b(0x30F, 2, 106, vgpr(4), vgpr(2), 0));
    body.extend_from_slice(&vop3b(0x128, 3, 106, vgpr(5), vgpr(3), sgpr(106)));
    body.extend_from_slice(&vop3(0x378, 4, vgpr(2), 0x80, 0x80)); // v_permlanex16_b32
    body.extend_from_slice(&vop3(0x378, 5, vgpr(3), 0x80, 0x80));
    body.extend_from_slice(&vop3b(0x30F, 2, 106, vgpr(4), vgpr(2), 0));
    body.extend_from_slice(&vop3b(0x128, 3, 106, vgpr(5), vgpr(3), sgpr(106)));
    body.extend_from_slice(&vop3(0x360, 14, vgpr(2), 0x80, 0)); // v_readlane_b32 s14, v2, 0
    body.extend_from_slice(&vop3(0x360, 15, vgpr(3), 0x80, 0)); // v_readlane_b32 s15, v3, 0
    body.push(s_mov_b32(126, 12)); // restore exec_lo
    body.push(vop1(0x001, 0, sgpr(14)));
    body.push(vop1(0x001, 1, sgpr(15)));

    let shader = build_wave4_cs(&body);
    let cases: &[([u32; 4], u64)] = &[
        // 4 * ((3 << 32) | 0x8000_0001) = (14 << 32) | 4 (2 carries into hi)
        ([0x8000_0001, 3, 0, 0], (14u64 << 32) | 4),
        // 4 * ((0 << 32) | 0xFFFF_FFFF) = (3 << 32) | 0xFFFF_FFFC
        ([0xFFFF_FFFF, 0, 0, 0], (3u64 << 32) | 0xFFFF_FFFC),
    ];
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases2(&shader, &inputs, |backend, i, inp, [lo, hi]| {
        let want = cases[i].1;
        let got = (u64::from(hi) << 32) | u64::from(lo);
        assert_eq!(
            got, want,
            "{backend}: wave u64 sum({:#x}, {:#x}) = {got:#x}, want {want:#x}",
            inp[0], inp[1]
        );
    });
}

#[test]
fn whole_wave_f16_sum_matches_rdna2() {
    let mut body = Vec::new();
    // Per-lane f16 input in low 16 bits of v6.
    body.push(vop1(0x001, 6, sgpr(0)));
    body.push(s_or_saveexec_b32(12, 0xC1));
    body.extend_from_slice(&vop3(0x101, 2, 0x80, vgpr(6), sgpr(12))); // v2 = mask ? v6 : 0
    for sel in [14570689u32, 9658386, 2340] {
        body.extend_from_slice(&v_add_f16_dpp8(2, 2, 2, sel));
    }
    body.extend_from_slice(&v_add_f16_row_mirror(2, 2, 2));
    body.extend_from_slice(&vop3(0x378, 3, vgpr(2), 0x80, 0x80)); // v_permlanex16_b32
    body.extend_from_slice(&vop3(0x132, 2, vgpr(3), vgpr(2), 0)); // v_add_f16_e64
    body.extend_from_slice(&vop3(0x360, 14, vgpr(2), 0x80, 0)); // v_readlane_b32 s14, v2, 0
    body.push(s_mov_b32(126, 12));
    body.push(vop1(0x001, 0, sgpr(14)));
    body.push(vop1(0x001, 1, 0x80));

    let shader = build_wave4_cs(&body);
    let cases: &[([u32; 4], u32)] = &[
        // 4 * 1.5 (0x3E00) = 6.0 (0x4600)
        ([0x3E00, 0, 0, 0], 0x4600),
        // 4 * -1.0 (0xBC00) = -4.0 (0xC400)
        ([0xBC00, 0, 0, 0], 0xC400),
    ];
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases2(&shader, &inputs, |backend, i, inp, [lo, _]| {
        let want = cases[i].1;
        let got = lo & 0xFFFF;
        assert_eq!(
            got, want,
            "{backend}: wave f16 sum({:#06x}) = {got:#06x}, want {want:#06x}",
            inp[0]
        );
    });
}

/// Builds and validates a 32-thread Wave32 compute shader that stores `v2` at
/// `v0 * 4` in a raw UAV at heap index 0 (descriptor table at `s0`).
fn build_wave32_uav_cs(body: &[u32]) -> (HostShader, Vec<usize>) {
    let mut words = vec![
        s_mov_b32(1, 0x80), // s1 = 0
        0xF408_0100,
        0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
    ];
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0xE070_1000,
        0x8001_0203, // buffer_store_dword v2, v3, s[4:7], 0 offen
        S_ENDPGM,
    ]);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1, // 1 user SGPR: s0
            threads: [32, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        per_lane_only: false,
        console_cf: false,
        target: super::Target::ANY,
        linked_cols: None,
        crumbs: None,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");

    let shader = HostShader {
        stride_table: false,
        bvh_window: lowered.bvh_window,
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
    };

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        let ours = copy[4..20].to_vec();
        v.validate(&mut copy).expect("DXIL validation failed");
        assert_eq!(copy[4..20], ours[..], "container hash mismatch");
    }

    (shader, lowered.ballot_ir_blocks)
}

fn supports_wave32(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: `opts` points to live `D3D12_FEATURE_DATA_D3D12_OPTIONS1` storage.
    let ok = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut opts).cast(),
                size_of_val(&opts) as u32,
            )
            .is_ok()
    };
    ok && opts.WaveOps.as_bool() && opts.WaveLaneCountMin <= 32 && opts.WaveLaneCountMax >= 32
}

fn run_wave32_uav(shader: &HostShader) -> Vec<(&'static str, Vec<u32>)> {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut results = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        if !supports_wave32(&host.device) {
            eprintln!("{label}: WaveSize(32) not supported; skipped");
            continue;
        }
        let (root, pso) = host
            .compute_pipeline(shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            assert_eq!(u.root, RootType::Table, "{u:?}");
            ud[u.index as usize] = 0;
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(32)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        results.push((label, out[0].clone()));
    }
    results
}

#[test]
fn issue_1498_wave32_divergent_loop_mask_counts_all_32_lanes() {
    // Exact #1498 Wave32 32-thread divergent-loop repro:
    // 4A020081 BE8A0380 4E020281 7D840280 880A0A6A 8A7E0A7E BF89FFFB 887E0A7E BE890F0A 7E040209
    let body = [
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0x4E02_0281, // loop: v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
        0x880A_0A6A, // s_or_b32 s10, vcc_lo, s10
        0x8A7E_0A7E, // s_andn2_b32 exec_lo, exec_lo, s10
        0xBF89_FFFB, // s_cbranch_execnz loop
        0x887E_0A7E, // s_or_b32 exec_lo, exec_lo, s10
        0xBE89_0F0A, // s_bcnt1_i32_b32 s9, s10
        0x7E04_0209, // v_mov_b32 v2, s9
    ];
    let (shader, ballot_ir_blocks) = build_wave32_uav_cs(&body);
    assert_eq!(ballot_ir_blocks, vec![2]);
    for (backend, got) in run_wave32_uav(&shader) {
        assert_eq!(
            got,
            vec![32u32; 32],
            "{backend}: #1498 wave32 must output 32 in every lane"
        );
    }
}

#[test]
fn partial_bit_divergent_loop_mask_counts_exact_subset() {
    // Case 1: Only lanes < 16 set their bit in s12 inside the divergent loop
    // while all 32 lanes exit on iteration v0 + 1 and reconverge -> 16.
    let lt16_body = [
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE8C_0380, // s_mov_b32 s12, 0
        0x7D88_0090, // loop: v_cmp_gt_u32 vcc_lo, 16, v0 (v0 < 16)
        0x880C_0C6A, // s_or_b32 s12, vcc_lo, s12
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
        0x880A_0A6A, // s_or_b32 s10, vcc_lo, s10
        0x8A7E_0A7E, // s_andn2_b32 exec_lo, exec_lo, s10
        0xBF89_FFF9, // s_cbranch_execnz loop
        0x887E_0A7E, // s_or_b32 exec_lo, exec_lo, s10
        0xBE89_0F0C, // s_bcnt1_i32_b32 s9, s12
        0x7E04_0209, // v_mov_b32 v2, s9
    ];
    let (lt16_shader, lt16_ballots) = build_wave32_uav_cs(&lt16_body);
    assert_eq!(lt16_ballots, vec![2]);
    for (backend, got) in run_wave32_uav(&lt16_shader) {
        assert_eq!(
            got,
            vec![16u32; 32],
            "{backend}: partial <16 divergent-loop mask"
        );
    }

    // Case 2: Lanes 1..31 set their bit in s12 on an EARLIER iteration (v1 == 2),
    // then run one more iteration where v1 == 1 (vcc_lo == 0) before exiting,
    // while lane 0 exits on iteration 0 without ever hitting v1 == 2 -> 31.
    // Proves per-lane i1 loop phi preserves bits set on earlier iterations!
    let earlier_iter_body = [
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE8C_0380, // s_mov_b32 s12, 0
        0x7D84_0282, // loop: v_cmp_eq_u32 vcc_lo, 2, v1
        0x880C_0C6A, // s_or_b32 s12, vcc_lo, s12
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
        0x880A_0A6A, // s_or_b32 s10, vcc_lo, s10
        0x8A7E_0A7E, // s_andn2_b32 exec_lo, exec_lo, s10
        0xBF89_FFF9, // s_cbranch_execnz loop
        0x887E_0A7E, // s_or_b32 exec_lo, exec_lo, s10
        0xBE89_0F0C, // s_bcnt1_i32_b32 s9, s12
        0x7E04_0209, // v_mov_b32 v2, s9
    ];
    let (earlier_shader, earlier_ballots) = build_wave32_uav_cs(&earlier_iter_body);
    assert_eq!(earlier_ballots, vec![2]);
    for (backend, got) in run_wave32_uav(&earlier_shader) {
        assert_eq!(
            got,
            vec![31u32; 32],
            "{backend}: loop-carried partial mask set before exit iteration"
        );
    }
}

#[test]
fn cvt_f32_f64_matches_rdna2() {
    // v_cvt_f32_f64 v0, v[1:2] (VOP1 opcode 0x00f)
    let shader = build_valu_cs(&[vop1(0x00f, 0, vgpr(1))]);

    let cases: &[(f64, f32)] = &[
        (0.0, 0.0),
        (-0.0, -0.0),
        (1.0, 1.0),
        (-1.0, -1.0),
        (std::f64::consts::PI, std::f32::consts::PI),
        (65536.5, 65536.5),
        (1.0e-30, (1.0e-30f64) as f32),
        (1.0e38, 1.0e38),
    ];

    let inputs: Vec<[u32; 4]> = cases
        .iter()
        .map(|&(d, _)| {
            let bits = d.to_bits();
            [bits as u32, (bits >> 32) as u32, 0, 0]
        })
        .collect();

    run_cases(&shader, &inputs, |backend, i, _, got| {
        let want = cases[i].1.to_bits();
        assert_eq!(
            got,
            want,
            "{}: v_cvt_f32_f64({}) = {:#010x} ({}), want {:#010x} ({})",
            backend,
            cases[i].0,
            got,
            f32::from_bits(got),
            want,
            cases[i].1,
        );
    });
}

#[test]
fn cvt_f32_f64_decodes_double_inline_constants() {
    let values = [
        0.5,
        -0.5,
        1.0,
        -1.0,
        2.0,
        -2.0,
        4.0,
        -4.0,
        f64::from_bits(0x3fc4_5f30_6dc9_c882) as f32,
    ];
    for (code, value) in (240..=248).zip(values) {
        let shader = build_valu_cs(&[vop1(0x00f, 0, code)]);
        run_cases(&shader, &[[0; 4]], |backend, _, _, got| {
            assert_eq!(
                got,
                value.to_bits(),
                "{backend}: FP64 inline constant {code} should convert to {value}"
            );
        });
    }
    // Integer inline 1 is a bit pattern, a tiny positive double.
    let integer_one = build_valu_cs(&[vop1(0x00f, 0, 129)]);
    run_cases(&integer_one, &[[0; 4]], |backend, _, _, got| {
        assert_eq!(got, 0, "{backend}: integer inline bits");
    });
}

#[test]
fn cvt_f32_f64_uses_literal_as_the_high_word() {
    for (high, value) in [
        (0x4008_0000, 3.0f32),
        (0xc00c_0000, -3.5),
        (0x8000_0000, -0.0),
    ] {
        let shader = build_valu_cs(&[vop1(0x00f, 0, 255), high]);
        run_cases(&shader, &[[0; 4]], |backend, _, _, got| {
            assert_eq!(
                got,
                value.to_bits(),
                "{backend}: FP64 literal {high:#010x} in the high dword"
            );
        });
    }
}

#[test]
fn cvt_f32_f64_applies_e64_source_and_output_modifiers() {
    const ABS: u32 = 1 << 8;
    const NEG: u32 = 1 << 29;
    const CLAMP: u32 = 1 << 15;
    const MUL_2: u32 = 1 << 27;
    for (input, abs_clamp, neg_omod, expected) in [
        (-1.25f64, ABS, 0, 1.25f32),
        (-1.25, 0, NEG, 1.25),
        (-1.25, ABS, NEG, -1.25),
        (-0.75, ABS | CLAMP, MUL_2, 1.0),
    ] {
        let mut words = vop3(0x18f, 0, vgpr(1), 0, 0);
        words[0] |= abs_clamp;
        words[1] |= neg_omod;
        let shader = build_valu_cs(&words);
        let bits = input.to_bits();
        run_cases(
            &shader,
            &[[bits as u32, (bits >> 32) as u32, 0, 0]],
            |backend, _, _, got| {
                assert_eq!(
                    got,
                    expected.to_bits(),
                    "{backend}: {words:08x?} input {input}"
                );
            },
        );
    }
}

/// The low and high dwords of a double.
fn dwords(x: f64) -> [u32; 2] {
    let bits = x.to_bits();
    [bits as u32, (bits >> 32) as u32]
}

/// `body` runs on each 4-dword input and leaves a double in `v[6:7]`; `check`
/// gets the double's bits for each backend and input.
fn run_f64_raw(body: &[u32], inputs: &[[u32; 4]], mut check: impl FnMut(&str, usize, u64)) {
    use std::collections::HashMap;
    let with = |word: u32| build_valu_cs(&[body, &[word]].concat());
    let (low, high) = (with(vop1(0x001, 0, vgpr(6))), with(vop1(0x001, 0, vgpr(7))));
    let mut lows = HashMap::new();
    run_cases(&low, inputs, |backend, i, _, got| {
        lows.insert((backend.to_string(), i), got);
    });
    run_cases(&high, inputs, |backend, i, _, got| {
        let lo = lows[&(backend.to_string(), i)];
        check(backend, i, u64::from(got) << 32 | u64::from(lo));
    });
}

/// [`run_f64_raw`] with each input two doubles, in `v[1:2]` and `v[3:4]`.
fn run_f64(body: &[u32], cases: &[[f64; 2]], check: impl FnMut(&str, usize, u64)) {
    run_f64_raw(body, &double_inputs(cases), check);
}

fn double_inputs(cases: &[[f64; 2]]) -> Vec<[u32; 4]> {
    cases
        .iter()
        .map(|&[a, b]| {
            let (a, b) = (dwords(a), dwords(b));
            [a[0], a[1], b[0], b[1]]
        })
        .collect()
}

/// Equal doubles, any NaN equal to any other.
fn same_f64(got: u64, want: f64) -> bool {
    let got = f64::from_bits(got);
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

const F64_CASES: &[[f64; 2]] = &[
    [1.5, 2.25],
    [-3.0, 0.1],
    [0.1, 0.2],
    [1e300, 1e300],
    [1e-200, 1e-200],
    [-0.0, 0.0],
    [0.0, 0.0],
    [-0.0, -0.0],
    [f64::NAN, 1.0],
    [1.0, f64::NAN],
    [f64::INFINITY, f64::NEG_INFINITY],
    [f64::MAX, -f64::MAX],
];

#[test]
fn f64_add_mul_and_fma_are_ieee() {
    // v_add_f64 v[6:7], v[1:2], v[3:4] (VOP3 0x164), v_mul_f64 (0x165) and
    // v_fma_f64 v[6:7], v[1:2], v[3:4], 1.0 (0x14c; inline constant 242).
    type Op = (&'static str, [u32; 2], fn(f64, f64) -> f64);
    let ops: [Op; 3] = [
        ("v_add_f64", vop3(0x164, 6, vgpr(1), vgpr(3), 0), |a, b| {
            a + b
        }),
        ("v_mul_f64", vop3(0x165, 6, vgpr(1), vgpr(3), 0), |a, b| {
            a * b
        }),
        (
            "v_fma_f64",
            vop3(0x14c, 6, vgpr(1), vgpr(3), 242),
            |a, b| a.mul_add(b, 1.0),
        ),
    ];
    for (name, words, reference) in ops {
        run_f64(&words, F64_CASES, |backend, i, got| {
            let [a, b] = F64_CASES[i];
            let want = reference(a, b);
            assert!(
                same_f64(got, want),
                "{backend}: {name}({a}, {b}) = {} ({got:#018x}), want {want}",
                f64::from_bits(got),
            );
        });
    }
}

#[test]
fn f64_max_and_min_order_zeros_and_skip_nan() {
    // v_min_f64 (VOP3 0x166) and v_max_f64 (0x167) v[6:7], v[1:2], v[3:4].
    let ordered = |a: f64, b: f64, max: bool| {
        if a.is_nan() {
            return b;
        }
        if b.is_nan() {
            return a;
        }
        if a == 0.0 && b == 0.0 {
            // -0 below +0.
            let negative = if max {
                a.is_sign_negative() && b.is_sign_negative()
            } else {
                a.is_sign_negative() || b.is_sign_negative()
            };
            return if negative { -0.0 } else { 0.0 };
        }
        if max { a.max(b) } else { a.min(b) }
    };
    for (name, op, max) in [("v_min_f64", 0x166, false), ("v_max_f64", 0x167, true)] {
        let words = vop3(op, 6, vgpr(1), vgpr(3), 0);
        run_f64(&words, F64_CASES, |backend, i, got| {
            let [a, b] = F64_CASES[i];
            let want = ordered(a, b, max);
            assert!(
                same_f64(got, want),
                "{backend}: {name}({a}, {b}) = {} ({got:#018x}), want {want}",
                f64::from_bits(got),
            );
        });
    }
}

#[test]
fn f64_sources_apply_abs_and_neg() {
    // v_add_f64 v[6:7], v[1:2], v[3:4] with abs (bits 8, 9) and neg (bits
    // 61, 62) per source, abs first.
    const ABS: [u32; 2] = [1 << 8, 1 << 9];
    const NEG: [u32; 2] = [1 << 29, 1 << 30];
    let cases = [[-2.5, 4.0], [3.0, -1.0], [-0.0, 0.0]];
    for (abs, neg) in [(0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (3, 3), (1, 2)] {
        let mut words = vop3(0x164, 6, vgpr(1), vgpr(3), 0);
        let modify = |x: f64, k: usize| {
            let x = if abs >> k & 1 != 0 { x.abs() } else { x };
            if neg >> k & 1 != 0 { -x } else { x }
        };
        for k in 0..2 {
            if abs >> k & 1 != 0 {
                words[0] |= ABS[k];
            }
            if neg >> k & 1 != 0 {
                words[1] |= NEG[k];
            }
        }
        run_f64(&words, &cases, |backend, i, got| {
            let [a, b] = cases[i];
            let want = modify(a, 0) + modify(b, 1);
            assert!(
                same_f64(got, want),
                "{backend}: abs {abs:#b} neg {neg:#b} ({a}, {b}) = {} want {want}",
                f64::from_bits(got),
            );
        });
    }
}

#[test]
fn f64_arithmetic_reads_sgpr_pairs() {
    // v_add_f64 v[6:7], s[0:1], s[2:3]: the root constants.
    let words = vop3(0x164, 6, sgpr(0), sgpr(2), 0);
    run_f64(&words, F64_CASES, |backend, i, got| {
        let [a, b] = F64_CASES[i];
        assert!(
            same_f64(got, a + b),
            "{backend}: ({a}, {b}) = {}",
            f64::from_bits(got),
        );
    });
}

#[test]
fn v_cmp_f64_matches_ieee() {
    // v_cmp_<op>_f64 s20, v[1:2], v[3:4] (VOPC 0x020-0x02f in VOP3);
    // v_cndmask_b32_e64 v0, 0, 1, s20 (VOP3 0x101)
    type Op = (&'static str, u16, fn(f64, f64) -> bool);
    fn unordered(a: f64, b: f64) -> bool {
        a.is_nan() || b.is_nan()
    }
    let ops: [Op; 16] = [
        ("f", 0x020, |_, _| false),
        ("lt", 0x021, |a, b| a < b),
        ("eq", 0x022, |a, b| a == b),
        ("le", 0x023, |a, b| a <= b),
        ("gt", 0x024, |a, b| a > b),
        ("lg", 0x025, |a, b| !unordered(a, b) && a != b),
        ("ge", 0x026, |a, b| a >= b),
        ("o", 0x027, |a, b| !unordered(a, b)),
        ("u", 0x028, unordered),
        // "Not" forms are true for a NaN.
        ("nge", 0x029, |a, b| unordered(a, b) || a < b),
        ("nlg", 0x02a, |a, b| unordered(a, b) || a == b),
        ("ngt", 0x02b, |a, b| unordered(a, b) || a <= b),
        ("nle", 0x02c, |a, b| unordered(a, b) || a > b),
        ("neq", 0x02d, |a, b| unordered(a, b) || a != b),
        ("nlt", 0x02e, |a, b| unordered(a, b) || a >= b),
        ("tru", 0x02f, |_, _| true),
    ];
    let inputs = double_inputs(F64_CASES);
    for (name, op, reference) in ops {
        let mut body = vop3(op, 20, vgpr(1), vgpr(3), 0x80).to_vec();
        body.extend_from_slice(&vop3(0x101, 0, 0x80, 0x81, sgpr(20)));
        let shader = build_valu_cs(&body);
        run_cases(&shader, &inputs, |backend, i, _, got| {
            let [a, b] = F64_CASES[i];
            let want = u32::from(reference(a, b));
            assert_eq!(got, want, "{backend}: v_cmp_{name}_f64({a}, {b})");
        });
    }
}

#[test]
fn f64_conversions_match_rdna2() {
    // v_cvt_f64_i32 v[6:7], v1 (VOP1 0x004) and v_cvt_f64_u32 (0x016).
    let ints = [0u32, 1, 5, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFB, u32::MAX];
    let inputs: Vec<[u32; 4]> = ints.iter().map(|&x| [x, 0, 0, 0]).collect();
    run_f64_raw(&[vop1(0x004, 6, vgpr(1))], &inputs, |backend, i, got| {
        let want = f64::from(ints[i] as i32);
        assert_eq!(
            got,
            want.to_bits(),
            "{backend}: v_cvt_f64_i32({:#x})",
            ints[i]
        );
    });
    run_f64_raw(&[vop1(0x016, 6, vgpr(1))], &inputs, |backend, i, got| {
        let want = f64::from(ints[i]);
        assert_eq!(
            got,
            want.to_bits(),
            "{backend}: v_cvt_f64_u32({:#x})",
            ints[i]
        );
    });

    // v_cvt_f64_f32 v[6:7], v1 (VOP1 0x010).
    let floats = [
        1.5f32,
        -0.0,
        0.1,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE,
    ];
    let inputs: Vec<[u32; 4]> = floats.iter().map(|x| [x.to_bits(), 0, 0, 0]).collect();
    run_f64_raw(&[vop1(0x010, 6, vgpr(1))], &inputs, |backend, i, got| {
        let want = f64::from(floats[i]);
        assert!(
            same_f64(got, want),
            "{backend}: v_cvt_f64_f32({})",
            floats[i]
        );
    });

    // v_cvt_i32_f64 v0, v[1:2] (VOP1 0x003) and v_cvt_u32_f64 (0x015)
    // saturate and turn NaN into 0.
    let doubles = [
        0.0,
        1.9,
        -1.9,
        2.5,
        3e9,
        -3e9,
        5e9,
        4e9,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let inputs: Vec<[u32; 4]> = doubles
        .iter()
        .map(|&x| {
            let d = dwords(x);
            [d[0], d[1], 0, 0]
        })
        .collect();
    let to_i32 = build_valu_cs(&[vop1(0x003, 0, vgpr(1))]);
    run_cases(&to_i32, &inputs, |backend, i, _, got| {
        let want = doubles[i] as i32 as u32;
        assert_eq!(got, want, "{backend}: v_cvt_i32_f64({})", doubles[i]);
    });
    let to_u32 = build_valu_cs(&[vop1(0x015, 0, vgpr(1))]);
    run_cases(&to_u32, &inputs, |backend, i, _, got| {
        let want = doubles[i] as u32;
        assert_eq!(got, want, "{backend}: v_cvt_u32_f64({})", doubles[i]);
    });
}

#[test]
fn whole_wave_f64_sum_and_cvt_f32_f64() {
    let s_or_saveexec_b32 =
        |sdst: u8, src0: u8| 0xBE80_0000 | (sdst as u32) << 16 | 0x3D << 8 | src0 as u32;
    let v_mov_dpp8 = |vdst: u8, vsrc: u8, sel: u32| [vop1(0x001, vdst, 0xE9), vsrc as u32 | (sel << 8)];
    let v_mov_row_mirror = |vdst: u8, vsrc: u8| {
        [
            vop1(0x001, vdst, 0xFA),
            vsrc as u32 | (0x140 << 8) | (1 << 19) | (0xF << 24) | (0xF << 28),
        ]
    };

    let mut words = Vec::new();
    words.push(s_mov_b32(5, 0x80));
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    // Per-lane f64 input in v[6:7] = (s0, s1).
    words.push(vop1(0x001, 6, sgpr(0)));
    words.push(vop1(0x001, 7, sgpr(1)));
    // Whole-wave f64 sum over Wave32 with s_mov_b32 copy before EXEC restore.
    words.push(s_or_saveexec_b32(12, 0xC1));
    words.extend_from_slice(&vop3(0x101, 2, 0x80, vgpr(6), sgpr(12)));
    words.extend_from_slice(&vop3(0x101, 3, 0x80, vgpr(7), sgpr(12)));
    for sel in [14570689u32, 9658386, 2340] {
        words.extend_from_slice(&v_mov_dpp8(4, 2, sel));
        words.extend_from_slice(&v_mov_dpp8(5, 3, sel));
        words.extend_from_slice(&vop3(0x164, 2, vgpr(4), vgpr(2), 0)); // v_add_f64
    }
    words.extend_from_slice(&v_mov_row_mirror(4, 2));
    words.extend_from_slice(&v_mov_row_mirror(5, 3));
    words.extend_from_slice(&vop3(0x164, 2, vgpr(4), vgpr(2), 0));
    words.extend_from_slice(&vop3(0x378, 4, vgpr(2), 0x80, 0x80)); // v_permlanex16_b32
    words.extend_from_slice(&vop3(0x378, 5, vgpr(3), 0x80, 0x80));
    words.extend_from_slice(&vop3(0x164, 2, vgpr(4), vgpr(2), 0));
    words.extend_from_slice(&vop3(0x360, 14, vgpr(2), 0x80, 0)); // v_readlane_b32 s14, v2, 0
    words.extend_from_slice(&vop3(0x360, 15, vgpr(3), 0x80, 0)); // v_readlane_b32 s15, v3, 0
    words.push(s_mov_b32(16, 14));
    words.push(s_mov_b32(17, 15));
    words.push(s_mov_b32(126, 12)); // restore exec_lo
    words.push(vop1(0x00f, 0, sgpr(16))); // v_cvt_f32_f64 v0, s[16:17]
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 12,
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
            rsrc2: 5 << 1,
            threads: [4, 1, 1],
        }),
        code,
    };

    let shader = try_lower_compute(&native).expect("lower");

    let cases: &[(f64, f32)] = &[(1.25, 5.0), (-0.75, -3.0)];
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            continue;
        };
        let (root, pso) = match host.compute_pipeline(&shader) {
            Ok(p) => p,
            // WARP does not support fixed WaveSize(32) on SM 6.6.
            Err(e) if warp => {
                eprintln!("{label}: compute_pipeline skipped ({e})");
                continue;
            }
            Err(e) => panic!("{label}: compute_pipeline failed: {e}"),
        };
        for &(x, want) in cases {
            let b = x.to_bits();
            let inputs = [b as u32, (b >> 32) as u32, 0, 0];
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => inputs[u.dword as usize],
                    (RootType::Table, 1) => 0,
                    other => panic!("unexpected user data {other:?}"),
                };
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
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            assert_eq!(
                out[0][0],
                want.to_bits(),
                "{label}: wave f64 sum({x}) = {:#010x}, want {:#010x}",
                out[0][0],
                want.to_bits(),
            );
        }
    }
}
