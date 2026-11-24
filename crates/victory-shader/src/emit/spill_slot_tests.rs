//! SGPR spill slots in a pixel program, run on the GPU.
//!
//! The console compiler spills scalars with `v_writelane_b32` into
//! constant lanes of a VGPR and restores them with `v_readlane_b32` of the
//! same lane. Outside compute the host's lanes are not the console's (a
//! wave64 program's lane 33 does not exist on a 32-lane host, and pixel
//! lanes are whatever pixels the host packs), so the restore reads the
//! scalar that was spilled, not a lane. The program below spills 0.25 to
//! lane 0 and 0.75 to lane 33, writes lane 2 on one side of a branch (a
//! phi of the slot whose arguments agree on lanes 0 and 33), clobbers the
//! scalars and restores them; it also spills EXEC to lanes 4 and 5, turns
//! every lane off and takes EXEC back from the slot (a saved mask behind
//! the same phi) before it exports: every pixel is (0.25, 0.75, 0.25, 0.75).
//! Run on every hardware adapter and WARP.

use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::host::{Draw, Host};
use super::shader::Shader;
use super::{Container, FourCC, HostShader};
use crate::native::{HwStage, NativeProgram, StageIo};

/// The pixel program; `per_lane` exports the slot VGPR itself as well.
fn program(per_lane: bool) -> NativeProgram {
    let mut words = vec![
        0xBE84_03FFu32,
        0x3E80_0000, // s_mov_b32 s4, 0.25
        0xBE85_03FF,
        0x3F40_0000, // s_mov_b32 s5, 0.75
        0xD761_0001,
        0x0001_0004, // v_writelane_b32 v1, s4, 0
        0xD761_0001,
        0x0001_4205, // v_writelane_b32 v1, s5, 33
    ];
    // The per-lane variant leaves EXEC alone, so it stops at the slot.
    let exec = !per_lane;
    if exec {
        words.extend([
            0xD761_0001,
            0x0001_087E, // v_writelane_b32 v1, exec_lo, 4
            0xD761_0001,
            0x0001_0A7F, // v_writelane_b32 v1, exec_hi, 5
        ]);
    }
    words.extend([
        0xBE88_0381, // s_mov_b32 s8, 1
        0xBF06_8108, // s_cmp_eq_u32 s8, 1
        0xBF85_0002, // s_cbranch_scc1 +2
        0xD761_0001,
        0x0001_0408, // v_writelane_b32 v1, s8, 2
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xD760_0006,
        0x0001_0101, // v_readlane_b32 s6, v1, 0
        0xD760_0007,
        0x0001_4301, // v_readlane_b32 s7, v1, 33
        0x7E04_0206, // v_mov_b32 v2, s6
        0x7E06_0207, // v_mov_b32 v3, s7
    ]);
    if exec {
        words.extend([
            0x7C28_0480, // v_cmpx_gt_f32 exec, 0, v2 (no lane)
            0x7E04_02F6, // v_mov_b32 v2, 4.0 (no lane runs it)
            0xD760_000A,
            0x0001_0901, // v_readlane_b32 s10, v1, 4
            0xD760_000B,
            0x0001_0B01, // v_readlane_b32 s11, v1, 5
            0xBEFE_040A, // s_mov_b64 exec, s[10:11] (EXEC as saved)
        ]);
    }
    if per_lane {
        words.extend([
            0xF800_180F,
            0x0103_0102, // exp mrt0 v2, v1, v3, v1 done vm
        ]);
    } else {
        words.extend([
            0xF800_180F,
            0x0302_0302, // exp mrt0 v2, v3, v2, v3 done vm
        ]);
    }
    words.push(0xBF81_0000); // s_endpgm
    NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 1 << 1,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn element(name: &str, kind: u8, usage: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage,
        half: false,
    }
}

fn emit(native: &NativeProgram) -> Result<HostShader, crate::ShaderError> {
    let osg1 = super::container::signature(&[element("SV_Target", 16, 15)], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = crate::io::raise(&p, native).unwrap();
    super::emit(&c, native, &p, &st, &io, &res, super::Target::ANY)
}

/// A vertex shader passing its POSITION through.
fn passthrough_vs() -> HostShader {
    let mut s = Shader::new(false);
    let mut input = element("POSITION", 0, 15);
    input.interp = 0;
    let mut output = element("SV_Position", 3, 0);
    output.interp = 4;
    s.inputs.push(input);
    s.outputs.push(output);
    let b = s.entry;
    for col in 0..4u8 {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
        let x = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), x];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.m.terminate(b, Term::Ret);
    HostShader {
        stage: HwStage::Vs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        stride_table: false,
        bvh_window: false,
    }
}

#[test]
fn spill_slots_restore_their_scalars_in_pixel_programs() {
    let ps = emit(&program(false)).unwrap();
    let vs = passthrough_vs();
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        for s in [&vs, &ps] {
            v.validate(&mut s.dxil.clone()).unwrap();
        }
    }
    let vertices = [
        -1.0f32, -1.0, 0.5, 1.0, //
        -1.0, 3.0, 0.5, 1.0, //
        3.0, -1.0, 0.5, 1.0,
    ];
    let mut hosts: Vec<(String, Host)> = super::host::adapters()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|name| Host::on(&name).ok().map(|h| (name, h)))
        .collect();
    if let Ok(warp) = Host::new(true) {
        hosts.push(("WARP".into(), warp));
    }
    if hosts.is_empty() {
        eprintln!("no SM 6.6 device; skipped");
        return;
    }
    for (name, host) in &hosts {
        let (root, pso) = host.pipeline(&vs, &ps).unwrap();
        let texels = host
            .draw(
                &root,
                &pso,
                &Draw {
                    roots: vec![],
                    textures: &[],
                    samplers: &[],
                    vertices: &vertices,
                    stride: 16,
                    size: (16, 16),
                    mesh_groups: 0,
                },
            )
            .unwrap();
        let wrong: Vec<_> = texels
            .iter()
            .enumerate()
            .filter(|(_, t)| **t != [0.25, 0.75, 0.25, 0.75])
            .take(4)
            .collect();
        assert!(wrong.is_empty(), "{name}: {wrong:?}");
        eprintln!("{name}: {} pixels right", texels.len());
    }
}

/// The slot VGPR read per lane has no host value: the program refuses
/// rather than export what the console's lanes would hold (the spill-slot
/// retry stops there; the reason given is the first attempt's).
#[test]
fn a_spill_slot_read_per_lane_refuses_in_pixel_programs() {
    match emit(&program(true)) {
        Err(crate::ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a cross-lane operation outside compute");
        }
        other => panic!("{:?}", other.map(|s| s.dxil.len())),
    }
    let p = crate::ir::build(&program(true).patched_code(), true, 4).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let res = crate::resource::track(&p, &[], HwStage::Ps, Some(&st)).unwrap();
    let io = crate::io::raise(&p, &program(true)).unwrap();
    let osg1 = super::container::signature(&[element("SV_Target", 16, 15)], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let r = super::lower::with_spill_slots(|| {
        super::emit(&c, &program(true), &p, &st, &io, &res, super::Target::ANY)
    });
    match r {
        Err(crate::ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a VGPR spill slot read per lane");
        }
        other => panic!("{:?}", other.map(|s| s.dxil.len())),
    }
}
