//! A primitive-ordered pixel program, run on the GPU.
//!
//! With `DB_SHADER_CONTROL.PRIMITIVE_ORDERED_PIXEL_SHADER` (bit 16, the console's form of
//! rasterizer-ordered views) the hardware passes a collision wave id in the SGPR after the
//! primitive mask: bit 31 says the wave overlaps pixels of an earlier primitive's wave, bits
//! 16-25 name the newest such wave and bits 0-9 the wave itself. The program then sleeps
//! until `src_pops_exiting_wave_id` says that wave has left, and only then touches its UAVs.
//!
//! The host orders overlapping pixels through rasterizer-ordered views instead, so the id
//! reads as "no collision" and no lane enters the wait. The program below is that wait as
//! the console compiler emits it (no user data: the primitive mask is s0, the id s1),
//! followed by a colour export: every pixel is (0.5, 1, 0.5, 1). Without the control bit
//! the same code reads a hardware SGPR nothing describes, and refuses.

use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::host::{Draw, Host};
use super::shader::Shader;
use super::{Container, FourCC, HostShader};
use crate::native::{HwStage, NativeProgram, StageIo};

fn program(db_shader_control: u32) -> NativeProgram {
    let words = [
        0x9382_FF01u32,
        0x000A_0000, // s_bfe_u32 s2, s1, 0x000a0000 (this wave)
        0x9385_FF01,
        0x000A_0010, // s_bfe_u32 s5, s1, 0x000a0010 (the newest overlapped wave)
        0xBE84_0702, // s_not_b32 s4, s2
        0x9006_9F01, // s_lshr_b32 s6, s1, 31 (a collision)
        0x8105_0405, // s_add_i32 s5, s5, s4
        0xBF06_8006, // s_cmp_eq_u32 s6, 0
        0x8588_807E, // s_cselect_b64 s[8:9], exec, 0
        0x8107_04EF, // s_add_i32 s7, src_pops_exiting_wave_id, s4
        0xBF08_0507, // s_cmp_gt_u32 s7, s5
        0x858A_807E, // s_cselect_b64 s[10:11], exec, 0
        0x8888_0A08, // s_or_b64 s[8:9], s[8:9], s[10:11]
        0x87EA_087E, // s_and_b64 vcc, exec, s[8:9]
        0xBF87_0004, // s_cbranch_vccnz past the wait
        0xBF8E_FFFF, // wait: s_sleep 0xffff
        0x8107_04EF, // s_add_i32 s7, src_pops_exiting_wave_id, s4
        0xBF0A_0705, // s_cmp_lt_u32 s5, s7
        0xBF84_FFFC, // s_cbranch_scc0 wait
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0x7E06_02F2, // v_mov_b32 v3, 1.0
        0xF800_180F,
        0x0302_0302, // exp mrt0 v2, v3, v2, v3 done vm
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 1 << 1,
            db_shader_control,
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
    super::emit(&c, native, &p, &st, &io, &res)
}

/// A vertex shader passing its POSITION through.
fn passthrough_vs() -> HostShader {
    let mut s = Shader::new(false);
    let input = element("POSITION", 0, 15);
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
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
    }
}

#[test]
fn a_primitive_ordered_pixel_program_skips_its_wait() {
    let ps = emit(&program(1 << 16)).unwrap();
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
    let hosts: Vec<(&str, Host)> = [("hardware", false), ("WARP", true)]
        .into_iter()
        .filter_map(|(name, warp)| Host::new(warp).ok().map(|h| (name, h)))
        .collect();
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
            .filter(|(_, t)| **t != [0.5, 1.0, 0.5, 1.0])
            .take(4)
            .collect();
        assert!(wrong.is_empty(), "{name}: {wrong:?}");
        eprintln!("{name}: {} pixels right", texels.len());
    }
}

/// The same code without the control bit: s1 is then no collision id.
#[test]
fn the_collision_wave_id_needs_the_control_bit() {
    match emit(&program(0)) {
        Err(crate::ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a hardware SGPR input");
        }
        other => panic!("{:?}", other.map(|s| s.dxil.len())),
    }
}
