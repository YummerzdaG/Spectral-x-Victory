//! A pixel program's quad-local reads (`VICTORY_PIXEL_QUAD_READS`) and a helper lane's
//! first-lane read (`VICTORY_HELPER_FIRST_LANE`): lowered, validated by `dxil.dll` when
//! present, and drawn on the host GPU and on WARP.
//!
//! The drawn tests cover a 16x16 target with two triangles that share its diagonal, each
//! drawn into a cleared target of its own. Every quad the diagonal crosses then holds
//! pixels of the other triangle: helper lanes of the draw. The programs read their quad
//! neighbours' pixel coordinates (v0 = x + 0.5, v1 = y + 0.5) the ways the console compiler
//! does (a swizzle that broadcasts one lane, a DPP `quad_perm` swap with `fi` and
//! `bound_ctrl`, the four fine-derivative swizzles) and export what they read, so the right
//! answer for every pixel is known from its coordinates alone.
//!
//! WARP gives a wave read the helper lanes too, so there the old form (wave reads) draws
//! the same picture; the drawn test prints how many pixels the old form gets wrong on each
//! host and asserts the new form only. On a card whose wave reads leave helpers out, that
//! printed count is the fault.
//!
//! (The harness idea, two triangles over one diagonal with the coordinates as data, and the
//! instruction encodings are DexNom/VIctory 921d8d3b's helper-lane tests as fxceless pull
//! request 1408 carries them; the cases are ours.)

use std::collections::HashMap;

use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::host::{Draw, Host};
use super::shader::Shader;
use super::{Container, FourCC, HostShader, lower};
use crate::native::{HwStage, NativeProgram, StageIo};

const SIZE: usize = 16;
/// `s_wqm_b64 exec, exec`
const WQM: u32 = 0xBEFE_0A7E;
/// `s_mov_b64 s[0:1], exec`
const SAVE_EXEC: u32 = 0xBE80_047E;
/// `s_mov_b64 exec, s[0:1]`
const RESTORE_EXEC: u32 = 0xBEFE_0400;
/// `exp mrt0, v2, v3, v4, v5 done vm`
const EXPORT: [u32; 2] = [0xF800_180F, 0x0504_0302];
const S_ENDPGM: u32 = 0xBF81_0000;

/// The pattern byte of a quad permutation: quad lane q reads quad lane `lanes[q]`.
fn pattern(lanes: [u32; 4]) -> u32 {
    lanes[0] | lanes[1] << 2 | lanes[2] << 4 | lanes[3] << 6
}

/// `ds_swizzle_b32 v<dst>, v<src>` in quad mode.
fn swizzle(dst: u32, src: u32, lanes: [u32; 4]) -> [u32; 2] {
    [0xD8D4_0000 | 0x8000 | pattern(lanes), dst << 24 | src]
}

/// `v_mov_b32 v<dst>, v<src> quad_perm:[..] bound_ctrl:1 fi:1`, every row and bank written:
/// the one form the title's pixel programs hold.
fn quad_perm(dst: u32, src: u32, lanes: [u32; 4]) -> [u32; 2] {
    [0x7E00_02FA | dst << 17, 0xFF0C_0000 | pattern(lanes) << 8 | src]
}

/// `v_mov_b32 v<dst>, <src>` (an operand code: 242 is 1.0, 0..105 an SGPR, 256 + n a VGPR).
fn mov(dst: u32, src: u32) -> u32 {
    0x7E00_0200 | dst << 17 | src
}

/// A wave64 pixel program whose only inputs are the pixel's x in v0 and y in v1
/// (`SPI_PS_INPUT_ADDR`: POS_X_FLOAT, POS_Y_FLOAT), `body`, then v2..v5 exported.
fn program(body: &[u32]) -> NativeProgram {
    let mut words = body.to_vec();
    words.extend(EXPORT);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 1 << 8 | 1 << 9,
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

type Stages = (crate::ir::Program, crate::structure::Structured, crate::resource::Resources, crate::io::Io);

fn stages(native: &NativeProgram) -> Result<Stages, crate::ShaderError> {
    let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = crate::structure::structure(&p)?;
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = crate::io::raise(&p, native)?;
    Ok((p, st, res, io))
}

fn translate(native: &NativeProgram) -> Result<HostShader, crate::ShaderError> {
    let isg1 = super::container::signature(&[element("SV_Position", 3, 0)], true);
    let osg1 = super::container::signature(&[element("SV_Target", 16, 15)], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let (p, st, res, io) = stages(native)?;
    super::emit(&c, native, &p, &st, &io, &res)
}

/// The `dx.op` calls the lowering of `native` makes, by number.
fn calls(native: &NativeProgram) -> HashMap<u32, u32> {
    let (p, st, res, io) = stages(native).unwrap();
    let mut position = element("SV_Position", 3, 0);
    position.interp = 4;
    lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![position],
        outputs: vec![element("SV_Target", 16, 15)],
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .unwrap()
    .op_calls
}

fn validate(shader: &HostShader) {
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).unwrap();
    }
}

/// A test's choice for one of the translator's switches, taken back when it goes.
pub(super) struct Switch(&'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>);

impl Switch {
    pub(super) fn set(key: &'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>, on: bool) -> Self {
        key.set(Some(on));
        Switch(key)
    }
}

impl Drop for Switch {
    fn drop(&mut self) {
        self.0.set(None);
    }
}

/// A vertex shader passing its POSITION through.
fn passthrough_vs() -> HostShader {
    let mut s = Shader::new(false);
    let input = element("POSITION", 0, 15);
    // (written in full: the pixel programs here read it)
    let mut output = element("SV_Position", 3, 15);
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

fn hosts() -> Vec<(&'static str, Host)> {
    [("hardware", false), ("WARP", true)]
        .into_iter()
        .filter_map(|(name, warp)| Host::new(warp).ok().map(|h| (name, h)))
        .collect()
}

/// The two triangles of the square, sharing the diagonal from the top left to the bottom
/// right, each drawn into a cleared target of its own.
fn draw_halves(host: &Host, vs: &HostShader, ps: &HostShader) -> [Vec<[f32; 4]>; 2] {
    let (root, pso) = host.pipeline(vs, ps).unwrap();
    let a = [-1.0f32, -1.0, 0.5, 1.0];
    let b = [-1.0f32, 1.0, 0.5, 1.0];
    let c = [1.0f32, -1.0, 0.5, 1.0];
    let d = [1.0f32, 1.0, 0.5, 1.0];
    [[a, b, c], [b, c, d]].map(|triangle| {
        host.draw(
            &root,
            &pso,
            &Draw {
                roots: vec![],
                textures: &[],
                samplers: &[],
                vertices: triangle.as_flattened(),
                stride: 16,
                size: (SIZE as u32, SIZE as u32),
                mesh_groups: 0,
            },
        )
        .unwrap()
    })
}

/// Every pixel is drawn by exactly one of the two triangles (every program here exports a
/// channel that is never 0), and the diagonal's quads have pixels of both.
fn check_cover(name: &str, halves: &[Vec<[f32; 4]>; 2]) {
    let mut mixed = 0;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let on = |d: usize, x: usize, y: usize| halves[d][y * SIZE + x] != [0.0; 4];
            assert!(on(0, x, y) != on(1, x, y), "{name}: pixel ({x}, {y}) is not drawn once");
            let (qx, qy) = (x & !1, y & !1);
            let d = usize::from(on(1, x, y));
            if (0..4).any(|k| !on(d, qx + (k & 1), qy + (k >> 1))) {
                mixed += 1;
            }
        }
    }
    assert!(mixed >= SIZE, "{name}: only {mixed} pixels have a helper lane in their quad");
}

/// The pixels (x, y, drawn, wanted) whose colour is not `want(x, y)`.
fn wrong(halves: &[Vec<[f32; 4]>; 2], want: &dyn Fn(usize, usize) -> [f32; 4]) -> Vec<(usize, usize, [f32; 4], [f32; 4])> {
    let mut out = Vec::new();
    for y in 0..SIZE {
        for x in 0..SIZE {
            let i = y * SIZE + x;
            let drawn: [f32; 4] = std::array::from_fn(|c| halves[0][i][c] + halves[1][i][c]);
            if drawn != want(x, y) {
                out.push((x, y, drawn, want(x, y)));
            }
        }
    }
    out
}

/// What the instructions of `native` decode to, for the tests to check their own encodings.
fn listing(native: &NativeProgram) -> Vec<String> {
    crate::gfx10::decode(&native.code)
        .unwrap()
        .iter()
        .map(|i| i.text(native.wave64))
        .collect()
}

#[test]
fn quad_local_reads_of_a_pixel_program_become_quad_operations() {
    // a broadcast, a swap across x, a fine-derivative pattern, a swap across y
    let mut body = vec![WQM];
    body.extend(swizzle(2, 0, [0, 0, 0, 0]));
    body.extend(quad_perm(3, 0, [1, 0, 3, 2]));
    body.extend(swizzle(4, 1, [0, 0, 2, 2]));
    body.extend(quad_perm(5, 1, [2, 3, 0, 1]));
    let native = program(&body);
    let text = listing(&native);
    assert_eq!(text[0], "s_wqm_b64 exec, exec", "{text:?}");
    assert!(text[1].starts_with("ds_swizzle_b32 v2, v0") && text[1].contains("offset:32768"), "{text:?}");
    assert!(
        text[2].starts_with("v_mov_b32 v3, v0") && text[2].contains("quad_perm:[1,0,3,2]") && text[2].contains("bound_ctrl:1") && text[2].contains("fi:1"),
        "{text:?}"
    );
    assert!(text[3].starts_with("ds_swizzle_b32 v4, v1") && text[3].contains("offset:32928"), "{text:?}");
    assert!(text[4].starts_with("v_mov_b32 v5, v1") && text[4].contains("quad_perm:[2,3,0,1]"), "{text:?}");

    let count = |calls: &HashMap<u32, u32>, op: u32| calls.get(&op).copied().unwrap_or(0);
    // dx.op: 111 WaveGetLaneIndex, 117 WaveReadLaneAt, 122 QuadReadLaneAt, 123 QuadOp
    {
        let _off = Switch::set(&lower::TEST_PIXEL_QUAD_READS, false);
        let calls = calls(&native);
        assert_eq!((count(&calls, 117), count(&calls, 122), count(&calls, 123)), (4, 0, 0), "{calls:?}");
        validate(&translate(&native).unwrap());
    }
    {
        let _on = Switch::set(&lower::TEST_PIXEL_QUAD_READS, true);
        let calls = calls(&native);
        // no wave read; one quad read for the broadcast, two for the fine pattern's two
        // lanes, three for the pixel's own place (found once); one quad operation a swap
        assert_eq!((count(&calls, 117), count(&calls, 122), count(&calls, 123)), (0, 6, 2), "{calls:?}");
        assert_eq!(count(&calls, 111), 1, "{calls:?}");
        validate(&translate(&native).unwrap());
    }
}

#[test]
fn a_pixels_quad_reads_reach_the_helper_lanes_at_a_triangles_edge() {
    let (qx, qy) = (|x: usize| (x & !1) as f32 + 0.5, |y: usize| (y & !1) as f32 + 0.5);
    let (fx, fy) = (|x: usize| x as f32 + 0.5, |y: usize| y as f32 + 0.5);
    type Case = (&'static str, Vec<u32>, Box<dyn Fn(usize, usize) -> [f32; 4]>);
    let cases: Vec<Case> = vec![
        (
            "broadcast swizzles",
            [swizzle(2, 0, [0; 4]), swizzle(3, 0, [1; 4]), swizzle(4, 1, [2; 4]), swizzle(5, 1, [0; 4])].concat(),
            Box::new(move |x, y| [qx(x), qx(x) + 1.0, qy(y) + 1.0, qy(y)]),
        ),
        (
            "quad_perm swaps",
            [quad_perm(2, 0, [1, 0, 3, 2]), quad_perm(3, 1, [2, 3, 0, 1]), quad_perm(4, 0, [3, 2, 1, 0]), quad_perm(5, 1, [3, 2, 1, 0])].concat(),
            Box::new(move |x, y| [fx(x ^ 1), fy(y ^ 1), fx(x ^ 1), fy(y ^ 1)]),
        ),
        (
            "fine-derivative swizzles across the pattern",
            [swizzle(2, 0, [0, 0, 2, 2]), swizzle(3, 0, [1, 1, 3, 3]), swizzle(4, 1, [0, 1, 0, 1]), swizzle(5, 1, [2, 3, 2, 3])].concat(),
            Box::new(move |x, y| [qx(x), qx(x) + 1.0, qy(y), qy(y) + 1.0]),
        ),
        (
            "fine-derivative swizzles along the pattern",
            [swizzle(2, 1, [0, 0, 2, 2]), swizzle(3, 1, [1, 1, 3, 3]), swizzle(4, 0, [0, 1, 0, 1]), swizzle(5, 0, [2, 3, 2, 3])].concat(),
            Box::new(move |x, y| [fy(y), fy(y), fx(x), fx(x)]),
        ),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let hosts = hosts();
    if hosts.is_empty() {
        eprintln!("no SM 6.6 device; skipped");
        return;
    }
    let vs = passthrough_vs();
    for (label, reads, want) in &cases {
        let mut body = vec![WQM];
        body.extend(reads);
        let native = program(&body);
        let shader = |on: bool| {
            let _quads = Switch::set(&lower::TEST_PIXEL_QUAD_READS, on);
            let ps = translate(&native).unwrap();
            validate(&ps);
            ps
        };
        let (new, old) = (shader(true), shader(false));
        for (name, host) in &hosts {
            let halves = draw_halves(host, &vs, &new);
            check_cover(name, &halves);
            let bad = wrong(&halves, &**want);
            assert!(bad.is_empty(), "{name}, {label}: {} pixels wrong with quad reads, first (x, y, drawn, wanted) {:?}", bad.len(), bad[0]);
            // The old form, for the record: what this host's wave reads give at the edge.
            let bad = wrong(&draw_halves(host, &vs, &old), &**want);
            let edge = bad.iter().filter(|w| w.0 / 2 == w.1 / 2).count();
            eprintln!(
                "{name}, {label}: quad reads right in all {} pixels; wave reads (the old form) wrong in {} ({edge} of them in the diagonal's quads){}",
                SIZE * SIZE,
                bad.len(),
                bad.first().map_or(String::new(), |w| format!(", first (x, y, drawn, wanted) {w:?}"))
            );
        }
    }
}

#[test]
fn a_pixel_swizzle_reads_zero_from_a_lane_outside_exec() {
    let mut body = vec![WQM];
    body.extend((2..6).map(|dst| mov(dst, 242))); // 1.0 everywhere
    // EXEC: the lanes with 7.0 > x + 0.5 (x <= 6)
    body.extend([SAVE_EXEC, 0x7C28_00FF, 7.0f32.to_bits()]);
    body.extend(swizzle(2, 0, [1, 0, 3, 2]));
    body.extend(swizzle(3, 1, [2, 3, 0, 1]));
    body.push(RESTORE_EXEC);
    let native = program(&body);
    let text = listing(&native);
    assert_eq!(text[5], "s_mov_b64 s[0:1], exec", "{text:?}");
    assert!(text[6].starts_with("v_cmpx_gt_f32"), "{text:?}");
    assert_eq!(text[9], "s_mov_b64 exec, s[0:1]", "{text:?}");
    let _on = Switch::set(&lower::TEST_PIXEL_QUAD_READS, true);
    let ps = translate(&native).unwrap();
    validate(&ps);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let hosts = hosts();
    if hosts.is_empty() {
        eprintln!("no SM 6.6 device; skipped");
        return;
    }
    let vs = passthrough_vs();
    let want = |x: usize, y: usize| match x {
        // its partner across x is in EXEC too
        0..6 => [(x ^ 1) as f32 + 0.5, (y ^ 1) as f32 + 0.5, 1.0, 1.0],
        // x = 7 is outside EXEC: read as 0; the partner across y is in
        6 => [0.0, (y ^ 1) as f32 + 0.5, 1.0, 1.0],
        // outside EXEC: nothing written
        _ => [1.0; 4],
    };
    for (name, host) in &hosts {
        let halves = draw_halves(host, &vs, &ps);
        check_cover(name, &halves);
        let bad = wrong(&halves, &want);
        assert!(bad.is_empty(), "{name}: {} pixels wrong, first (x, y, drawn, wanted) {:?}", bad.len(), bad[0]);
        eprintln!("{name}: a lane outside EXEC is read as 0 in all {} pixels", SIZE * SIZE);
    }
}

#[test]
fn a_helper_lanes_first_lane_read_is_its_own_value() {
    // s0 = the first lane's x; v6 = s0; then each quad lane's v6, read by quad reads
    let mut body = vec![WQM, 0x7E00_0500, mov(6, 0)];
    for k in 0..4 {
        body.extend(swizzle(2 + k, 6, [k; 4]));
    }
    let native = program(&body);
    let text = listing(&native);
    assert_eq!(text[1], "v_readfirstlane_b32 s0, v0", "{text:?}");
    assert_eq!(text[2], "v_mov_b32 v6, s0", "{text:?}");
    let _quads = Switch::set(&lower::TEST_PIXEL_QUAD_READS, true);
    // dx.op 221: IsHelperLane
    let count = |on: bool| {
        let _helper = Switch::set(&lower::TEST_HELPER_FIRST_LANE, on);
        calls(&native).get(&221).copied().unwrap_or(0)
    };
    assert_eq!((count(false), count(true)), (0, 1));
    let shader = |on: bool| {
        let _helper = Switch::set(&lower::TEST_HELPER_FIRST_LANE, on);
        let ps = translate(&native).unwrap();
        validate(&ps);
        ps
    };
    let (new, old) = (shader(true), shader(false));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let hosts = hosts();
    if hosts.is_empty() {
        eprintln!("no SM 6.6 device; skipped");
        return;
    }
    let vs = passthrough_vs();
    // For a pixel of draw d, channel k is quad lane k's v6. Where that lane is a helper of
    // the draw (a pixel of the other triangle), it must be the helper's own x.
    let helper_reads = |halves: &[Vec<[f32; 4]>; 2]| -> (usize, Vec<(usize, usize, usize, f32, f32)>) {
        let on = |d: usize, x: usize, y: usize| halves[d][y * SIZE + x] != [0.0; 4];
        let (mut seen, mut bad) = (0, Vec::new());
        for y in 0..SIZE {
            for x in 0..SIZE {
                let d = usize::from(on(1, x, y));
                for k in 0..4 {
                    let (hx, hy) = ((x & !1) + (k & 1), (y & !1) + (k >> 1));
                    if on(d, hx, hy) {
                        continue;
                    }
                    seen += 1;
                    let (drawn, wanted) = (halves[d][y * SIZE + x][k], hx as f32 + 0.5);
                    if drawn != wanted {
                        bad.push((x, y, k, drawn, wanted));
                    }
                }
            }
        }
        (seen, bad)
    };
    for (name, host) in &hosts {
        let halves = draw_halves(host, &vs, &new);
        check_cover(name, &halves);
        let (seen, bad) = helper_reads(&halves);
        assert!(seen >= SIZE, "{name}: only {seen} reads of a helper lane");
        assert!(bad.is_empty(), "{name}: {} of {seen} helper lanes did not read their own x, first (x, y, lane, drawn, wanted) {:?}", bad.len(), bad[0]);
        let (seen, bad) = helper_reads(&draw_halves(host, &vs, &old));
        eprintln!(
            "{name}: every helper lane read its own x ({seen} reads); without the switch {} of {seen} read another lane's",
            bad.len()
        );
    }
}
