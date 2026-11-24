use super::{Lowered, Numeric, Parts, buffer_format, half_shift, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

#[test]
fn packed_pixel_inputs_find_their_second_row() {
    use super::super::container::SigElement;
    use super::half_input_partners;
    use crate::native::{PsInput, Usage};
    let entry = |row, row2, pack2| PsInput {
        usage: Usage::Generic,
        row,
        mask: 0xF,
        attr: row,
        flat: false,
        fp16: true,
        pack2,
        row2,
    };
    let element = |row| SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    // Rows 0 and 3 pack and leave their second row out; 5 names its
    // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
    let io = StageIo::Ps {
        rsrc2: 0,
        inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
    let p = half_input_partners(&io, &sig);
    assert_eq!(p.get(&0), Some(&1));
    assert_eq!(p.get(&3), Some(&4));
    assert_eq!(p.get(&5), None);
}

#[test]
fn explicit_packed_input_tail_is_padding() {
    use super::super::container::SigElement;
    use super::packed_input_half;
    let element = |row, cols| SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols,
        usage: 0,
        half: true,
    };
    // Four halves in row 6 followed by only two in its explicit partner
    // row 7. The next two reads address the packing's zero padding.
    let sig = vec![element(6, 4), element(7, 2)];
    assert_eq!(
        packed_input_half(&sig, 6, Some(7), 5, true),
        Ok(Some((7, 1)))
    );
    assert_eq!(packed_input_half(&sig, 6, Some(7), 6, true), Ok(None));
    assert_eq!(packed_input_half(&sig, 6, Some(7), 7, true), Ok(None));
    // With an inferred partner the same gap is not assumed to be zero.
    assert!(packed_input_half(&sig, 6, Some(7), 6, false).is_err());
    assert!(packed_input_half(&sig, 6, None, 4, false).is_err());
}

/// Lowers a compute program of constants: whether it translates.
fn lowers(words: &[u32]) -> Result<(), crate::ShaderError> {
    lowers_with(words, 0)
}

/// [`lowers`], with `rsrc2` saying how much LDS the program allocates.
fn lowers_with(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        target: super::super::Target::ANY,
        console_cf: false,
        per_lane_only: false,
        linked_cols: None,
        crumbs: None,
    })
    .map(|_| ())
}

/// Lowers a compute program of constants that allocates 512 bytes of LDS
/// (`COMPUTE_PGM_RSRC2`'s granule field): whether it translates.
fn lowers_lds(words: &[u32]) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [32, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    lower(&Parts {
        crumbs: None,
        linked_cols: None,
        per_lane_only: false,
        console_cf: false,
        target: super::super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .map(|_| ())
}

/// `v_permlanex16_b32` reads a lane of the *other* row of 16 in the
/// lane's 32-lane half (`v_permlane16_b32` reads its own), the pick
/// from nibble i of {src2, src1}. Before the rule their write was
/// missing and the LDS store consuming it failed the whole
/// translation.
#[test]
fn permlanex16_reads_a_lane_of_the_other_row() {
    let words = [
        // The selector: lane i of a row reads lane i of the other.
        0xBE80_03FF,
        0x7654_3210, // s_mov_b32 s0, 0x76543210
        0xBE81_03FF,
        0xFEDC_BA98, // s_mov_b32 s1, 0xfedcba98
        // v0 is the thread id; lane i reads the lane its nibble names.
        0xD778_0001,
        0x0004_0100, // v_permlanex16_b32 v1, v0, s0, s1
        0x7E04_0280, // v_mov_b32 v2, 0
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        S_ENDPGM,
    ];
    lowers_lds(&words).unwrap();
    // v_permlane16_b32 picks from the lane's *own* row instead.
    let same_row = [
        0xBE80_03FF,
        0x7654_3210, // s_mov_b32 s0, 0x76543210
        0xBE81_03FF,
        0xFEDC_BA98, // s_mov_b32 s1, 0xfedcba98
        0xD777_0001,
        0x0004_0100, // v_permlane16_b32 v1, v0, s0, s1
        0x7E04_0280, // v_mov_b32 v2, 0
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        S_ENDPGM,
    ];
    lowers_lds(&same_row).unwrap();
}

/// `v_movrelsd_2_b32` and `v_swaprel_b32` index the VGPR file through
/// the two fields of M0 (the source at M0[9:0], the destination at
/// M0[25:16]) instead of the whole register. Both were missing their
/// writes before the rule.
#[test]
fn m0_split_relative_moves() {
    let movrelsd_2 = [
        0xBEFC_03FF,
        0x0014_000A, // s_mov_b32 s124, (20 << 16) | 10: M0
        0x7E16_00AA, // v_mov_b32 v11, 42
        0x7E0A_9101, // v_movrelsd_2_b32 v5, v1: v[5 + 20] = v[1 + 10]
        0x7E04_0280, // v_mov_b32 v2, 0
        0xD834_0000,
        0x0000_1902, // ds_write_b32 v2, v25
        S_ENDPGM,
    ];
    lowers_lds(&movrelsd_2).unwrap();
    let swaprel = [
        0xBEFC_03FF,
        0x0014_000A, // s_mov_b32 s124, (20 << 16) | 10: M0
        0x7E16_00AA, // v_mov_b32 v11, 42
        0x7E28_0087, // v_mov_b32 v20, 7
        0x7E0A_D101, // v_swaprel_b32 v5, v1: v[5 + 20] <-> v[1 + 10]
        0x7E04_0280, // v_mov_b32 v2, 0
        0xD834_0000,
        0x0000_1902, // ds_write_b32 v2, v25
        S_ENDPGM,
    ];
    lowers_lds(&swaprel).unwrap();
}

/// `v_sat_pk_u8_i16` saturates each signed i16 half of src0 to an
/// unsigned byte, packed into the low 16 bits of the destination
/// (its high half kept). Its write was missing before the rule.
#[test]
fn sat_pk_u8_packs_the_clamped_halves() {
    let words = [
        0xBE80_03FF,
        0x0100_7FFF, // s_mov_b32 s0, 0x0100_7fff
        0xBE81_03FF,
        0xDEAD_BEEF, // s_mov_b32 s1, 0xdead_beef
        0x7E02_0200, // v_mov_b32 v1, s0
        0x7E04_0201, // v_mov_b32 v2, s1
        0x7E08_C501, // v_sat_pk_u8_i16 v2, v1 -> 0xdead_ffff
        0x7E06_0280, // v_mov_b32 v3, 0
        0xD834_0000,
        0x0000_0203, // ds_write_b32 v3, v2
        S_ENDPGM,
    ];
    lowers_lds(&words).unwrap();
}

/// Lowers a pixel program with one target: whether it translates.
fn lowers_ps(words: &[u32]) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            rsrc2: 0,
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code,
    };
    let p = ir::build(&native.code, false, 4).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    let target = crate::emit::container::SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    lower(&Parts {
        crumbs: None,
        linked_cols: None,
        per_lane_only: false,
        console_cf: false,
        target: super::super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![target],
        prims: vec![],
        mesh_stride: 0,
    })
    .map(|_| ())
}

#[test]
fn a_compressed_export_unpacks_two_f16_channels_per_dword() {
    // A compr export: each source dword packs two f16 channels, the
    // low half first, so four channels come from two VGPRs.
    let words = [
        0x7E00_0282, // v_mov_b32 v0, 2
        0x7E02_0282, // v_mov_b32 v1, 2
        0xF800_0C0F,
        0x0000_0100, // exp mrt0, v0, v0, v1, v1 done compr
        S_ENDPGM,
    ];
    lowers_ps(&words).unwrap();
}

#[test]
fn scalar_code_inside_a_whole_wave_section_is_lowered() {
    // Assembled with llvm-mc (gfx1030, wave32): scalar code the
    // compiler scheduled into a whole-wave section, branched on after.
    let words = [
        0xBE84_0385, // s_mov_b32 s4, 5
        0xBE80_3DC1, // s_or_saveexec_b32 s0, -1
        0x8005_8104, // s_add_u32 s5, s4, 1
        0x7E02_0280, // v_mov_b32_e32 v1, 0
        0xBEFE_0300, // s_mov_b32 exec_lo, s0
        0xBF06_8605, // s_cmp_eq_u32 s5, 6
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE86_0380, // s_mov_b32 s6, 0
        S_ENDPGM,
    ];
    lowers(&words).unwrap();
}

/// Lowers a compute program with the root parameters `layout` (in user
/// SGPRs from s0 on) and the used resources `used`.
fn lower_with(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
) -> Result<Lowered, crate::ShaderError> {
    lower_wave(words, layout, used, false)
}

/// [`lower_with`] in wave64 if `wave64`.
fn lower_wave(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    wave64: bool,
) -> Result<Lowered, crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 256,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            // The layout's user SGPRs (at least two), 512 bytes of LDS.
            rsrc2: 1 << 15 | sgprs.max(2) << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, wave64, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        per_lane_only: false,
        console_cf: false,
        target: super::super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        linked_cols: None,
        crumbs: None,
    })
}

/// A counted loop (`s5` from 0 to 4) in a compute program with one root
/// constant in `s0`, lowered with breadcrumbs for `crumbs`.
fn counted_loop(crumbs: Option<u32>) -> Lowered {
    let words = [
        0xBE85_0380u32, // s_mov_b32 s5, 0
        0x8005_8105,    // s_add_u32 s5, s5, 1
        0xBF0A_8405,    // s_cmp_lt_u32 s5, 4
        0xBF85_FFFD,    // s_cbranch_scc1 -3
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![root(RootType::Constants, 0, 0)],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15 | 2 << 1, threads: [1, 1, 1] }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        per_lane_only: false,
        console_cf: false,
        target: super::super::Target::ANY,
        linked_cols: None,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        crumbs,
    })
    .unwrap()
}

#[test]
fn breadcrumbs_add_a_loop_store_and_one_user_data_dword() {
    let plain = counted_loop(None);
    assert!(plain.user_data.iter().all(|u| u.root != crate::emit::BREADCRUMB_ROOT));
    let crumbs = counted_loop(Some(7));
    // The store (and the heap handle it goes through) are in the module.
    assert!(crumbs.dxil.len() > plain.dxil.len());
    assert!(crumbs.wave_ops && !plain.wave_ops);
    // The first dword past the console's (one root constant: s0).
    let heap_index: Vec<_> = crumbs
        .user_data
        .iter()
        .filter(|u| u.root == crate::emit::BREADCRUMB_ROOT)
        .collect();
    assert_eq!(heap_index.len(), 1);
    assert_eq!(heap_index[0].index, 1);
    // Everything else is unchanged.
    assert_eq!(
        crumbs.user_data.len(),
        plain.user_data.len() + 1,
        "{:?}",
        crumbs.user_data
    );
}

/// Root parameter `slot` in user SGPRs from `user_data` on.
fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

#[test]
fn a_scalar_carry_chain_reaches_the_select() {
    // The high dword of a 64-bit add or subtract, then a select on the
    // carry (borrow) the high half leaves in SCC, and a branch on it
    // (only code with an effect needs its operands).
    let add = [
        0xBE80_03C1, // s_mov_b32 s0, -1
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8000_8100, // s_add_u32 s0, s0, 1
        0x8201_8001, // s_addc_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let sub = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8080_8100, // s_sub_u32 s0, s0, 1
        0x8281_8001, // s_subb_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];

    for words in [add, sub] {
        lowers_with(&words, 0).unwrap();
    }
}

/// Lowers a one-thread compute program that copies four root constants
/// (s0..s3) into v1..v4, runs `body`, and stores v0 to a raw buffer from a
/// descriptor table, so the vector instructions in `body` have an effect.
fn lowers_valu(body: &[u32]) -> Result<(), crate::ShaderError> {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    // v_mov_b32 v1..v4, s0..s3
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        S_ENDPGM,
    ]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let param = |root, sgprs, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            param(RootType::Constants, 4, 0, 0),
            param(RootType::Table, 1, 4, 1),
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
            rsrc2: 5 << 1, // five user SGPRs, s0..s4
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    lower(&Parts {
        crumbs: None,
        per_lane_only: false,
        linked_cols: None,
        console_cf: false,
        target: super::super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .map(|_| ())
}

#[test]
fn the_24_bit_multiplies_lower_both_halves() {
    // VOP2 `op v0, v1, v2`: v_mul_i32_i24 and v_mul_u32_u24 (the low
    // dword) and v_mul_hi_i32_i24 and v_mul_hi_u32_u24 (the high one).
    for op in [0x09u32, 0x0A, 0x0B, 0x0C] {
        let word = op << 25 | 2 << 9 | 0x101;
        lowers_valu(&[word]).unwrap_or_else(|e| panic!("VOP2 {op:#x}: {e}"));
    }
}

#[test]
fn lds_subdword_reads_and_writes_lower() {
    // Allocate 128 dwords (512 bytes) of LDS via COMPUTE_PGM_RSRC2[23:15] = 1.
    let ds = |op: u32, off: u32, addr: u32, data0: u32, dst: u32| -> [u32; 2] {
        [
            0xD800_0000 | (op << 18) | (off & 0xFFFF),
            (dst << 24) | (data0 << 8) | addr,
        ]
    };
    let mut words = vec![
        0x7E00_0280, // v_mov_b32 v0, 0  (base address)
        0x7E02_0281, // v_mov_b32 v1, 1  (value)
    ];
    // Writes at odd byte and 2-byte offsets, then all sub-dword read forms
    // (including _d16 / _d16_hi which preserve the untouched half of vdst).
    for inst in [
        ds(0x01e, 1, 0, 1, 0), // ds_write_b8 v0, v1 offset:1
        ds(0x01f, 2, 0, 1, 0), // ds_write_b16 v0, v1 offset:2
        ds(0x0a0, 3, 0, 1, 0), // ds_write_b8_d16_hi v0, v1 offset:3
        ds(0x0a1, 4, 0, 1, 0), // ds_write_b16_d16_hi v0, v1 offset:4
        ds(0x039, 1, 0, 0, 2), // ds_read_i8 v2, v0 offset:1
        ds(0x03a, 1, 0, 0, 2), // ds_read_u8 v2, v0 offset:1
        ds(0x03b, 2, 0, 0, 2), // ds_read_i16 v2, v0 offset:2
        ds(0x03c, 2, 0, 0, 2), // ds_read_u16 v2, v0 offset:2
        ds(0x0a2, 1, 0, 0, 2), // ds_read_u8_d16 v2, v0 offset:1
        ds(0x0a3, 1, 0, 0, 2), // ds_read_u8_d16_hi v2, v0 offset:1
        ds(0x0a4, 1, 0, 0, 2), // ds_read_i8_d16 v2, v0 offset:1
        ds(0x0a5, 1, 0, 0, 2), // ds_read_i8_d16_hi v2, v0 offset:1
        ds(0x0a6, 2, 0, 0, 2), // ds_read_u16_d16 v2, v0 offset:2
        ds(0x0a7, 2, 0, 0, 2), // ds_read_u16_d16_hi v2, v0 offset:2
        ds(0x00d, 8, 0, 2, 0), // ds_write_b32 v0, v2 offset:8 (keep reads live)
    ] {
        words.extend_from_slice(&inst);
    }
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    lower(&Parts {
        crumbs: None,
        per_lane_only: false,
        linked_cols: None,
        console_cf: false,
        target: super::super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .unwrap();
}

#[test]
fn scalar_bit_tests_lower() {
    // Each tests one bit of a constant into SCC and branches on it (only
    // code with an effect needs its operands).
    let tail = [
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let bit_tests: [&[u32]; 4] = [
        &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
        &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
        ],
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
        ],
    ];
    for head in bit_tests {
        let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
        lowers(&words).unwrap();
    }
}

#[test]
fn v_cndmask_accepts_uniform_and_constant_masks() {
    // Uniform select (`s_cselect_b32`) and inline constant masks in `v_cndmask_b32`
    // (resolved in `Structured::other` or directly as constants).
    let words = [
        0xBF06_8000u32, // s_cmp_eq_u32 s0, 0
        0x8500_80C1,    // s_cselect_b32 s0, -1, 0
        0xD501_0001,
        0x0001_0080,    // v_cndmask_b32 v1, 0, 1, s0
        0xD501_0002,
        0x0201_02C1,    // v_cndmask_b32 v2, 1, v1, -1
        0xD834_0000,
        0x0000_0200,    // ds_write_b32 v0, v2
        S_ENDPGM,
    ];
    lowers_with(&words, 0x8001).unwrap();
}

fn perm_features(selector: u32) -> u64 {
    // Synthetic compute shader:
    // v0 is the thread ID and can supply a dynamic selector.
    // Store the result in LDS to keep the permutation live.
    let words = [
        0x7E02_02FFu32,
        0x817F_34AB,
        0x7E04_02FF,
        0xFE01_56CD,
        0xD744_0003,
        257 | (258 << 9) | (selector << 18),
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];

    let code: Vec<u8> = words.iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, false, 256).unwrap();

    assert!(p.blocks.iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.name() == "v_perm_b32"));

    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

    let io = io::raise(&p, &native).unwrap();

    let emitted = lower(&Parts {
        linked_cols: None,
        per_lane_only: false,
        console_cf: false,
        target: super::super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        crumbs: None,
    }).unwrap();

    let container =
        crate::Container::parse(&emitted.dxil).unwrap();

    let features =
        container.part(crate::FourCC::SFI0).unwrap();

    u64::from_le_bytes(features.data.try_into().unwrap())
}

#[test]
fn perm_constant_selector_needs_no_int64() {
    assert_eq!(perm_features(128) & 0x8000, 0);
}

#[test]
fn perm_dynamic_selector_needs_no_int64() {
    assert_eq!(
        perm_features(256) & 0x8000,
        0,
        "dynamic v_perm_b32 must not require INT64"
    );
}

#[test]
fn scalar_loads_through_a_heap_buffer_that_vector_loads_read_use_a_buffer_view() {
    // A descriptor from the resource heap (s0) at an index from a root
    // constant (s1), read by a scalar buffer load, then used by nothing
    // else, by a vector buffer load, or by a vector buffer store. A slot
    // that vector loads read is a buffer view (an SRV), so the scalar
    // load must not read it through a constant buffer handle (a
    // descriptor of the wrong type). A store makes it a UAV, which a
    // read-only view would not match either: that case is unchanged.
    #[derive(Clone, Copy)]
    enum Also {
        Nothing,
        Load,
        Store,
    }
    let program = |also: Also| {
        let mut words = vec![
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0x8F06_8501, // s_lshl_b32 s6, s1, 5
            0xF408_0202,
            0x0C00_0000, // s_load_dwordx4 s[8:11], s[4:5], s6
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF420_0304,
            0xFA00_0000, // s_buffer_load_dword s12, s[8:11], 0x0
            0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
            0x7E02_020C, // v_mov_b32 v1, s12
        ];
        match also {
            Also::Nothing => {}
            Also::Load => words.extend([
                0xE030_1000,
                0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0 offen
                0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
                0x4A02_0302, // v_add_nc_u32 v1, v2, v1
            ]),
            Also::Store => words.extend([
                0xE070_1000,
                0x8002_0100, // buffer_store_dword v1, v0, s[8:11], 0 offen
            ]),
        }
        words.extend([
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ]);
        words
    };
    let layout = || {
        vec![
            root(RootType::ResourceHeap, 0, 0),
            root(RootType::Constants, 1, 1),
        ]
    };
    let cbuffers = |also| {
        lower_with(&program(also), layout(), vec![])
            .unwrap()
            .cbuffer_handles
    };
    assert_eq!(cbuffers(Also::Nothing), 1, "no other use: a CBV");
    assert_eq!(cbuffers(Also::Load), 0, "buffer_load: an SRV");
    // #1376: a slot vector code stores to is read through its UAV view.
    assert_eq!(cbuffers(Also::Store), 0, "buffer_store: a UAV");
}

#[test]
fn a_descriptor_selected_by_scc_picks_its_heap_index() {
    // Two buffer descriptors loaded from the table at s0, one picked by
    // a root constant (s1) with s_cselect_b64 per half, and loaded
    // through by index and stored to LDS so the load is needed.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
        0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
        0xE030_2000,
        0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    // Both are structured buffers of dwords in the table's range.
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    lower_with(&words, layout(), used()).unwrap();
}

#[test]
fn s_buffer_load_descriptor_size_reads_as_data() {
    // Buffer descriptor loaded from the table at s0, used by an SMEM
    // `s_buffer_load_dword` (Fields::Smem) and also read as data via
    // dword 2 (`s10`, num_records), then written to LDS.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xF420_0304,
        0xFA00_0000, // s_buffer_load_dword s12, s[8:11], null
        0x800D_0A0C, // s_add_u32 s13, s12, s10
        0x7E02_020D, // v_mov_b32 v1, s13
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let used = |kind| {
        vec![UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    lower_with(&words, vec![root(RootType::Table, 0, 0)], used(ResourceType::Srv)).unwrap();
    let err = lower_with(&words, vec![root(RootType::Table, 0, 0)], used(ResourceType::Cbv))
        .err()
        .expect("CBV descriptor read as data must be refused");
    assert!(
        err.to_string().contains("constant buffer's descriptor read as data"),
        "unexpected error: {err}"
    );
}

#[test]
fn lds_accesses_are_bounded_by_the_allocation() {
    // A write, a read and an atomic with a returned value at an address
    // taken from v0: each compares its dword index with the allocation
    // (unsigned), so an address outside reads 0 and stores nothing.
    let words = [
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        0xD8D8_0000,
        0x0200_0000, // ds_read_b32 v2, v0
        0xD880_0000,
        0x0300_0100, // ds_add_rtn_u32 v3, v0, v1
        S_ENDPGM,
    ];
    let l = lower_with(&words, vec![], vec![]).unwrap();
    assert_eq!(l.lds_bounds, 3, "one bound per LDS access");
}

/// Tables of 2D textures at s0 and samplers at s1.
fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let range = |kind, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
        user_data,
        slot,
    };
    (
        vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
        vec![
            range(ResourceType::Srv, 0, 0),
            range(ResourceType::Sampler, 1, 1),
        ],
    )
}

#[test]
fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
    use crate::resource::tests::{
        WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
    };
    for (words, wave64) in [
        (WATERFALL_FETCHED_WAVE32, false),
        (WATERFALL_FETCHED_WAVE64, true),
        (WATERFALL_PICKED_WAVE32, false),
    ] {
        let (layout, used) = texture_tables();
        let l = lower_wave(words, layout, used, wave64).unwrap();
        // The loop's reads of the first lane became each lane's own
        // dwords: no wave operation is left.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

/// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let (layout, mut used) = texture_tables();
    used.push(UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    });
    (layout, used)
}

#[test]
fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
    use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
    for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
        let (layout, used) = texture_and_uav_tables();
        let l = lower_wave(words, layout, used, false).unwrap();
        // One image handle, from the join's per-lane heap index.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

#[test]
fn descriptors_joined_by_nested_control_flow_lower_to_one_uniform_handle() {
    // The view table at s0 (2D textures at entries 0 and 1, a raw UAV at
    // dword 16) and a root constant at s1: entry 0 if s1 is 0, else
    // entry 1 if it is 1, else entry 0 again, the inner if/else joined
    // before the outer one. The join's edges are a load and a join.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBE88_03FF,
        0x0000_0092, // s_mov_b32 s8, 0x92 (an immediate sampler)
        0xBE89_0380, // s_mov_b32 s9, 0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF84_0003, // s_cbranch_scc0 -> 0x38
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xBF82_0008, // s_branch -> 0x58
        0xBF06_8101, // 0x38: s_cmp_eq_u32 s1, 1
        0xBF84_0003, // s_cbranch_scc0 -> 0x4c
        0xF40C_0302,
        0xFA00_0020, // s_load_dwordx8 s[12:19], s[4:5], 0x20
        0xBF82_0002, // s_branch -> 0x54
        0xF40C_0302,
        0xFA00_0000, // 0x4c: s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xBE86_0301, // 0x54: s_mov_b32 s6, s1
        0x7E04_02F0, // 0x58: v_mov_b32 v2, 0.5
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF09C_0F08,
        0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        S_ENDPGM,
    ];
    let (_, mut used) = texture_and_uav_tables();
    used.retain(|u| u.user_data == 0);
    let layout = vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    let l = lower_with(&words, layout, used).unwrap();
    // One image handle from the joins' heap index, the same in all lanes.
    assert_eq!(l.nonuniform_handles, 0);
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut l.dxil.clone())
            .expect("DXIL validation failed");
    }
}

#[test]
fn a_wave_prefix_of_min_lowers() {
    // A whole-wave section that leaves the inclusive prefix of a min:
    // each lane the minimum of the lanes up to and including it. The
    // scan runs with `row_shr` steps inside each row, and the first
    // row's prefix is read out and folded under the second. The store
    // after the section reads the prefix, so the value cannot be left
    // missing: a wave prefix of a min has to lower.
    let words = [
        0x7E00_0280, // v_mov_b32 v0, 0
        // 32-bit scalar forms: the wave32 pass follows their masks.
        0xBE84_3DC1, // s_or_saveexec_b32 s4, -1
        0x876A_C104, // s_and_b32 s106, s4, -1
        0x0202_00C1, // v_cndmask_b32 v1, -1, v0, vcc
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:1, v1
        0xFF01_1101,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:2, v1
        0xFF01_1201,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:3, v1
        0xFF01_1301,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:4, v1
        0xFF01_1401,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:5, v1
        0xFF01_1501,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:6, v1
        0xFF01_1601,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:7, v1
        0xFF01_1701,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:8, v1
        0xFF01_1801,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:9, v1
        0xFF01_1901,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:10, v1
        0xFF01_1A01,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:11, v1
        0xFF01_1B01,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:12, v1
        0xFF01_1C01,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:13, v1
        0xFF01_1D01,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:14, v1
        0xFF01_1E01,
        0x2602_02FA, // v_min_u32 v1, v1 row_shr:15, v1
        0xFF01_1F01,
        0xD760_0006, // v_readlane_b32 s6, v1, 15
        0x0001_1F01,
        0x7E04_0206, // v_mov_b32 v2, s6
        0x2602_02FA, // v_min_u32 v1, v2 quad_perm:[0,1,2,3] row_mask:0x2, v1
        0x2F00_E402,
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xD834_0000, // ds_write_b32 v0, v1
        0x0000_0100,
        S_ENDPGM,
    ];
    lowers_with(&words, 1 << 15).unwrap();
}

#[test]
#[ignore = "#612 is reverted in upstream-train (-264 programs on the dump); this probe asserts its behaviour"]
fn a_missing_value_stays_missing_through_two_live_joins() {
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0001, // skip the first overwrite
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
        0xBF85_0001, // skip the second overwrite
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // use the result to branch
        0xBE83_0380,
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    // Compare to a direct read so future timestamp support works in both cases.
    let refusal = |code: &[u32]| match lowers_with(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [&words[..2], &words[8..]].concat();
    assert_eq!(refusal(&words), refusal(&direct));
    words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
    lowers_with(&words, group_ids_xy).expect("dead timestamp");
}

#[test]
fn ds_bpermute_lowers_without_lds_in_wave32_and_wave64() {
    // ds_bpermute_b32 v2, v0, v1 offset:12 (DS opcode 0x0b3; no LDS allocated),
    // consumed by a branch so lowering must actually emit the permute.
    let bpermute = |vdst: u8, vaddr: u8, vdata: u8, off: u16| -> [u32; 2] {
        [
            0xD800_0000 | (0x0B3 << 18) | u32::from(off),
            u32::from(vdst) << 24 | u32::from(vdata) << 8 | u32::from(vaddr),
        ]
    };
    let mut words = vec![
        0x7E02_0285, // v_mov_b32 v1, 5
    ];
    words.extend_from_slice(&bpermute(2, 0, 1, 12));
    words.extend_from_slice(&[
        0x7E00_0502, // v_readfirstlane_b32 s0, v2
        0xBF07_8000, // s_cmp_lg_u32 s0, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for wave64 in [false, true] {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [if wave64 { 64 } else { 32 }, 1, 1],
            }),
            code: code.clone(),
        };
        let p = ir::build(&native.code, wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        let mut lowered = lower(&Parts {
            crumbs: None,
            linked_cols: None,
            per_lane_only: false,
            console_cf: false,
            target: super::super::Target::ANY,
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut lowered.dxil).unwrap();
        }
        let _ = &lowered.dxil;
    }
}

#[test]
fn ds_bpermute_refuses_gds() {
    // ds_bpermute_b32 with gds=1 (bit 17), consumed by a branch, must fail with GDS.
    let words = [
        0x7E02_0285,                           // v_mov_b32 v1, 5
        0xD800_0000 | (0x0B3 << 18) | 1 << 17, // ds_bpermute_b32 gds
        2 << 24 | 1 << 8,
        0x7E00_0502, // v_readfirstlane_b32 s0, v2
        0xBF07_8000, // s_cmp_lg_u32 s0, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    assert!(matches!(
        lowers(&words),
        Err(crate::ShaderError::Unsupported { what: "GDS", .. })
    ));
}

#[test]
fn v_readlane_and_writelane_mask_lane_and_ignore_exec() {
    // v_writelane_b32 under narrowed EXEC ignores EXEC and writes target lane.
    // v_readlane_b32 with lane > 31 masks to lane & 31.
    let words = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBEFE_0380, // s_mov_b32 exec_lo, 0
        0xD761_0000,
        0x0001_0000, // v_writelane_b32 v0, s0, 0 (VOP3 0x361)
        0xD760_0000,
        0x0001_5100, // v_readlane_b32 s0, v0, 40 (lane 40 inline const 168) (VOP3 0x360)
        S_ENDPGM,
    ];
    let layout = || vec![];
    let used = || vec![];
    let l = lower_with(&words, layout(), used()).unwrap();
    #[cfg(windows)]
    if let Ok(mut v) = crate::emit::validator::Validator::load(
        crate::emit::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut l.dxil.clone()).unwrap();
    }
}

#[test]
fn buffer_formats_by_number() {
    // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
    // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
    assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
    assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
    assert_eq!(
        buffer_format(50),
        Some((&[10, 10, 10, 2][..], Numeric::Unorm))
    );
    assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
    assert_eq!(
        buffer_format(77),
        Some((&[32, 32, 32, 32][..], Numeric::Float))
    );
    // Invalid, past the table.
    assert_eq!(buffer_format(0), None);
    assert_eq!(buffer_format(78), None);
}

#[test]
fn image_atomics_64_bit_lower_with_typed_int64_flag() {
    use crate::native::{RootParam, RootType};

    let run = |mimg_w0: u32| {
        let words = [
            // s_mov_b32 s1, 0
            0xBE81_0380u32,
            // s_load_dwordx8 s[4:11], s[0:1], null
            0xF40C_0100,
            0xFA00_0000,
            // v_mov_b32 v0..v5, 0/1/2
            0x7E00_0280,
            0x7E02_0280,
            0x7E04_0281,
            0x7E06_0280,
            0x7E08_0282,
            0x7E0A_0280,
            // image_atomic_* (2D, unorm=1, glc=1) v[2..], v0, s[4:11]
            mimg_w0,
            0x0001_0200,
            S_ENDPGM,
        ];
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
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 8).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        lower(&Parts {
            crumbs: None,
            per_lane_only: false,
            linked_cols: None,
            console_cf: false,
            target: super::super::Target::ANY,
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
    };

    // image_atomic_add (op 0x11), dim=1 (2D), unorm=1, dmask=3, glc=1
    let add = run(0xF044_1388).unwrap();
    // image_atomic_cmpswap (op 0x10), dim=1 (2D), unorm=1, dmask=0xf, glc=1
    let cmp = run(0xF040_1F88).unwrap();
    for lowered in [add, cmp] {
        let sfi0 = crate::dxbc::Container::parse(&lowered.dxil)
            .unwrap()
            .part(crate::dxbc::FourCC::SFI0)
            .unwrap()
            .data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x8000, 0, "INT64 feature bit missing");
        assert_ne!(
            features & 0x40_0000,
            0,
            "ATOMIC_INT64_ON_TYPED_RESOURCE feature bit missing"
        );
        assert_ne!(
            features & 0x1000_0000,
            0,
            "ATOMIC_INT64_ON_DESCRIPTOR_HEAP_RESOURCE feature bit missing"
        );
    }
}

/// MIMG `op vdata, v[vaddr..], s[srsrc..srsrc+7]` on a 2D image.
const fn mimg_2d(op: u8, dmask: u8, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x3C << 26 | (op as u32 & 0x7F) << 18 | (dmask as u32) << 8 | 1 << 3,
        ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

#[test]
fn an_image_read_as_float_and_by_an_atomic_is_annotated_twice() {
    use crate::native::{ResourceType, RootParam, RootType, UsedResource};

    // One 2D image UAV from the descriptor table at s4, loaded (four
    // float channels) and then atomically minimised in the same block.
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        // s_load_dwordx8 s[8:15], s[4:5], 0
        0x3D << 26 | 0x03 << 18 | 8 << 6 | 4 >> 1,
        125 << 25,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
    ];
    words.extend(mimg_2d(0x00, 0xF, 2, 0, 8)); // image_load v[2:5], v[0:1], s[8:15]
    words.extend(mimg_2d(0x15, 0x1, 2, 0, 8)); // image_atomic_umin v2, v[0:1], s[8:15]
    words.push(S_ENDPGM);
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
            user_data: 4,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 4,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    let lowered = lower(&Parts {
        crumbs: None,
        per_lane_only: false,
        linked_cols: None,
        console_cf: false,
        target: super::super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .unwrap();

    // DXIL resource properties: word 0 is the kind (Texture2D = 2) with
    // the UAV bit (0x1000); word 1 is the component type in the low byte
    // (U32 = 5, F32 = 9, DxilConstants.h `ComponentType`) and the
    // component count above it. D3D12 allows atomics (Interlocked*) on
    // integer UAVs only, so the atomic needs its own one-U32 annotation
    // next to the load's four-float one.
    const TEXTURE_2D_UAV: u32 = 0x1002;
    assert!(
        lowered.annotations.contains(&(TEXTURE_2D_UAV, 0x409)),
        "the load's annotation: {:x?}",
        lowered.annotations
    );
    assert!(
        lowered.annotations.contains(&(TEXTURE_2D_UAV, 0x105)),
        "the atomic's annotation: {:x?}",
        lowered.annotations
    );
}

#[test]
fn packed_buffer_formats_by_number() {
    // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
    // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
    // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
    assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
    assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
    assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
    assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
    assert_eq!(
        buffer_format(44),
        Some((&[2, 10, 10, 10][..], Numeric::Unorm))
    );
    assert_eq!(
        buffer_format(45),
        Some((&[2, 10, 10, 10][..], Numeric::Snorm))
    );
    assert_eq!(
        buffer_format(46),
        Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
    );
    assert_eq!(
        buffer_format(47),
        Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
    );
    assert_eq!(
        buffer_format(48),
        Some((&[2, 10, 10, 10][..], Numeric::Uint))
    );
    assert_eq!(
        buffer_format(49),
        Some((&[2, 10, 10, 10][..], Numeric::Sint))
    );
}

/// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
/// `legacyF16ToF32` widens it.
fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

#[test]
fn small_floats_widen_as_halves() {
    // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
    // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
    let f11 = |x: u32| half(x << half_shift(11));
    let f10 = |x: u32| half(x << half_shift(10));
    assert_eq!(f11(0), 0.0);
    assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
    assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
    assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
    assert_eq!(f11(0x3C0), 1.0);
    assert_eq!(f11(0x3E0), 1.5);
    assert_eq!(f11(0x7BF), 65024.0); // largest
    assert_eq!(f11(0x7C0), f32::INFINITY);
    assert!(f11(0x7C1).is_nan());
    assert_eq!(f10(0x001), 2f32.powi(-19));
    assert_eq!(f10(0x020), 2f32.powi(-14));
    assert_eq!(f10(0x1E0), 1.0);
    assert_eq!(f10(0x3DF), 64512.0);
    assert_eq!(f10(0x3E0), f32::INFINITY);
    assert!(f10(0x3FF).is_nan());
    // A 16-bit float is a half already, sign included.
    assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
}

#[cfg(windows)]
fn validate(dxil: &[u8]) {
    use super::super::validator::Validator;
    let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) else {
        eprintln!("no dxil.dll; skipped");
        return;
    };
    let mut copy = dxil.to_vec();
    v.validate(&mut copy).unwrap();
    assert_eq!(copy[4..20], dxil[4..20], "container hash");
}

#[cfg(not(windows))]
fn validate(_: &[u8]) {}

#[test]
fn group_info_and_waveid_in_workgroup_lower_and_validate() {
    // s0 is the thread-group info SGPR (RSRC2 bit 10, TG_SIZE_EN);
    // s_get_waveid_in_workgroup writes s1; a branch depending on both
    // forces both values to be lowered.
    let words = [
        0xF4A8_0040,
        0xFA00_0000, // s_get_waveid_in_workgroup s1
        0xBF07_0100, // s_cmp_lg_u32 s0, s1
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE82_0380, // s_mov_b32 s2, 0
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 10,
                threads: [64, 2, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        let l = lower(&Parts {
            crumbs: None,
            linked_cols: None,
            per_lane_only: false,
            console_cf: false,
            target: super::super::Target::ANY,
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();
        validate(&l.dxil);
    }

    // Outside compute or mesh stages there is no thread group: using the
    // wave id in a branch fails with the reason.
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            rsrc2: 0,
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words[..2]
            .iter()
            .chain(&[
                0xBF07_8001, // s_cmp_lg_u32 s1, 0
                0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
                0xBE82_0380, // s_mov_b32 s2, 0
                S_ENDPGM,
            ])
            .flat_map(|w| w.to_le_bytes())
            .collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    let err = lower(&Parts {
        crumbs: None,
        linked_cols: None,
        per_lane_only: false,
        console_cf: false,
        target: super::super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .err()
    .unwrap();
    assert!(
        matches!(
            err,
            crate::ShaderError::Unsupported {
                what: "s_get_waveid_in_workgroup outside compute",
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn sample_coverage_input_lowers_and_validates() {
    use super::SigElement;
    // SPI_PS_INPUT_ADDR bit 14 loads the sample coverage mask into v0.
    let words = [
        0x7E00_0D00, // v_cvt_f32_u32 v0, v0
        0xF800_180F,
        0x0000_0000, // exp mrt0 v0, v0, v0, v0 done vm
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            rsrc2: 0,
            inputs: vec![],
            input_addr: 1 << 14,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    let l = lower(&Parts {
        crumbs: None,
        linked_cols: None,
        per_lane_only: false,
        console_cf: false,
        target: super::super::Target::ANY,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![target],
        prims: vec![],
        mesh_stride: 0,
    })
    .unwrap();
    validate(&l.dxil);
}

#[test]
fn s_movrel_lowering() {
    // 1. s_movrels_b32 with static M0
    let static_rels = [
        0xBE84_03FF, // s_mov_b32 s4, 42
        42,
        0xBE85_03FF, // s_mov_b32 s5, 99
        99,
        0xBEFC_0381, // s_mov_b32 m0, 1
        0xBE80_2E04, // s_movrels_b32 s0, s4 (reads s[4 + 1] = s5)
        0xBE86_0300, // s_mov_b32 s6, s0
        S_ENDPGM,
    ];
    lowers(&static_rels).unwrap();

    // 2. s_movrels_b32 with dynamic M0
    let dynamic_rels = [
        0xBE84_03FF, // s_mov_b32 s4, 42
        42,
        0xBE81_0381, // s_mov_b32 s1, 1
        0x80FC_8101, // s_add_u32 m0, s1, 1
        0xBE80_2E04, // s_movrels_b32 s0, s4 (reads s[4 + m0])
        0xBE86_0300, // s_mov_b32 s6, s0
        S_ENDPGM,
    ];
    lowers(&dynamic_rels).unwrap();

    // 3. s_movreld_b32 with static M0 followed by readback
    let static_reld = [
        0xBE81_03FF, // s_mov_b32 s1, 77
        77,
        0xBEFC_0382, // s_mov_b32 m0, 2
        0xBE84_3001, // s_movreld_b32 s4, s1 (writes s[4 + 2] = s6)
        0xBE80_0306, // s_mov_b32 s0, s6
        S_ENDPGM,
    ];
    lowers(&static_reld).unwrap();

    // 4. s_movreld_b32 with dynamic M0 followed by readback
    let dynamic_reld = [
        0xBE81_03FF, // s_mov_b32 s1, 88
        88,
        0xBE82_0382, // s_mov_b32 s2, 2
        0x80FC_8002, // s_add_u32 m0, s2, 0
        0xBE84_3001, // s_movreld_b32 s4, s1 (writes s[4 + m0])
        0xBE80_0306, // s_mov_b32 s0, s6
        S_ENDPGM,
    ];
    lowers(&dynamic_reld).unwrap();

    // 5. Out-of-bounds M0 offsets (static & dynamic) clamp cleanly to 0 / no-op
    let oob_rels = [
        0xBE84_03FF, // s_mov_b32 s4, 42
        42,
        0xBEFC_03FF, // s_mov_b32 m0, 200 (out of SGPR bounds)
        200,
        0xBE80_2E04, // s_movrels_b32 s0, s4 (clamped to 0)
        0xBE86_0300, // s_mov_b32 s6, s0
        S_ENDPGM,
    ];
    lowers(&oob_rels).unwrap();
}

/// Lowers a multi-thread compute shader storing `v2` at `v0 * 4` in a raw
/// UAV at heap index 0 (table at s0).
fn lower_uav_cs(body: &[u32], wave64: bool) -> Result<Lowered, crate::ShaderError> {
    let mut words = vec![
        0xBE81_0380, // s_mov_b32 s1, 0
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
    let layout = vec![root(RootType::Table, 0, 0)];
    let used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let threads = if wave64 { [64, 1, 1] } else { [32, 1, 1] };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads,
        }),
        code,
    };
    let p = ir::build(&native.code, wave64, 8).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        per_lane_only: false,
        console_cf: false,
        target: super::super::Target::ANY,
        linked_cols: None,
        crumbs: None,
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
}

#[test]
fn issue_1498_wave64_divergent_loop_mask_ballots_after_loop() {
    // Exact #1498 Wave64 64-thread repro: every lane exits on iteration v0 + 1,
    // reconverges, and counts the exit mask s[10:11].
    let body = [
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE8A_0480, // s_mov_b64 s[10:11], 0
        0x4E02_0281, // loop: v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0x888A_0A6A, // s_or_b64 s[10:11], vcc, s[10:11]
        0x8AFE_0A7E, // s_andn2_b64 exec, exec, s[10:11]
        0xBF89_FFFB, // s_cbranch_execnz loop
        0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
        0xBE89_100A, // s_bcnt1_i32_b64 s9, s[10:11]
        0x7E04_0209, // v_mov_b32 v2, s9
    ];
    let mut lowered = lower_uav_cs(&body, true).expect("wave64 #1498 lowers");
    assert!(lowered.wave_ops);
    // IR block 0 = preheader, block 1 = loop, block 2 = post-loop reconvergence.
    assert_eq!(
        lowered.ballot_ir_blocks,
        vec![2],
        "ballot must be emitted after the loop (block 2), not inside (block 1)"
    );
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut lowered.dxil)
            .expect("DXIL validation failed for wave64 #1498");
    }
}

#[test]
fn divergent_loop_mask_read_inside_loop_or_narrowed_branch_is_refused() {
    // 1. Reading the divergent-loop accumulated mask s10 INSIDE the loop.
    let read_inside_loop = [
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0x4E02_0281, // loop: v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
        0x880A_0A6A, // s_or_b32 s10, vcc_lo, s10
        0xBE89_0F0A, // s_bcnt1_i32_b32 s9, s10 (inside divergent loop!)
        0x7E04_0209, // v_mov_b32 v2, s9
        0x8A7E_0A7E, // s_andn2_b32 exec_lo, exec_lo, s10
        0xBF89_FFF9, // s_cbranch_execnz loop
        0x887E_0A7E, // s_or_b32 exec_lo, exec_lo, s10
    ];
    match lower_uav_cs(&read_inside_loop, false) {
        Err(crate::ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a lane mask holding lanes elsewhere read as data");
        }
        Ok(_) => panic!("must refuse mask read inside divergent loop"),
        Err(e) => panic!("unexpected error: {e}"),
    }

    // 2. Reading the divergent-loop accumulated mask s10 under a narrowed
    // EXEC subset after the loop.
    let read_under_narrowed_exec = [
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0x4E02_0281, // loop: v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
        0x880A_0A6A, // s_or_b32 s10, vcc_lo, s10
        0x8A7E_0A7E, // s_andn2_b32 exec_lo, exec_lo, s10
        0xBF89_FFFB, // s_cbranch_execnz loop
        0x887E_0A7E, // s_or_b32 exec_lo, exec_lo, s10
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0 (v0 < 16)
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0xBF88_0002, // s_cbranch_execz -> skip (+2 dwords)
        0xBE89_0F0A, // s_bcnt1_i32_b32 s9, s10 (under narrowed EXEC!)
        0x7E04_0209, // v_mov_b32 v2, s9
        0x887E_0C7E, // skip: s_or_b32 exec_lo, exec_lo, s12
    ];
    match lower_uav_cs(&read_under_narrowed_exec, false) {
        Err(crate::ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a lane mask holding lanes elsewhere read as data");
        }
        Ok(_) => panic!("must refuse mask read under narrowed EXEC"),
        Err(e) => panic!("unexpected error: {e}"),
    }

    // 3. Reading a non-loop s_not mask inside a narrowed branch where inactive
    // lanes hold 1 bits.
    let read_s_not_narrowed = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0 (v0 < 16)
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0xBF88_0003, // s_cbranch_execz -> skip (+3 dwords)
        0xBE8A_076A, // s_not_b32 s10, vcc_lo (sets bits >= 16!)
        0xBE89_0F0A, // s_bcnt1_i32_b32 s9, s10
        0x7E04_0209, // v_mov_b32 v2, s9
        0x887E_0C7E, // skip: s_or_b32 exec_lo, exec_lo, s12
    ];
    match lower_uav_cs(&read_s_not_narrowed, false) {
        Err(crate::ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a lane mask holding lanes elsewhere read as data");
        }
        Ok(_) => panic!("must refuse s_not mask read in narrowed branch"),
        Err(e) => panic!("unexpected error: {e}"),
    }

    // 4. Loop inside `if (v0 < 16)` where s10 was initialized to 1 BEFORE
    // the `if` (holding bit 0, and could hold bits from outside), and read
    // inside `if (v0 < 16)` after the loop -> refuses.
    let pre_if_nonzero_init = [
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0 (v0 < 16)
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0xBF88_0009, // s_cbranch_execz -> after_if (+9 dwords)
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0x4E02_0281, // loop: v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
        0x880A_0A6A, // s_or_b32 s10, vcc_lo, s10
        0x8A7E_0A7E, // s_andn2_b32 exec_lo, exec_lo, s10
        0xBF89_FFFB, // s_cbranch_execnz loop
        0x887E_0A7E, // s_or_b32 exec_lo, exec_lo, s10
        0xBE89_0F0A, // s_bcnt1_i32_b32 s9, s10 (still inside v0 < 16!)
        0x7E04_0209, // v_mov_b32 v2, s9
        0x887E_0C7E, // after_if: s_or_b32 exec_lo, exec_lo, s12
    ];
    match lower_uav_cs(&pre_if_nonzero_init, false) {
        Err(crate::ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a lane mask holding lanes elsewhere read as data");
        }
        Ok(_) => panic!("must refuse mask holding -1 bits from outside narrowed if"),
        Err(e) => panic!("unexpected error: {e}"),
    }
}

#[test]
fn divergent_loop_with_inner_if_accumulated_mask_ballots_after_loop() {
    // Variant 2A: s12 is initialized to 0, updated inside a divergent `if`
    // inside a divergent loop, and counted after the loop reconverges.
    let body = [
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE8C_0380, // s_mov_b32 s12, 0
        // loop (block 1):
        0x7D84_0282, // v_cmp_eq_u32 vcc_lo, 2, v1
        0x880C_0C6A, // s_or_b32 s12, vcc_lo, s12 (wait: let's also have an inner if!)
        0xBE8E_3C6A, // s_and_saveexec_b32 s14, vcc_lo
        0xBF88_0001, // s_cbranch_execz -> merge (+1 dword)
        0x880C_0C7E, // s_or_b32 s12, exec_lo, s12
        0x887E_0E7E, // merge: s_or_b32 exec_lo, exec_lo, s14
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
        0x880A_0A6A, // s_or_b32 s10, vcc_lo, s10
        0x8A7E_0A7E, // s_andn2_b32 exec_lo, exec_lo, s10
        0xBF89_FFF5, // s_cbranch_execnz loop (-11 dwords)
        // after loop:
        0x887E_0A7E, // s_or_b32 exec_lo, exec_lo, s10
        0xBE89_0F0C, // s_bcnt1_i32_b32 s9, s12
        0x7E04_0209, // v_mov_b32 v2, s9
    ];
    let mut lowered = lower_uav_cs(&body, false).expect("inner-if loop mask lowers");
    assert!(lowered.wave_ops);
    assert_eq!(lowered.ballot_ir_blocks.len(), 1);
    // Post-loop block is block 4 (0=entry, 1=loop_hdr, 2=inner_then, 3=inner_merge, 4=post_loop).
    assert_eq!(lowered.ballot_ir_blocks[0], 4);
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut lowered.dxil)
            .expect("DXIL validation failed for inner-if loop mask");
    }
}

#[test]
fn permlane16_lowers() {
    let words = [
        // v_permlanex16_b32 v2, v0, s0, s1 (VOP3 opcode 0x378)
        0xD778_0002,
        (1 << 18) | 0x100,
        S_ENDPGM,
    ];
    lowers_with(&words, 0).expect("v_permlanex16_b32 should lower");
}

/// A view table at s0 (the output UAV) and, for [`numeric_mask_select`],
/// two root constants at s2..s3: a lane mask the title passes as data.
fn mask_data_layout() -> (Vec<RootParam>, Vec<UsedResource>) {
    let mut constants = root(RootType::Constants, 2, 1);
    constants.sgprs = 2;
    (
        vec![root(RootType::Table, 0, 0), constants],
        vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
    )
}

/// `v_cndmask_b32 v3, v1, v2, s[2:3]` on a mask no compare wrote (a root
/// constant), stored per lane.
fn numeric_mask_select() -> Vec<u32> {
    vec![
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0200,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], null
        0x7E02_028B, // v_mov_b32 v1, 11
        0x7E04_029D, // v_mov_b32 v2, 29
        0xD501_0003,
        0x000A_0501, // v_cndmask_b32_e64 v3, v1, v2, s[2:3]
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0xE070_1000,
        0x8002_0304, // buffer_store_dword v3, v4, s[8:11], 0 offen
        S_ENDPGM,
    ]
}

#[test]
fn compute_selects_on_a_lane_mask_held_as_data() {
    // Compute: lane n is console lane n, so the lane tests its own bit
    // of the number (both dwords in wave64).
    for wave64 in [false, true] {
        let (layout, used) = mask_data_layout();
        let l = lower_wave(&numeric_mask_select(), layout, used, wave64)
            .unwrap_or_else(|e| panic!("wave64 {wave64}: {e}"));
        assert!(
            l.wave_ops,
            "wave64 {wave64}: the lane index is a wave operation"
        );
    }
}

#[test]
fn compute_carries_in_from_a_lane_mask_held_as_data() {
    for wave64 in [false, true] {
        let mut words = numeric_mask_select();
        // v_add_co_ci_u32_e64 v3, null, v1, v2, s[2:3]
        words[5] = 0xD528_7D03;
        let (layout, used) = mask_data_layout();
        let l = lower_wave(&words, layout, used, wave64)
            .unwrap_or_else(|e| panic!("wave64 {wave64}: {e}"));
        assert!(
            l.wave_ops,
            "wave64 {wave64}: the lane index is a wave operation"
        );
    }
}
