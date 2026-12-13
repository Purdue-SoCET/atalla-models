//! Instruction decode: mirrors `misc/opcode_table.py` and `components/decode.py`.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ty {
    R,
    I,
    BR,
    M,
    MI,
    VV,
    VI,
    VMV,
    VMS,
    VM,
    SDMA,
    VTS,
    MTS,
    STM,
    VS,
    Unknown,
}

pub mod op {
    pub const ADD_S: u8 = 0x01;
    pub const SUB_S: u8 = 0x02;
    pub const MUL_S: u8 = 0x03;
    pub const DIV_S: u8 = 0x04;
    pub const MOD_S: u8 = 0x05;
    pub const OR_S: u8 = 0x06;
    pub const AND_S: u8 = 0x07;
    pub const XOR_S: u8 = 0x08;
    pub const SLL_S: u8 = 0x09;
    pub const SRL_S: u8 = 0x0A;
    pub const SRA_S: u8 = 0x0B;
    pub const SLT_S: u8 = 0x0C;
    pub const SLTU_S: u8 = 0x0D;
    pub const BFTS_S: u8 = 0x0E;
    pub const ADD_BF: u8 = 0x0F;
    pub const SUB_BF: u8 = 0x10;
    pub const MUL_BF: u8 = 0x11;
    pub const RCP_BF: u8 = 0x12;
    pub const SLT_BF: u8 = 0x13;
    pub const SQRT_BF: u8 = 0x14;
    pub const STBF_S: u8 = 0x15;
    pub const ADDI_S: u8 = 0x16;
    pub const SUBI_S: u8 = 0x17;
    pub const MULI_S: u8 = 0x18;
    pub const DIVI_S: u8 = 0x19;
    pub const MODI_S: u8 = 0x1A;
    pub const ORI_S: u8 = 0x1B;
    pub const ANDI_S: u8 = 0x1C;
    pub const XORI_S: u8 = 0x1D;
    pub const SLLI_S: u8 = 0x1E;
    pub const SRLI_S: u8 = 0x1F;
    pub const SRAI_S: u8 = 0x20;
    pub const SLTI_S: u8 = 0x21;
    pub const SLTUI_S: u8 = 0x22;
    pub const BEQ_S: u8 = 0x23;
    pub const BNE_S: u8 = 0x24;
    pub const BLT_S: u8 = 0x25;
    pub const BGE_S: u8 = 0x26;
    pub const BGT_S: u8 = 0x27;
    pub const BLE_S: u8 = 0x28;
    pub const LW_S: u8 = 0x29;
    pub const SW_S: u8 = 0x2A;
    pub const LHW_S: u8 = 0x2B;
    pub const SHW_S: u8 = 0x2C;
    pub const JAL: u8 = 0x2D;
    pub const JALR: u8 = 0x2E;
    pub const LI_S: u8 = 0x2F;
    pub const LUI_S: u8 = 0x30;
    pub const NOP_S: u8 = 0x31;
    pub const HALT_S: u8 = 0x32;
    pub const ADD_VV: u8 = 0x33;
    pub const SUB_VV: u8 = 0x34;
    pub const MUL_VV: u8 = 0x35;
    pub const GEMM_VV: u8 = 0x36;
    pub const EXPI_VI: u8 = 0x37;
    pub const LW_VI: u8 = 0x38;
    pub const RSUM_VI: u8 = 0x39;
    pub const RMIN_VI: u8 = 0x3A;
    pub const RMAX_VI: u8 = 0x3B;
    pub const MGT_MVV: u8 = 0x3C;
    pub const MLT_MVV: u8 = 0x3D;
    pub const MEQ_MVV: u8 = 0x3E;
    pub const MNEQ_MVV: u8 = 0x3F;
    pub const MGT_MVS: u8 = 0x40;
    pub const MLT_MVS: u8 = 0x41;
    pub const MEQ_MVS: u8 = 0x42;
    pub const MNEQ_MVS: u8 = 0x43;
    pub const VREG_LD: u8 = 0x44;
    pub const VREG_ST: u8 = 0x45;
    pub const SCPAD_LD: u8 = 0x46;
    pub const SCPAD_ST: u8 = 0x47;
    pub const VMOV_VTS: u8 = 0x48;
    pub const MV_MTS: u8 = 0x49;
    pub const MV_STM: u8 = 0x4A;
    pub const ADD_VS: u8 = 0x4B;
    pub const SUB_VS: u8 = 0x4C;
    pub const MUL_VS: u8 = 0x4D;
}

/// (mnemonic, type) for a 7-bit opcode; `None` is Python's "unknown".
pub fn opcode_info(opc: u8) -> Option<(&'static str, Ty)> {
    use Ty::*;
    const R_NAMES: [&str; 21] = [
        "add.s", "sub.s", "mul.s", "div.s", "mod.s", "or.s", "and.s", "xor.s", "sll.s", "srl.s",
        "sra.s", "slt.s", "sltu.s", "bfts.s", "add.bf", "sub.bf", "mul.bf", "rcp.bf", "slt.bf",
        "sqrt.bf", "stbf.s",
    ];
    const I_NAMES: [&str; 13] = [
        "addi.s", "subi.s", "muli.s", "divi.s", "modi.s", "ori.s", "andi.s", "xori.s", "slli.s",
        "srli.s", "srai.s", "slti.s", "sltui.s",
    ];
    const BR_NAMES: [&str; 6] = ["beq.s", "bne.s", "blt.s", "bge.s", "bgt.s", "ble.s"];
    const M_NAMES: [&str; 4] = ["lw.s", "sw.s", "lhw.s", "shw.s"];
    Some(match opc {
        0x01..=0x15 => (R_NAMES[(opc - 0x01) as usize], R),
        0x16..=0x22 => (I_NAMES[(opc - 0x16) as usize], I),
        0x23..=0x28 => (BR_NAMES[(opc - 0x23) as usize], BR),
        0x29..=0x2C => (M_NAMES[(opc - 0x29) as usize], M),
        0x2D => ("jal", MI),
        0x2E => ("jalr", I),
        0x2F => ("li.s", MI),
        0x30 => ("lui.s", MI),
        0x31 => ("nop.s", R),
        0x32 => ("halt.s", R),
        0x33 => ("add.vv", VV),
        0x34 => ("sub.vv", VV),
        0x35 => ("mul.vv", VV),
        0x36 => ("gemm.vv", VV),
        0x37 => ("expi.vi", VI),
        0x38 => ("lw.vi", VI),
        0x39 => ("rsum.vi", VI),
        0x3A => ("rmin.vi", VI),
        0x3B => ("rmax.vi", VI),
        0x3C => ("mgt.mvv", VMV),
        0x3D => ("mlt.mvv", VMV),
        0x3E => ("meq.mvv", VMV),
        0x3F => ("mneq.mvv", VMV),
        0x40 => ("mgt.mvs", VMS),
        0x41 => ("mlt.mvs", VMS),
        0x42 => ("meq.mvs", VMS),
        0x43 => ("mneq.mvs", VMS),
        0x44 => ("vreg.ld", VM),
        0x45 => ("vreg.st", VM),
        0x46 => ("scpad.ld", SDMA),
        0x47 => ("scpad.st", SDMA),
        0x48 => ("vmov.vts", VTS),
        0x49 => ("mv.mts", MTS),
        0x4A => ("mv.stm", STM),
        0x4B => ("add.vs", VS),
        0x4C => ("sub.vs", VS),
        0x4D => ("mul.vs", VS),
        _ => return None,
    })
}

/// Retire buckets, in `RETIRED_BUCKET_NAMES` order.
pub const BUCKETS: [&str; 8] = [
    "branch_control",
    "sdma",
    "scalar_mem",
    "scalar_alu",
    "vector_mem",
    "vector_alu",
    "gemm_systolic",
    "move_convert",
];

pub fn retire_bucket(opc: u8, ty: Ty) -> usize {
    use op::*;
    match opc {
        SCPAD_LD | SCPAD_ST => 1,
        HALT_S | JAL | JALR => 0,
        _ if ty == Ty::BR => 0,
        LW_S | SW_S | LHW_S | SHW_S => 2,
        VREG_LD | VREG_ST => 4,
        GEMM_VV | LW_VI => 6,
        STBF_S | BFTS_S | VMOV_VTS | MV_MTS | MV_STM => 7,
        _ => match ty {
            Ty::VV | Ty::VI | Ty::VS | Ty::VMV | Ty::VMS => 5,
            _ => 3,
        },
    }
}

/// One decoded 40-bit instruction. Field names follow the bit positions, so a
/// field means different things per type (see `decode.py`):
/// `f7` = bits 14:7 (rd / vd / rs1-rd1), `f15` = bits 22:15 (rs1 / vs1 / rs2 of
/// SDMA), `f23` = bits 30:23 (rs2 / vs2 / rs1 of VS,VMS / imm of VI / rs3 of SDMA).
#[derive(Clone, Copy, Debug)]
pub struct Inst {
    pub opc: u8,
    pub ty: Ty,
    pub bucket: u8,
    pub f7: u8,
    pub f15: u8,
    pub f23: u8,
    /// Sign-extended immediate, already scaled like Python (BR and jal: x5).
    pub imm: i64,
    /// VV/VS/VI/VMV/VMS predicate register (bits 34:31).
    pub mask: u8,
    /// BR post-increment (bits 13:7).
    pub incr: u8,
    /// VM: lanes - 1 (bits 35:31) and scratchpad id (bits 37:36).
    pub num_cols: u8,
    pub sid: u8,
    /// bits 10:7 (vmd) and 18:15 (vms).
    pub vmd: u8,
    pub vms: u8,
}

#[inline]
fn bits(x: u64, hi: u32, lo: u32) -> u64 {
    (x >> lo) & ((1u64 << (hi - lo + 1)) - 1)
}

#[inline]
fn sext(v: u64, n: u32) -> i64 {
    let sign = 1u64 << (n - 1);
    (v & (sign - 1)) as i64 - (v & sign) as i64
}

pub fn decode(raw: u64) -> Inst {
    let opc = bits(raw, 6, 0) as u8;
    let ty = opcode_info(opc).map(|x| x.1).unwrap_or(Ty::Unknown);
    let imm = match ty {
        Ty::I | Ty::M => sext(bits(raw, 34, 23), 12),
        Ty::BR => sext((bits(raw, 14, 14) << 9) | bits(raw, 39, 31), 10) * 5,
        Ty::MI => {
            let v = sext(bits(raw, 39, 15), 25);
            if opc == op::JAL {
                v * 5
            } else {
                v
            }
        }
        Ty::VI => bits(raw, 30, 23) as i64,
        _ => 0,
    };
    Inst {
        opc,
        ty,
        bucket: retire_bucket(opc, ty) as u8,
        f7: bits(raw, 14, 7) as u8,
        f15: bits(raw, 22, 15) as u8,
        f23: bits(raw, 30, 23) as u8,
        imm,
        mask: bits(raw, 34, 31) as u8,
        incr: bits(raw, 13, 7) as u8,
        num_cols: bits(raw, 35, 31) as u8,
        sid: bits(raw, 37, 36) as u8,
        vmd: bits(raw, 10, 7) as u8,
        vms: bits(raw, 18, 15) as u8,
    }
}

/// Split a 160-bit packet (40 hex digits) into its four slots; slot 0 is the
/// most significant 40 bits.
pub fn decode_packet(hex40: &str) -> [Inst; 4] {
    let mut out = [decode(0); 4];
    for (i, slot) in out.iter_mut().enumerate() {
        let raw = u64::from_str_radix(&hex40[i * 10..(i + 1) * 10], 16).unwrap_or(0);
        *slot = decode(raw);
    }
    out
}
