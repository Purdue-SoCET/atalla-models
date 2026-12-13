//! Execute loop: mirrors `functional_sim/src/functional_sim.py::run` and the
//! units it calls (scalar ALU, vector lanes, systolic array, scratchpad DMA).
//!
//! Behaviour that looks odd is copied from the Python model on purpose and is
//! marked "Python:" so the two can be diffed output-for-output.

use crate::decode::{decode_packet, op, opcode_info, Inst, Ty, BUCKETS};
use crate::mem::Memory;
use crate::pyfmt::{np_float32, py_float};
use std::collections::HashMap;
use std::fmt::Write as _;

const VL: usize = 32;
const SLOTS: usize = 32;
const PACKET_LEN: usize = 4;
const PC_INC: i64 = (PACKET_LEN * 5) as i64;
const GEMM_CFG_BASE: i64 = 0x0008_0000;
const SPILL_BELOW: u32 = 768;
const GMEM_BF16_VECTOR_BASE: u32 = 0x1000;

type V = [f32; VL];

/// Round an f32 to BF16 (top 16 bits), ties to even, exactly as `bf16_round`.
#[inline(always)]
fn q(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits(u.wrapping_add(0x7FFF + ((u >> 16) & 1)) & 0xFFFF_0000)
}

/// Python `struct.pack('<f', x)`: a finite double that rounds to infinity in
/// float32 raises OverflowError instead of saturating.
#[inline(always)]
fn pack_f32(x: f64) -> Result<f32, String> {
    let r = x as f32;
    if r.is_infinite() && x.is_finite() {
        return Err("float too large to pack with f format".into());
    }
    Ok(r)
}

/// Python moves float32 values through a Python float (a double) at several
/// points (`struct.unpack`, `float(x)`), which turns a signalling NaN into a
/// quiet one. Rust keeps the bits, so those points quiet explicitly.
#[inline(always)]
fn quiet(x: f32) -> f32 {
    if x.is_nan() {
        f32::from_bits(x.to_bits() | 0x0040_0000)
    } else {
        x
    }
}

#[inline(always)]
fn bf16_to_f32(h: u16) -> f32 {
    quiet(f32::from_bits((h as u32) << 16))
}

/// Scratchpad cell provenance; only matters for the Python-style dump.
#[derive(Clone, Copy, PartialEq)]
enum Cell {
    Empty,
    PyFloat,
    NpFloat32,
}

struct Scratchpad {
    /// `[bank][slot]`
    val: [[f32; SLOTS]; VL],
    kind: [[Cell; SLOTS]; VL],
}

impl Scratchpad {
    fn new() -> Self {
        Scratchpad { val: [[0.0; SLOTS]; VL], kind: [[Cell::Empty; SLOTS]; VL] }
    }

    fn dump(&self) -> String {
        let mut s = String::new();
        for b in 0..VL {
            let cells: Vec<String> = (0..SLOTS)
                .map(|sl| match self.kind[b][sl] {
                    Cell::Empty => "''".to_string(),
                    Cell::PyFloat => py_float(self.val[b][sl] as f64),
                    Cell::NpFloat32 => np_float32(self.val[b][sl]),
                })
                .collect();
            let _ = writeln!(s, "Bank {}: [{}]", b, cells.join(", "));
        }
        s
    }
}

#[derive(Default)]
pub struct Counters {
    pub flops_scalar: u64,
    pub flops_vector: u64,
    pub flops_matmul: u64,
    pub bytes_loaded: [u64; 2],
    pub bytes_stored: [u64; 2],
    pub asm_instructions: u64,
    pub packets_static_total: u64,
    pub packets_static_non_nop: u64,
    pub packet_slots_total: u64,
    pub packet_slots_filled: u64,
    pub packet_slots_total_non_nop_packets: u64,
    pub packets_executed: u64,
    pub packets_executed_non_nop: u64,
    pub packet_slots_executed: u64,
    pub packet_slots_executed_filled: u64,
    pub packet_slots_executed_non_nop_packets: u64,
    pub retired: [u64; 8],
    pub by_opcode: Vec<u64>,
    /// Opcodes in first-retired order (Python dict insertion order).
    pub opcode_order: Vec<u8>,
}

struct Packet {
    inst: [Inst; PACKET_LEN],
    filled: u8,
}

pub struct Sim {
    pub mem: Memory,
    pub sregs: [u32; 256],
    pub mregs: [u32; 16],
    vregs: Box<[V; 256]>,
    sp: [Box<Scratchpad>; 2],
    /// Systolic weights, stored by column: `gw[col][k]` is Python `gemm_weights[k, col]`.
    gw: Box<[V; VL]>,
    num_weights: usize,
    weight_tile: usize,
    packets: Vec<Packet>,
    pc_dense: Vec<u32>,
    pc_sparse: HashMap<i64, u32>,
    pub c: Counters,
    pub pc: i64,
}

const NO_PACKET: u32 = u32::MAX;

impl Sim {
    pub fn new(mem: Memory) -> Sim {
        let mut packets = Vec::with_capacity(mem.instr.len());
        let mut pc_sparse = HashMap::new();
        let max_pc = mem.instr.iter().map(|e| e.0).filter(|a| (0..1 << 28).contains(a)).max();
        let mut pc_dense = vec![NO_PACKET; max_pc.map(|m| m as usize + 1).unwrap_or(0)];
        let mut c = Counters { by_opcode: vec![0; 128], ..Default::default() };
        for (addr, hex) in &mem.instr {
            let inst = decode_packet(hex);
            let filled = inst.iter().filter(|i| i.opc != op::NOP_S).count() as u8;
            c.packets_static_total += 1;
            c.packet_slots_total += PACKET_LEN as u64;
            c.packet_slots_filled += filled as u64;
            if filled > 0 {
                c.packets_static_non_nop += 1;
                c.packet_slots_total_non_nop_packets += PACKET_LEN as u64;
            }
            let idx = packets.len() as u32;
            if (0..pc_dense.len() as i64).contains(addr) {
                pc_dense[*addr as usize] = idx;
            } else {
                pc_sparse.insert(*addr, idx);
            }
            packets.push(Packet { inst, filled });
        }
        // Python: weight-tile width comes from the env override, else from the
        // GEMM cfg block (K_tiles at +32, tile at +36).
        let mut weight_tile = std::env::var("FUNCTIONAL_SIM_GEMM_WEIGHT_TILE")
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0);
        if weight_tile <= 0 {
            let k_tiles = mem.read_data(GEMM_CFG_BASE + 32);
            let tile = mem.read_data(GEMM_CFG_BASE + 36);
            weight_tile = if k_tiles <= 1 || tile == 0 || tile > 32 { 0 } else { tile as i64 };
        }
        let mut mregs = [0u32; 16];
        mregs[0] = 0xFFFF_FFFF;
        Sim {
            mem,
            sregs: [0; 256],
            mregs,
            vregs: vec![[0.0f32; VL]; 256].into_boxed_slice().try_into().ok().unwrap(),
            sp: [Box::new(Scratchpad::new()), Box::new(Scratchpad::new())],
            gw: Box::new([[0.0; VL]; VL]),
            num_weights: 0,
            weight_tile: weight_tile.max(0) as usize,
            packets,
            pc_dense,
            pc_sparse,
            c,
            pc: 0,
        }
    }

    /// Stack setup used by `atalla-graph/run_graph.py::_run_emulator`.
    pub fn graph_stack(&mut self) {
        let top = self.mem.max_data_addr().unwrap_or(0);
        let base = ((top + 0x1000) & !0xFFF) + 0x1000;
        self.sw(2, base as u32);
        self.sw(33, (base + 0x1000) as u32);
    }

    #[inline(always)]
    fn sr(&self, r: u8) -> u32 {
        // x0 is never written, so it always reads 0.
        self.sregs[r as usize]
    }

    #[inline(always)]
    pub fn sw(&mut self, r: u8, v: u32) {
        if r != 0 {
            self.sregs[r as usize] = v;
        }
    }

    #[inline(always)]
    fn vw(&mut self, r: u8, v: V) {
        if r != 0 {
            self.vregs[r as usize] = v;
        }
    }

    #[inline(always)]
    fn merge(&mut self, vd: u8, new: &V, mask: u32) {
        if vd == 0 {
            return;
        }
        let old = &mut self.vregs[vd as usize];
        for i in 0..VL {
            if (mask >> i) & 1 == 1 {
                old[i] = new[i];
            }
        }
    }

    #[inline]
    fn find_packet(&self, pc: i64) -> Option<usize> {
        let idx = if pc >= 0 && (pc as usize) < self.pc_dense.len() {
            self.pc_dense[pc as usize]
        } else {
            *self.pc_sparse.get(&pc).unwrap_or(&NO_PACKET)
        };
        if idx == NO_PACKET {
            None
        } else {
            Some(idx as usize)
        }
    }

    /// Run until `halt.s`. Returns the number of packets executed.
    pub fn run(&mut self, max_packets: u64) -> Result<u64, String> {
        let mut pc = self.pc;
        let mut halt = false;
        while !halt {
            let Some(pi) = self.find_packet(pc) else {
                // Python: a missing packet decodes to opcode 0 ("unknown") and raises.
                return Err(format!("Unknown mnemonic: unknown (no packet at pc=0x{pc:08X})"));
            };
            let filled = self.packets[pi].filled as u64;
            self.c.packets_executed += 1;
            self.c.packet_slots_executed += PACKET_LEN as u64;
            self.c.packet_slots_executed_filled += filled;
            if filled > 0 {
                self.c.packets_executed_non_nop += 1;
                self.c.packet_slots_executed_non_nop_packets += PACKET_LEN as u64;
            }
            let mut br: Option<i64> = None;
            for slot in 0..PACKET_LEN {
                let inst = self.packets[pi].inst[slot];
                if inst.opc == op::NOP_S {
                    continue;
                }
                let o = (inst.opc & 0x7F) as usize;
                if self.c.by_opcode[o] == 0 {
                    self.c.opcode_order.push(inst.opc);
                }
                self.c.by_opcode[o] += 1;
                self.c.asm_instructions += 1;
                self.c.retired[inst.bucket as usize] += 1;
                self.exec(&inst, pc, &mut br, &mut halt)
                    .map_err(|e| format!("pc=0x{pc:08X} slot {slot}: {e}"))?;
            }
            pc = match br {
                Some(t) => t,
                None => pc + PC_INC,
            };
            if self.c.packets_executed >= max_packets && !halt {
                self.pc = pc;
                return Err(format!("packet limit {max_packets} reached without halt.s"));
            }
        }
        self.pc = pc;
        Ok(self.c.packets_executed)
    }

    #[inline(always)]
    fn exec(&mut self, inst: &Inst, pc: i64, br: &mut Option<i64>, halt: &mut bool) -> Result<(), String> {
        use op::*;
        let (f7, f15, f23) = (inst.f7, inst.f15, inst.f23);
        match inst.opc {
            HALT_S => *halt = true,

            // ---- control ----
            JAL => {
                *br = Some(pc + inst.imm);
                self.sw(f7, (pc + PC_INC) as u32);
            }
            JALR => {
                *br = Some(self.sr(f15) as i64 + inst.imm);
                self.sw(f7, (pc + PC_INC) as u32);
            }
            BEQ_S | BNE_S | BLT_S | BGE_S | BGT_S | BLE_S => {
                // Python: registers hold unsigned 32-bit words, so the compare is unsigned.
                let (a, b) = (self.sr(f15), self.sr(f23));
                let taken = match inst.opc {
                    BEQ_S => a == b,
                    BNE_S => a != b,
                    BLT_S => a < b,
                    BGE_S => a >= b,
                    BGT_S => a > b,
                    _ => a <= b,
                };
                *br = Some(if taken { pc + inst.imm } else { pc + PC_INC });
                self.sw(f15, a.wrapping_add(inst.incr as u32));
            }

            // ---- scalar memory ----
            LW_S => {
                let v = self.mem.read_data(self.sr(f15) as i64 + inst.imm);
                self.sw(f7, v);
            }
            SW_S => {
                let v = self.sr(f7);
                self.mem.write_data(self.sr(f15) as i64 + inst.imm, v);
            }
            LHW_S => {
                let v = self.mem.read_data(self.sr(f15) as i64 + inst.imm);
                self.sw(f7, v << 16);
            }
            SHW_S => {
                let v = self.sr(f7) >> 16;
                self.mem.write_data(self.sr(f15) as i64 + inst.imm, v);
            }

            // ---- vector memory ----
            VREG_LD | VREG_ST => self.vreg_mem(inst)?,

            // ---- scratchpad DMA ----
            SCPAD_LD | SCPAD_ST => self.sdma(inst)?,

            // ---- immediates and moves ----
            LUI_S => self.sw(f7, (inst.imm << 7) as u32),
            LI_S => self.sw(f7, inst.imm as u32),
            MV_MTS => {
                let v = self.mregs[inst.vms as usize];
                self.sw(f7, v);
            }
            MV_STM => self.mregs[inst.vmd as usize] = self.sr(f15),
            STBF_S => {
                // Python: np.float32(<unsigned register value>)
                let v = (self.sr(f15) as f32).to_bits();
                self.sw(f7, v);
            }
            BFTS_S => {
                // Python: np.int32(<python float>) goes through int(), which raises
                // on NaN, infinity, and values outside int32.
                let x = f32::from_bits(self.sr(f15));
                let t = (x as f64).trunc();
                if !x.is_finite() || t < i32::MIN as f64 || t > i32::MAX as f64 {
                    return Err(format!("bfts.s: cannot convert {x} to int32"));
                }
                self.sw(f7, t as i32 as u32);
            }
            VMOV_VTS => {
                let i = f23 as usize;
                if i >= VL {
                    return Err(format!("vmov.vts index {i} out of range"));
                }
                let v = quiet(self.vregs[f15 as usize][i]).to_bits();
                self.sw(f7, v);
            }

            // ---- scalar ALU ----
            ADD_S..=SLTU_S | ADDI_S..=SLTUI_S => {
                let a = self.sr(f15);
                let imm_form = inst.ty == Ty::I;
                // Python: shift counts are the raw int (unsigned register or signed immediate).
                let b_wide: i64 = if imm_form { inst.imm } else { self.sr(f23) as i64 };
                let b = b_wide as u32;
                self.c.flops_scalar += 1;
                let (ai, bi) = (a as i32, b as i32);
                let r: u32 = match inst.opc {
                    ADD_S | ADDI_S => a.wrapping_add(b),
                    SUB_S | SUBI_S => a.wrapping_sub(b),
                    MUL_S | MULI_S => ai.wrapping_mul(bi) as u32,
                    DIV_S | DIVI_S => {
                        if bi == 0 {
                            return Err("INT32 division by zero in ScalarALU".into());
                        }
                        (ai as f64 / bi as f64).trunc() as i32 as u32
                    }
                    MOD_S | MODI_S => {
                        if bi == 0 {
                            return Err("INT32 modulo by zero in ScalarALU".into());
                        }
                        // Python: numpy `%` is floored (sign follows the divisor).
                        let r = ai.wrapping_rem(bi);
                        (if r != 0 && ((r < 0) != (bi < 0)) { r.wrapping_add(bi) } else { r }) as u32
                    }
                    OR_S | ORI_S => a | b,
                    AND_S | ANDI_S => a & b,
                    XOR_S | XORI_S => a ^ b,
                    SLL_S | SLLI_S | SRL_S | SRLI_S => {
                        if b_wide < 0 {
                            return Err(format!("negative shift count {b_wide}"));
                        }
                        if b_wide >= 32 {
                            0
                        } else if matches!(inst.opc, SLL_S | SLLI_S) {
                            a << b_wide
                        } else {
                            a >> b_wide
                        }
                    }
                    SRA_S | SRAI_S => {
                        if !(0..=i32::MAX as i64).contains(&b_wide) {
                            return Err(format!("shift count {b_wide} out of int32 range"));
                        }
                        (ai >> b_wide.min(31)) as u32
                    }
                    SLT_S | SLTI_S => (ai < bi) as u32,
                    SLTU_S | SLTUI_S => (a < b) as u32,
                    _ => unreachable!(),
                };
                self.sw(f7, r);
            }
            ADD_BF | SUB_BF | MUL_BF => {
                // Python: atalla_cc loads BF16 constants as a raw uint16 in the low bits.
                let cv = |u: u32| if u <= 0xFFFF { f32::from_bits(u << 16) } else { f32::from_bits(u) };
                let (a, b) = (cv(self.sr(f15)), cv(self.sr(f23)));
                self.c.flops_scalar += 1;
                let r = match inst.opc {
                    ADD_BF => a as f64 + b as f64,
                    SUB_BF => a as f64 - b as f64,
                    _ => a as f64 * b as f64,
                };
                self.sw(f7, pack_f32(r)?.to_bits());
            }
            RCP_BF => {
                let a = f32::from_bits(self.sr(f15));
                self.c.flops_scalar += 1;
                if a == 0.0 {
                    return Err("BF16 reciprocal of zero".into());
                }
                self.sw(f7, pack_f32(1.0 / a as f64)?.to_bits());
            }
            SQRT_BF => {
                let a = f32::from_bits(self.sr(f15));
                self.c.flops_scalar += 1;
                self.sw(f7, a.sqrt().to_bits());
            }
            SLT_BF => {
                let (a, b) = (f32::from_bits(self.sr(f15)), f32::from_bits(self.sr(f23)));
                self.c.flops_scalar += 1;
                self.sw(f7, (a < b) as u32);
            }

            // ---- vector ALU ----
            ADD_VV | SUB_VV | MUL_VV => {
                let (a, b) = (self.vregs[f15 as usize], self.vregs[f23 as usize]);
                let mut r = [0.0f32; VL];
                match inst.opc {
                    ADD_VV => (0..VL).for_each(|i| r[i] = q(q(a[i]) + q(b[i]))),
                    SUB_VV => (0..VL).for_each(|i| r[i] = q(q(a[i]) - q(b[i]))),
                    _ => (0..VL).for_each(|i| r[i] = q(q(a[i]) * q(b[i]))),
                }
                self.c.flops_vector += VL as u64;
                let mask = self.mregs[inst.mask as usize];
                self.merge(f7, &r, mask);
            }
            ADD_VS | SUB_VS | MUL_VS => {
                let a = self.vregs[f15 as usize];
                let s = q(quiet(f32::from_bits(self.sr(f23))));
                let mut r = [0.0f32; VL];
                match inst.opc {
                    ADD_VS => (0..VL).for_each(|i| r[i] = q(q(a[i]) + s)),
                    SUB_VS => (0..VL).for_each(|i| r[i] = q(q(a[i]) - s)),
                    _ => (0..VL).for_each(|i| r[i] = q(q(a[i]) * s)),
                }
                self.c.flops_vector += VL as u64;
                let mask = self.mregs[inst.mask as usize];
                self.merge(f7, &r, mask);
            }
            GEMM_VV => {
                // out[j] = bf16(sum_k bf16(a[k]) * bf16(G[k, j])). NumPy does this
                // sum in float32 through BLAS. On Apple silicon that is two fused
                // multiply-add accumulators (even k, odd k) added at the end, which
                // is reproduced here; it matched NumPy bit for bit on 9,600 random
                // lanes. Another BLAS may round a near-tie the other way.
                let a = self.vregs[f15 as usize];
                let mut aq = [0.0f32; VL];
                for k in 0..VL {
                    aq[k] = q(a[k]);
                }
                let mut r = [0.0f32; VL];
                for j in 0..VL {
                    let w = &self.gw[j];
                    let (mut e, mut o) = (0.0f32, 0.0f32);
                    for k in (0..VL).step_by(2) {
                        e = aq[k].mul_add(q(w[k]), e);
                        o = aq[k + 1].mul_add(q(w[k + 1]), o);
                    }
                    r[j] = q(e + o);
                }
                self.c.flops_matmul += 2 * (VL * VL) as u64;
                self.vw(f7, r);
            }
            LW_VI => {
                if self.weight_tile > 0 && self.num_weights == self.weight_tile {
                    self.num_weights = 0;
                }
                let src = self.vregs[f15 as usize];
                if self.num_weights < VL {
                    self.gw[self.num_weights] = src;
                    self.num_weights += 1;
                } else {
                    self.gw.copy_within(0..VL - 1, 1);
                    self.gw[0] = src;
                }
            }
            EXPI_VI => {
                let a = self.vregs[f15 as usize];
                let mut r = [0.0f32; VL];
                for i in 0..VL {
                    r[i] = q((q(a[i]) as f64).exp() as f32);
                }
                self.c.flops_vector += VL as u64;
                let mask = self.mregs[inst.mask as usize];
                self.merge(f7, &r, mask);
            }
            RSUM_VI | RMIN_VI | RMAX_VI => {
                let a = self.vregs[f15 as usize];
                let mask = self.mregs[inst.mask as usize];
                self.c.flops_vector += VL as u64;
                let mut any = false;
                let red: f32 = match inst.opc {
                    RSUM_VI => {
                        let mut p = 0.0f32;
                        for i in 0..VL {
                            if (mask >> i) & 1 == 1 {
                                p += q(a[i]);
                                any = true;
                            }
                        }
                        if any { p } else { 0.0 }
                    }
                    RMAX_VI => {
                        let mut cur = f32::NEG_INFINITY;
                        for i in 0..VL {
                            if (mask >> i) & 1 == 1 && q(a[i]) > cur {
                                cur = q(a[i]);
                            }
                        }
                        cur
                    }
                    _ => {
                        let mut cur = f32::INFINITY;
                        for i in 0..VL {
                            if (mask >> i) & 1 == 1 && q(a[i]) < cur {
                                cur = q(a[i]);
                            }
                        }
                        cur
                    }
                };
                // Python `apply_imm_vector_op`: imm[6] broadcasts, imm[5] zero-fills,
                // otherwise the result replaces lane imm[4:0] of vs1. No mask on the write.
                let imm = inst.imm as u32;
                let idx = (imm & 31) as usize;
                let mut r = [0.0f32; VL];
                for i in 0..VL {
                    r[i] = if (imm >> 6) & 1 == 1 {
                        red
                    } else if (imm >> 5) & 1 == 1 {
                        if i == idx { red } else { 0.0 }
                    } else if i == idx {
                        red
                    } else {
                        a[i]
                    };
                }
                self.vw(f7, r);
            }
            MGT_MVV..=MNEQ_MVS => {
                let a = self.vregs[f15 as usize];
                let vs = inst.ty == Ty::VMS;
                let b = if vs { [f32::from_bits(self.sr(f23)); VL] } else { self.vregs[f23 as usize] };
                let mask = self.mregs[inst.mask as usize];
                let old = self.mregs[inst.vmd as usize];
                self.c.flops_vector += VL as u64;
                let mut value = 0u32;
                for i in 0..VL {
                    let hit = match inst.opc {
                        MGT_MVV | MGT_MVS => a[i] > b[i],
                        MLT_MVV | MLT_MVS => a[i] < b[i],
                        MEQ_MVV | MEQ_MVS => a[i] == b[i],
                        _ => a[i] != b[i],
                    };
                    // Python: unmasked lanes take the old predicate bits MSB-first
                    // (`format(old, '032b')`), i.e. lane i keeps old bit 31 - i.
                    let bit = if (mask >> i) & 1 == 1 { hit as u32 } else { (old >> (31 - i)) & 1 };
                    value |= bit << i;
                }
                self.mregs[inst.vmd as usize] = value;
            }
            _ => {
                let name = opcode_info(inst.opc).map(|x| x.0).unwrap_or("unknown");
                return Err(format!("Unknown mnemonic: {name}"));
            }
        }
        Ok(())
    }

    fn vreg_mem(&mut self, inst: &Inst) -> Result<(), String> {
        let load = inst.opc == op::VREG_LD;
        let name = if load { "vreg.ld" } else { "vreg.st" };
        let sid = inst.sid & 3;
        if sid == 2 {
            return Err(format!("Unsupported scratchpad sid for {name}: {sid}"));
        }
        let addr = self.sr(inst.f15);
        let row = self.sr(inst.f23);
        let lanes = (inst.num_cols as usize + 1).min(VL);
        let reg = inst.f7 as usize;
        // Python: rs1 inside [x33 - 768, x33] is a compiler vector spill, and any
        // rs1 >= 0x1000 is a DRAM byte address; both use packed BF16 in GMEM.
        let top = self.sr(33);
        let spill = top >= 0x1000 && (top - SPILL_BELOW..=top).contains(&addr);
        if spill || addr >= GMEM_BF16_VECTOR_BASE {
            if load {
                let mut v = [0.0f32; VL];
                for (i, lane) in v.iter_mut().enumerate().take(lanes) {
                    *lane = bf16_to_f32(self.mem.read_bf16_le(addr.wrapping_add(i as u32 * 2)));
                }
                self.vw(inst.f7, v);
            } else {
                let v = self.vregs[reg];
                for (i, lane) in v.iter().enumerate().take(lanes) {
                    // Truncates to the top 16 bits (no rounding), as Python does.
                    self.mem.write_bf16_le(addr.wrapping_add(i as u32 * 2), (quiet(*lane).to_bits() >> 16) as u16);
                }
            }
            return Ok(());
        }
        if sid == 3 {
            return Err(format!("{name} sid=3 address 0x{addr:08X} is outside the vector spill band"));
        }
        let slot = ((addr as u64 / 64 + row as u64) % SLOTS as u64) as usize;
        if load {
            let sp = &self.sp[sid as usize];
            let mut v = [0.0f32; VL];
            for (bank, lane) in v.iter_mut().enumerate().take(lanes) {
                *lane = sp.val[bank][slot];
            }
            self.vw(inst.f7, v);
        } else {
            let v = self.vregs[reg];
            let sp = &mut self.sp[sid as usize];
            for bank in 0..lanes {
                sp.val[bank][slot] = v[bank];
                sp.kind[bank][slot] = Cell::NpFloat32;
            }
        }
        Ok(())
    }

    fn sdma(&mut self, inst: &Inst) -> Result<(), String> {
        let load = inst.opc == op::SCPAD_LD;
        let meta = self.sr(inst.f23);
        let sid = (meta >> 30) & 3;
        let rows = ((meta >> 25) & 0x1F) as u64 + 1;
        let cols = ((meta >> 20) & 0x1F) as u64 + 1;
        let raw_fc = (meta & 0xF_FFFF) as u64;
        let spad_addr = self.sr(inst.f7);
        let dram = self.sr(inst.f15);
        if sid > 1 {
            return Ok(()); // Python: only sid 0 and 1 do anything.
        }
        if load && sid == 1 {
            // A DMA into SP1 always starts a new weight tile.
            self.num_weights = 0;
        }
        let stride = if raw_fc == 0 {
            cols
        } else {
            if raw_fc + 1 < cols {
                return Err(format!("full_num_cols ({}) must be >= tile_cols ({})", raw_fc + 1, cols));
            }
            raw_fc + 1
        };
        let base_row = spad_addr as u64 / 64;
        let sp = &mut self.sp[sid as usize];
        for i in 0..rows {
            let slot = ((base_row + i) % SLOTS as u64) as usize;
            for j in 0..cols {
                let g = (dram as u64).wrapping_add((i * stride + j) * 2) as u32;
                let bank = j as usize;
                if load {
                    sp.val[bank][slot] = bf16_to_f32(self.mem.read_bf16_le(g));
                    sp.kind[bank][slot] = Cell::PyFloat;
                } else {
                    self.mem.write_bf16_le(g, (quiet(sp.val[bank][slot]).to_bits() >> 16) as u16);
                }
            }
        }
        let bytes = rows * cols * 2;
        if load {
            self.c.bytes_loaded[sid as usize] += bytes;
        } else {
            self.c.bytes_stored[sid as usize] += bytes;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Dumps, byte-for-byte in the Python formats.
    // ------------------------------------------------------------------

    fn regfile_dump(regs: &[u32]) -> String {
        let mut s = String::new();
        for (i, v) in regs.iter().enumerate() {
            if i % 4 == 0 && i != 0 {
                s.push('\n');
            }
            let _ = write!(s, "x{:<2}: 0x{:08X}  ", i, v);
        }
        s
    }

    pub fn sregs_dump(&self) -> String {
        Self::regfile_dump(&self.sregs)
    }

    pub fn mregs_dump(&self) -> String {
        Self::regfile_dump(&self.mregs)
    }

    pub fn vregs_dump(&self) -> String {
        let mut s = String::new();
        for (i, v) in self.vregs.iter().enumerate() {
            let lanes: Vec<String> = v.iter().map(|e| format!("0x{:08X}", e.to_bits())).collect();
            let _ = writeln!(s, "v{:<2}: [{}]", i, lanes.join(", "));
        }
        s
    }

    pub fn scpad_dump(&self, sid: usize) -> String {
        self.sp[sid].dump()
    }

    pub fn inst_dump(&self) -> String {
        let mut s = String::new();
        for opc in &self.c.opcode_order {
            let name = opcode_info(*opc).map(|x| x.0).unwrap_or("unknown");
            let _ = writeln!(s, "{}: {}", name, self.c.by_opcode[*opc as usize]);
        }
        s
    }

    pub fn perf_dump(&self) -> String {
        let c = &self.c;
        let mut s = String::new();
        let mut int = |k: &str, v: u64| {
            let _ = writeln!(s, "{k}: {v}");
        };
        let loaded = c.bytes_loaded[0] + c.bytes_loaded[1];
        let stored = c.bytes_stored[0] + c.bytes_stored[1];
        let flops = c.flops_scalar + c.flops_vector + c.flops_matmul;
        int("flops_total", flops);
        int("flops_scalar", c.flops_scalar);
        int("flops_vector", c.flops_vector);
        int("flops_matmul", c.flops_matmul);
        int("bytes_loaded", loaded);
        int("bytes_loaded_sp0", c.bytes_loaded[0]);
        int("bytes_loaded_sp1", c.bytes_loaded[1]);
        int("bytes_stored", stored);
        int("bytes_stored_sp0", c.bytes_stored[0]);
        int("bytes_stored_sp1", c.bytes_stored[1]);
        let _ = writeln!(s, "bytes_written: {}", py_float(stored as f64));
        let _ = writeln!(s, "bytes_moved: {}", py_float((loaded + stored) as f64));
        let mut int = |k: &str, v: u64| {
            let _ = writeln!(s, "{k}: {v}");
        };
        int("assembly_instructions_executed", c.asm_instructions);
        int("instructions_executed", c.asm_instructions);
        int("packets_static_total", c.packets_static_total);
        int("packets_static_non_nop", c.packets_static_non_nop);
        int("packet_slots_total", c.packet_slots_total);
        int("packet_slots_filled", c.packet_slots_filled);
        int("packet_slots_total_non_nop_packets", c.packet_slots_total_non_nop_packets);
        int("packets_executed", c.packets_executed);
        int("packets_executed_non_nop", c.packets_executed_non_nop);
        int("packet_slots_executed", c.packet_slots_executed);
        int("packet_slots_executed_filled", c.packet_slots_executed_filled);
        int("packet_slots_executed_non_nop_packets", c.packet_slots_executed_non_nop_packets);
        for (i, name) in BUCKETS.iter().enumerate() {
            int(&format!("dyn_retired_{name}"), c.retired[i]);
        }
        let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
        let pct = |a: u64, b: u64| if b > 0 { a as f64 / b as f64 * 100.0 } else { 0.0 };
        let moved = (loaded + stored) as f64;
        let ai = ratio(flops as f64, moved);
        let mut flt = |k: &str, v: f64| {
            let _ = writeln!(s, "{k}: {}", py_float(v));
        };
        flt("arithmetic_intensity", ai);
        flt("arithmetic_intensity_load_store", ai);
        flt("arithmetic_intensity_loads", ratio(flops as f64, loaded as f64));
        flt("packet_slot_utilization_pct", pct(c.packet_slots_filled, c.packet_slots_total));
        flt(
            "packet_slot_utilization_non_nop_packets_pct",
            pct(c.packet_slots_filled, c.packet_slots_total_non_nop_packets),
        );
        flt(
            "packet_slot_utilization_executed_pct",
            pct(c.packet_slots_executed_filled, c.packet_slots_executed),
        );
        flt(
            "packet_slot_utilization_executed_non_nop_packets_pct",
            pct(c.packet_slots_executed_filled, c.packet_slots_executed_non_nop_packets),
        );
        s
    }
}
