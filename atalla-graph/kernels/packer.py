"""Packet packer for hand-written kernels.

A kernel is built as labelled straight-line blocks of assembly; each block is
packed greedily, every instruction going into the earliest packet that keeps

- the per-packet functional-unit and register-port limits from
  ``functional_sim/src/misc/packet_checker.py``,
- at most one vector load/store per scratchpad per packet,
- no register read and written, or written twice, in one packet (the rule
  ``build_compiler._validate_prepacked`` checks),
- the order of operations on scratchpads, DRAM and the systolic array.

``assemble`` returns text for ``build_compiler.compile_prepacked_asm``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Per-packet limits. A packet must pass two descriptions of the hardware:
# functional_sim/src/misc/packet_checker.py (the unit names without a prefix)
# and the scheduler model in Purdue-SoCET/atalla-sim, transcribed from the RTL
# (src/scheduler/decode2.py: at most two lane ops, one op per scalar EX unit
# with BF16 add and multiply sharing EX3, one GSAU op, and a mask read for
# every lane op and weight load). An op that names several units uses one of
# each. SDMA is in neither table as a unit; one per packet is assumed here.
FU_LIMIT = {"ALU.S": 1, "MULT.S": 1, "DIV.S": 1, "MEM.S": 1, "ALU.V": 1, "MULT.V": 1, "EXP.V": 1, "GEMM": 1,
            "VEC_MEM": 2, "WBSTOM": 1, "WBVTOS": 1, "SDMA": 1, "LANE": 2, "EX3": 1}
SR_LIMIT, VR_LIMIT, MR_LIMIT, WIDTH = 4, 4, 2, 4
# mnemonic -> (functional unit, scalar ports, vector ports, mask ports)
RES = {
    "addi.s": ("ALU.S", 1, 0, 0),
    "add.s": ("ALU.S", 2, 0, 0),
    "lui.s": ("ALU.S", 0, 0, 0),
    "mv.stm": ("WBSTOM", 1, 0, 0),
    "vreg.ld": ("VEC_MEM", 2, 0, 1),
    "vreg.st": ("VEC_MEM", 2, 1, 1),
    "lw.vi": ("GEMM", 0, 1, 1),
    "gemm.vv": ("GEMM", 0, 1, 0),
    "add.vv": (("ALU.V", "LANE"), 0, 2, 1),
    "sub.vs": (("ALU.V", "LANE"), 1, 1, 1),
    "mul.vv": (("MULT.V", "LANE"), 0, 2, 1),
    "mul.vs": (("MULT.V", "LANE"), 1, 1, 1),
    "add.vs": (("ALU.V", "LANE"), 1, 1, 1),
    # Mask compares are not in packet_checker.py; assumed to use the vector ALU
    # and two mask ports (the predicate written and the one applied).
    "mgt.mvv": (("ALU.V", "LANE"), 0, 2, 2),
    "mlt.mvv": (("ALU.V", "LANE"), 0, 2, 2),
    "mgt.mvs": (("ALU.V", "LANE"), 1, 1, 2),
    "mlt.mvs": (("ALU.V", "LANE"), 1, 1, 2),
    "rsum.vi": (("ALU.V", "LANE"), 0, 1, 1),
    "rmax.vi": (("ALU.V", "LANE"), 0, 1, 1),
    "sub.vv": (("ALU.V", "LANE"), 0, 2, 1),
    "expi.vi": (("EXP.V", "LANE"), 0, 1, 1),
    "vmov.vts": ("WBVTOS", 0, 1, 0),
    "add.bf": (("ALU.S", "EX3"), 2, 0, 0),
    "mul.bf": (("MULT.S", "EX3"), 2, 0, 0),
    "sqrt.bf": ("DIV.S", 2, 0, 0),
    "rcp.bf": ("DIV.S", 2, 0, 0),
    "scpad.ld": ("SDMA", 3, 0, 0),
    "scpad.st": ("SDMA", 3, 0, 0),
}
# Issue order on the hardware is packet order, and a packet waits until every
# register it reads has been written back. An instruction placed right behind
# the one that produces its operand therefore stalls everything after it for
# that producer's latency. Kernels instead place a consumer a few rows behind
# its producer, with other rows' work in between; these are the distances, in
# rows, measured on atalla-sim (a scratchpad load takes about 11 cycles, a
# gemm.vv result about 45). They cost registers, not packets.
ISSUE_GAP = {"load": int(os.environ.get("ATALLA_GAP_LOAD", "5")),
             "gemm": int(os.environ.get("ATALLA_GAP_GEMM", "12")),
             "lane": int(os.environ.get("ATALLA_GAP_LANE", "3"))}
# The same rule applied by the packer to every kernel: cycles from an
# instruction's issue until a packet that reads its result can issue without
# waiting, measured on atalla-sim. A consumer is placed at least that many
# packets after its producer, and the greedy packer fills the gap with other
# rows' work when the kernel's register pools let rows overlap. Packets left
# empty are dropped, so a chain with nothing to overlap is unchanged.
# ATALLA_PACK_LATENCY=0 packs for fewest packets instead.
LATENCY = {
    "vreg.ld": 12, "gemm.vv": 42, "rsum.vi": 36, "rmax.vi": 36, "rmin.vi": 36, "expi.vi": 18,
    "add.vv": 5, "sub.vv": 5, "mul.vv": 5, "add.vs": 5, "sub.vs": 5, "mul.vs": 5,
    "mgt.mvv": 5, "mlt.mvv": 5, "mgt.mvs": 5, "mlt.mvs": 5, "mv.stm": 4,
    "vmov.vts": 4, "rcp.bf": 14, "sqrt.bf": 14, "mul.bf": 4, "add.bf": 4, "sub.bf": 4,
}
PACK_LATENCY = os.environ.get("ATALLA_PACK_LATENCY", "1").strip() != "0"
BRANCH_REACH = 100  # packets. The functional sims reach 128; the RTL counts the
# 10-bit offset in 4-byte words over 20-byte packets, which is 102.


class Where(str):
    """``rs1, rs2`` operand text for a vreg.ld/st that knows which row it names."""
    row: int | None = None


def _pad_rows(pad: int, row: int | None) -> tuple:
    return (f"sp{pad}.{row}",) if row is not None else tuple(f"sp{pad}.{i}" for i in range(32))


@dataclass
class _Ins:
    text: str
    reads: tuple = ()      # memory tokens read (must follow the last write)
    writes: tuple = ()     # memory tokens written (must follow last read and write)
    after: tuple = ()      # tokens whose last write may share this packet
    pad: str | None = None  # scratchpad a vreg.ld/st touches
    phase: tuple | None = None  # (period, k): only packets with index % period == k


@dataclass
class _Block:
    label: str
    body: list = field(default_factory=list)
    tail: str | None = None  # control instruction, alone in the last packet


def _pack_block(block: _Block, bc) -> list[list[str]]:
    """Greedy list packing: each instruction goes in the earliest legal packet."""
    packets: list[dict] = []
    last_w: dict[str, int] = {}
    last_r: dict[str, int] = {}
    ready: dict[str, int] = {}  # first packet that can use a register without waiting

    def new_packet() -> dict:
        return {"ins": [], "fu": {}, "sr": 0, "vr": 0, "mr": 0, "pads": set()}

    for idx, ins in enumerate(block.body):
        mn, ops = bc.normalize_instruction(ins.text)
        info = bc._build_sched_info(bc.AsmInstr(mnemonic=mn, ops=ops, comment=""), idx)
        fu, sr, vr, mr = RES[mn]
        fus = (fu,) if isinstance(fu, str) else fu
        lo = 0
        for r in list(info.reads) + list(ins.reads):
            lo = max(lo, last_w.get(r, -1) + 1, ready.get(r, 0))
        for r in list(info.writes) + list(ins.writes):
            lo = max(lo, last_w.get(r, -1) + 1, last_r.get(r, -1) + 1, ready.get(r, 0))
        for r in ins.after:
            lo = max(lo, last_w.get(r, -1))
        p = lo
        while True:
            while len(packets) <= p:
                packets.append(new_packet())
            pk = packets[p]
            if ins.phase is not None and p % ins.phase[0] != ins.phase[1]:
                p += 1
                continue
            if (len(pk["ins"]) < WIDTH and all(pk["fu"].get(f, 0) < FU_LIMIT[f] for f in fus)
                    and pk["sr"] + sr <= SR_LIMIT and pk["vr"] + vr <= VR_LIMIT
                    and pk["mr"] + mr <= MR_LIMIT and (ins.pad is None or ins.pad not in pk["pads"])):
                break
            p += 1
        pk["ins"].append((idx, ins.text))
        for f in fus:
            pk["fu"][f] = pk["fu"].get(f, 0) + 1
        pk["sr"] += sr
        pk["vr"] += vr
        pk["mr"] += mr
        if ins.pad is not None:
            pk["pads"].add(ins.pad)
        for r in list(info.reads) + list(ins.reads):
            last_r[r] = max(last_r.get(r, -1), p)
        for r in list(info.writes) + list(ins.writes):
            last_w[r] = max(last_w.get(r, -1), p)
        if PACK_LATENCY and mn in LATENCY:
            for r in info.writes:
                ready[r] = p + LATENCY[mn]
    out = [[t for _, t in sorted(pk["ins"])] for pk in packets if pk["ins"]]
    if block.tail is not None:
        out.append([block.tail])
    return out


class _Gen:
    def __init__(self) -> None:
        self.blocks: list[_Block] = [_Block("main")]
        self.n_labels = 0
        # The register file has 256 scalars; x29-x31 are reserved below and x32/x33
        # are left alone (the C runtime uses x33 as its frame base).
        self.free = [f"x{i}" for i in range(1, 29)] + [f"x{i}" for i in range(34, 64)]
        self.loops: list[tuple[str, str, str]] = []
        # The hardware scheduler keeps a DMA's rs1 register busy until the DMA
        # is done, and that is the only thing that makes later code wait for
        # it. So each scratchpad's DMAs name a register of their own (holding
        # the scratchpad address, 0), and before the first vector load or
        # store that follows a DMA on that scratchpad one scalar op reads it:
        # issue is in order, so everything behind that op waits too.
        self.pad_reg = {0: "x29", 1: "x30"}
        self.gate_reg = "x31"
        self.dma_pending = {0: False, 1: False}
        for r in self.pad_reg.values():
            self.emit(f"addi_s {r}, x0, 0")

    # --- instruction helpers -------------------------------------------------
    def reg(self) -> str:
        if not self.free:
            raise RuntimeError("out of scalar registers")
        return self.free.pop(0)

    def emit(self, text: str, **kw) -> None:
        self.blocks[-1].body.append(_Ins(text, **kw))

    def wait_dma(self, pad: int | None = None) -> None:
        """Hold issue until the DMAs still running on ``pad`` (default: both) are done."""
        for p in (0, 1) if pad is None else (pad,):
            if self.dma_pending[p]:
                reg, self.dma_pending[p] = self.dma_pending[p], False
                self.emit(f"add_s {self.gate_reg}, {reg}, x0", writes=_pad_rows(p, None))

    def label(self, stem: str) -> str:
        self.wait_dma()
        self.n_labels += 1
        name = f"{stem}_{self.n_labels}"
        self.blocks.append(_Block(name))
        return name

    def control(self, text: str) -> None:
        self.wait_dma()
        self.blocks[-1].tail = text
        self.n_labels += 1
        self.blocks.append(_Block(f"after_{self.n_labels}"))

    def const(self, value: int, reg: str | None = None) -> str:
        reg = reg or self.reg()
        value &= 0xFFFFFFFF
        signed = value - (1 << 32) if value & 0x80000000 else value
        if -2048 <= signed <= 2047:
            self.emit(f"addi_s {reg}, x0, {signed}")
            return reg
        lo = value & 0x7F
        hi = value >> 7
        if hi >= 1 << 24:
            hi -= 1 << 25
        self.emit(f"lui_s {reg}, {hi}")
        if lo:
            self.emit(f"addi_s {reg}, {reg}, {lo}")
        return reg

    # --- memory operations, with the tokens the packer orders them by ---------
    # Scratchpad contents are tracked per row, so a store to one row does not
    # hold up a load of another. A DMA touches every row of its scratchpad.
    def sdma_ld(self, pad: int, addr: str, ctl: str, also_writes: tuple = (), base: str | None = None) -> None:
        """``base`` is a register holding the scratchpad byte address to load at
        (64 per row), for a DMA that does not start at row 0."""
        reg = base or self.pad_reg[pad]
        self.emit(f"scpad_ld {reg}, {addr}, {ctl}", reads=("gmem",),
                  writes=tuple(_pad_rows(pad, None)) + tuple(also_writes),
                  after=("sys",) if pad == 1 else ())
        self.dma_pending[pad] = reg

    def sdma_st(self, pad: int, addr: str, ctl: str) -> None:
        self.emit(f"scpad_st {self.pad_reg[pad]}, {addr}, {ctl}", reads=_pad_rows(pad, None), writes=("gmem",))
        self.dma_pending[pad] = self.pad_reg[pad]

    def vld(self, v: str, pad: int, where: str, cols: int, phase: tuple | None = None,
            tok: str | None = None) -> None:
        self.wait_dma(pad)
        self.emit(f"vreg_ld {v}, {where}, {cols - 1}, {pad}", reads=_pad_rows(pad, getattr(where, "row", None)),
                  writes=(tok,) if tok else (), pad=f"sp{pad}", phase=phase)

    def vst(self, v: str, pad: int, where: str, cols: int, phase: tuple | None = None,
            after: str | None = None) -> None:
        self.wait_dma(pad)
        self.emit(f"vreg_st {v}, {where}, {cols - 1}, {pad}", writes=_pad_rows(pad, getattr(where, "row", None)),
                  reads=(after,) if after else (), pad=f"sp{pad}", phase=phase)

    def stream(self) -> str:
        """A fresh token prefix for ordering one run of rows (see ``ISSUE_GAP``)."""
        self.n_streams = getattr(self, "n_streams", 0) + 1
        return f"s{self.n_streams}."

    def loop_end(self, counter: str, ones: str, top: str, far: bool) -> None:
        """Close a counted loop. ``counter`` starts at ``-iterations`` and the
        branch post-increments it; the loop ends when it reaches -1."""
        self.wait_dma()
        if far:
            self.n_labels += 1
            out = f"exit_{self.n_labels}"
            self.blocks[-1].tail = f"beq_s {counter}, {ones}, {out}, 1"
            self.blocks.append(_Block(f"back_{self.n_labels}", tail=f"jal x0, {top}"))
            self.blocks.append(_Block(out))
        else:
            self.control(f"bne_s {counter}, {ones}, {top}, 1")




PACKED_ENV = "ATALLA_PACKED_KERNELS"


def packed_enabled(op: str) -> bool:
    """``ATALLA_PACKED_KERNELS`` is ``all`` or a comma list of gemm, add, mul, layernorm, softmax, relu, gelu,
    maxpool, sdpa, threshold_backward, sum_dim, mse_loss, mse_loss_backward."""
    import os

    names = {x.strip().lower() for x in os.environ.get(PACKED_ENV, "").split(",") if x.strip()}
    return "all" in names or op in names


def weight_row(r: int, n: int) -> int:
    """Which scratchpad row to push as the r-th of n weight rows.

    The functional sim fills weight columns in push order after a DMA load
    into SP1. The cycle simulator (Purdue-SoCET/atalla-sim) models the array
    as a shift register, where the last row pushed is column 0, so there the
    rows have to go in last to first. ``ATALLA_WEIGHT_PUSH=reverse`` selects
    that order; programs built with it give lane-reversed results on the
    functional sim."""
    import os

    return n - 1 - r if os.environ.get("ATALLA_WEIGHT_PUSH", "").strip().lower() == "reverse" else r


def row_regs(g: _Gen, n_rows: int = 32):
    """Return ``row(r)``: the ``rs1, rs2`` operands naming scratchpad row r.
    vreg.ld/st add ``rs1 // 64`` and ``rs2``, so a few constant registers
    (multiples of 8 rows, and 1..7) reach every row with no per-row scalar op."""
    hi = ["x0"] + [g.const(64 * 8 * i) for i in range(1, (n_rows + 7) // 8)]
    lo = ["x0"] + [g.const(i) for i in range(1, min(n_rows, 8))]

    def row(r: int) -> Where:
        w = Where(f"{hi[r // 8]}, {lo[r % 8]}")
        w.row = r
        return w

    return row


def assemble(build) -> tuple[str, dict]:
    """``build(far)`` returns a finished ``_Gen``; ``far`` is the set of loop
    labels whose back branch is out of reach and must use a jump."""
    import build_compiler as bc  # functional_sim is on sys.path by the time this runs

    far: frozenset = frozenset()
    for _ in range(8):
        g = build(far)
        packed = [(b, _pack_block(b, bc)) for b in g.blocks]
        start, pos = {}, 2  # two bootstrap packets precede main
        for b, pk in packed:
            start[b.label] = pos
            pos += len(pk)
        need = set(far)
        for b, pk in packed:
            if b.tail and b.tail.startswith("bne_s"):
                target = b.tail.split(",")[2].strip()
                if abs(start[target] - (start[b.label] + len(pk) - 1)) > BRANCH_REACH:
                    need.add(target)
        if need == set(far):
            break
        far = frozenset(need)
    lines: list[str] = []
    n_packets = n_instr = 0
    for b, pk in packed:
        lines.append(f"{b.label}:")
        for packet in pk:
            n_packets += 1
            n_instr += len(packet)
            lines.extend(f"    {t}" for t in packet)
            lines.extend("    nop" for _ in range(WIDTH - len(packet)))
    return "\n".join(lines) + "\n", {"packets": n_packets, "instructions": n_instr}
