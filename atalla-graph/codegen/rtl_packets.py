"""Make the assembler's packet scheduler obey the scheduler RTL's scalar limits.

``functional_sim/build_compiler.py`` packs a packet under four rules: at most
four instructions, one vector instruction, one memory instruction, and no
register read or written twice. It has no model of the scalar execute units,
so it will put up to four ALU instructions (``lui.s`` + ``addi.s`` pairs, loop
counters) in one packet. The functional simulators execute every slot, so the
result looks right there.

The RTL (atalla ``scheduler_integration_SP26_joshklug``) has one of each scalar
execute unit. ``xbar_4x5_exec_comb.sv`` gives a unit to the first slot that
wants it and silently drops the others, and ``source_reg_allocator.sv`` has
four scalar read ports. A packet with two ALU instructions therefore loses
one of them: no stall, no error.

``install`` wraps the scheduler's admission test so a packet takes one
instruction per unit and at most four scalar register reads. It is opt-in
(``ATALLA_RTL_PACKETS=1``) because the submodule is another team's and the
default output is what the checked-in baselines were measured with.
"""

from __future__ import annotations

# xbar_4x5_exec_comb.sv decode_dest: which unit each scalar instruction goes to.
_EX2 = {"div.s", "mod.s", "divi.s", "modi.s", "rcp.bf", "sqrt.bf", "stbf.s", "bfts.s", "mv.stm"}
_EX3 = {"add.bf", "sub.bf", "mul.bf", "slt.bf"}
_EX4 = {"mul.s", "muli.s"}
_EX5 = {"lw.s", "sw.s", "lhw.s", "shw.s"}
_NOT_SCALAR_TYPES = {"VV", "VI", "VMV", "VMS", "VM", "SDMA", "VTS", "MTS", "VS"}
SCALAR_READ_PORTS = 4


def ex_unit(mnemonic: str, instr_type: str) -> int | None:
    """Scalar execute unit (1 to 5) an instruction needs, or None."""
    if instr_type in _NOT_SCALAR_TYPES or mnemonic in ("nop.s", "halt.s"):
        return None
    for unit, names in ((2, _EX2), (3, _EX3), (4, _EX4), (5, _EX5)):
        if mnemonic in names:
            return unit
    return 1  # ALU, lui/li, branches and jumps


def _scalar_reads(info) -> int:
    return sum(1 for r in info.reads if str(r).startswith("x"))


def install(bc) -> None:
    """Wrap ``bc._can_admit`` (idempotent)."""
    if getattr(bc, "_rtl_packets", False):
        return
    orig = bc._can_admit
    seen: dict[int, object] = {}

    def can_admit(info, current_packet, *rest):
        seen[info.idx] = info
        if not orig(info, current_packet, *rest):
            return False
        members = [seen[i] for i in current_packet if i in seen]
        unit = ex_unit(info.mnemonic, info.instr_type)
        if unit is not None and any(ex_unit(m.mnemonic, m.instr_type) == unit for m in members):
            return False
        return _scalar_reads(info) + sum(_scalar_reads(m) for m in members) <= SCALAR_READ_PORTS

    bc._can_admit = can_admit
    bc._rtl_packets = True
