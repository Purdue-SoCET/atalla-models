# Bug report and patch: the packetizer has no functional unit for six scalar opcodes

For the compiler owners (`aihw-ppci-compiler`, `ppci/arch/atalla/packetizer.py`). Not applied to the
submodule; patch: `compiler_packetizer_unmapped_scalar_units.patch` (against a9f5d529; `git apply --check`
passes).

**What.** `OP_TO_FU` (`packetizer.py:73-108`) has no entry for `slt.s`, `sltu.s`, `slti.s`, `sltui.s`,
`slt.bf` and `mv.stm`. `packetize()` looks the unit up with `OP_TO_FU.get(...)` (`:293`), gets `None`, and
the "one instruction per scalar unit" test (`:296`) never applies to them. Two independent instructions
that need the same execute unit are therefore placed in one packet.

**Reproduce** (pinned compiler a9f5d529, functional sim d3bff9d; each program is `main:` + the two
instructions + `halt.s`, packed with `build_compiler.compile_packetized_asm`):

| Instructions | Packed as | Unit they share | Caught by |
|---|---|---|---|
| `add.s x5,x6,x7` ; `slt.s x9,x10,x11` | one packet | EX1 (scalar ALU) | the compiler's own `ci/packet_legality.py` (`ALU.S slots 2 > 1`) |
| `addi.s x5,x6,1` ; `slti.s x9,x10,3` | one packet | EX1 | same |
| `add.bf x5,x6,x7` ; `slt.bf x9,x10,x11` | one packet | EX3 (BF16 add/sub/mul/slt) | same (`BF16.S slots 2 > 1`) |
| `div.s x5,x6,x7` ; `mv.stm m1,x8` | one packet | EX2 (`mask_reg_write` is routed to EX2, `xbar_4x5_exec_comb.sv:39-42`) | only atalla-models' `rtl:EX2` rule and atalla-sim; the compiler's checker passes it (see `compiler_packet_legality_rtl_shared_units.md`) |
| `add.s x5,x6,x7` ; `sub.s x9,x10,x11` (control) | two packets | EX1 | - |

On the RTL the crossbar keeps the first slot that asks for a unit and drops the other
(`xbar_4x5_exec_comb.sv:99-131`), so the second instruction's destination is never written.

**Fix.** Add the six opcodes to `OP_TO_FU` (the patch). With the same entries applied to the in-memory table,
all four pairs are split into separate packets and the audit is clean. A follow-up worth considering: make a
missing `OP_TO_FU` entry for a scalar opcode an error, the way `read_port_usage()` already raises for an
unmodelled mnemonic (`:63-70`), so a new opcode cannot silently bypass the unit limits.

**Does it affect published numbers?** No violation occurs in any image of the seven atalla-models models,
their GEMM-schedule variants, or the single-program `basic` schedule (40 baseline runs, 0 violating rows;
`docs/baselines-2026-11-29-legal/`). The compiler's own CI runs `ci.packet_legality` over its validation
kernels, so the first three cases would be caught there if a kernel hit them; the fourth would not.

**In atalla-models today.** Every emitted image is audited and a violating row fails the strict verdict, so
this cannot reach a reported number unnoticed. `tests/kernels/test_packet_legality.py::
test_audit_catches_illegal_packets_from_the_compiler_packetizer_itself` pins the four pairs
(`KNOWN_PACKETIZER_GAPS`) and fails when the pinned compiler stops co-issuing them, so the list and this
note get updated at that pin bump.
