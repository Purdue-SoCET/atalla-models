# Proposal: three RTL limits the compiler's packet checker does not have

For the compiler owners (`aihw-ppci-compiler`, `ci/packet_legality.py`, and the functional sim's
`src/misc/packet_checker.py` it builds on). Not applied to the submodule; patch:
`compiler_packet_legality_rtl_shared_units.patch` (against a9f5d529; `git apply --check` passes).

**What.** The checker gives every functional unit its own per-packet limit. In the RTL
(`atalla` `FA26_integration_memory` 40b7fcd9) three issue resources are shared by several of those units:

| RTL resource | Checker units that share it | Limit | RTL source | Packet the checker accepts today |
|---|---|---|---|---|
| EX1 | `ALU.S` and `CONTROL` (`jal`, `jalr`, branches) | 1 | `rtl/modules/scheduler/execution_units/xbar_4x5_exec_comb.sv:36-38` (scalar_type_enable 0000 and 0001 both select EX1), `:104-109` (first slot wins) | `jal x1, L` + `lui.s x5, 3` |
| EX2 | `DIV.S` (divide, modulo, BF16 conversions, `rcp`, `sqrt`) and `WBSTOM` (`mv.stm`) | 1 | same file `:39-42` (`mask_reg_write` selects EX2) | `div.s x5,x6,x7` + `mv.stm m1,x8` |
| lane issue ports | `ALU.V`, `MULT.V`, `EXP.V` (and `SQRT.V`, `SHIFT`) | 2 | `rtl/modules/scheduler/scheduler_core.sv:402-408` (`lane_idx < vector_pkg::LANE_ISSUE_W`) | `rsum.vi` + `mul.vs` + `expi.vi` |

The first is the conflict `tb/unit/memory/axi_adapters/system_prog/kernels/rtl_image.py:9-13` works around
for the hand-built kernel images ("Both go to scalar unit EX1; the RTL issues one instruction per scalar unit
per packet and drops the rest").

**Reproduce.** `docs/experiments/legal_packets_2026-11-29/checker_gap_cases.py <dir>` hand-places each packet
and audits it with the compiler's checker (0 violations for all three); `rtl_contract_audit.py <dir>/*.in`
runs atalla-sim a7f2209's transcription of the RTL contract (`src/scheduler/decode2.py::
contract_violations`) over the same files: "EX1 takes one instruction a packet: jal, lui.s", "EX2 takes one
instruction a packet: div.s, mv.stm", "3 lane ops, 2 lane issue ports".

**Fix.** The patch adds `SHARED_LIMITS` to `ci/packet_legality.py` and reports them next to the existing
per-unit findings. Checked in a scratch copy: the three packets above are flagged, the legal control is not,
and the audit of the `basic` images is unchanged (95 violating rows for the legacy packing, 0 for the
compiler's).

**Reachability.** The compiler's packetizer cannot emit the first (control goes alone) or the third (its
own lane rule is stricter: one op per lane kind, two kinds). It can emit the second, because `mv.stm` has no
unit in `OP_TO_FU` (`compiler_packetizer_unmapped_scalar_units.md`). None occurs in the atalla-models
baselines.

**In atalla-models today.** `atalla-graph/codegen/packet_legality.py` applies the same three limits
(`RTL_SHARED_UNITS`, rule keys `rtl:EX1`, `rtl:EX2`, `rtl:lanes`) on top of the compiler's checker, reusing
the checker's opcode-to-unit tables. If the compiler adopts them, its message wording will differ from ours;
`classify_violation` then reports `unparsed`, the tripwire tests fail, and `RTL_SHARED_UNITS` plus
`test_rtl_shared_units_close_the_gaps_in_the_compiler_checker` should be removed.

Not covered by this proposal (atalla-sim checks them, neither the compiler's checker nor atalla-models
does): one VLSU op and one SDMA per scratchpad (needs the scratchpad id, a run-time register value for SDMA),
and `vreg.st` with an SDMA on the same base register. The compiler's packetizer chains all memory-touching
ops, so it emits at most one of them per packet.
