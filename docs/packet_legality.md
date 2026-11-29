# Packet legality: what the RTL accepts, and how this repo guarantees it

Status 2026-11-29, branch `close/legal-packets`. Pins: compiler `aihw-ppci-compiler` a9f5d529, functional sim
d3bff9d. RTL read (not simulated) at `atalla` `FA26_integration_memory` 40b7fcd9. atalla-sim a7f2209
(v1.4.0; its own compiler pin is 4830deaa). atalla-inference 0707ac4.

**Short version.** Every program `atalla-models` emits is now packed by the compiler's packetizer (the one
`atalla_cc -p`, atalla-inference's ELF build, atalla-sim and the RTL flow use) and every emitted image is
audited row by row. A default run with one violating row fails the strict verdict. The old scheduler stays
only as `ATALLA_PACKETIZER=legacy`, and such a run is recorded as `packet_rtl_legal: false`.

## 1. What a packet is

A packet is four 40-bit instruction slots that decode 2 issues in one cycle (`PC` advances 20 bytes per
packet). The compiler is responsible for what goes into one packet; the hardware does not check it. Quoting
the RTL repo's programming model: "The compiler ensures intra-bundle independence, with inter-bundle
dependencies handled by the Scoreboards in the Scheduler Unit" (`docs/programming_model.md:64`, also `:37`).
A packet that asks for more than the hardware has is not rejected: the extra instruction is dropped or its
operand reads zero, silently (`atalla-sim src/scheduler/decode2.py:60-68`).

So "legal" has two parts with different owners:

* **Within a packet** (sections 2 and 3): resource and independence rules. Breaking one gives wrong results
  or a hang on the RTL. This is what "legal" means in this repo and what the audit enforces.
* **Between packets**: nothing is required. A packet whose sources are still being produced is held in
  decode 2 by the scoreboard until they are ready (`rtl/modules/scheduler/decode2/dependency_checker.sv:173-196`
  RAW/WAW against the busy tables, `:312` `dependencies_ready`). Latency padding is therefore a scheduling
  choice, not a legality rule (section 5).

## 2. The rules

File references: `C:` = `aihw-ppci-compiler` a9f5d529, `F:` = `functional_sim` d3bff9d, `R:` = RTL repo
`atalla` 40b7fcd9, `S:` = atalla-sim a7f2209.

| # | Rule (per packet) | Compiler packetizer | Compiler / sim checker | RTL source of truth | atalla-sim contract |
|---|---|---|---|---|---|
| R1 | At most one instruction per scalar functional unit: ALU (incl. `lui`/`li`), multiplier, divider + int/BF16 conversions, BF16 add/sub/mul, scalar load/store | `C:ppci/arch/atalla/packetizer.py:18-24` (`SCALAR_FUS`), `:296` | `F:src/misc/packet_checker.py:47-64` (`fu_limits`), `C:ci/packet_legality.py:90`, `:98-104` | `R:rtl/modules/scheduler/execution_units/xbar_4x5_exec_comb.sv:34-55` routes each slot to EX1..EX5; `:99-131` keeps the first slot that asks for a unit and drops the others | `S:src/scheduler/decode2.py:64`, `:164-170` |
| R1b | Control (`jal`, `jalr`, branches) shares EX1 with the scalar ALU | control goes alone in its packet (R7), so it never meets an ALU op | **not checked**: `CONTROL` and `ALU.S` are separate units (`F:packet_checker.py:13-15,48-50`) | `R:xbar_4x5_exec_comb.sv:36-38` (`scalar_type_enable` 0000 and 0001 both go to EX1); `R:tb/unit/memory/axi_adapters/system_prog/kernels/rtl_image.py:9-13` describes the resulting hang | `S:decode2.py:64` ("EX1 is ALU *and* control") |
| R1c | `mv.stm` shares EX2 with the divider and the conversions | **not modelled**: `mv.stm` has no entry in `OP_TO_FU` (`C:packetizer.py:73-108`) | **not checked**: `WBSTOM` is its own unit (`F:packet_checker.py:37,60`) | `R:xbar_4x5_exec_comb.sv:39-42` (`mask_reg_write` selects EX2) | `S:src/scheduler/control.py:94-96` |
| R2 | Register-file read ports: at most 4 scalar, 4 vector, 2 mask source reads, counted per operand position | `C:packetizer.py:30` (`READ_PORT_LIMITS`), `:34-60`, `:281-284` | `F:packet_checker.py:67-69`, `C:ci/packet_legality.py:91-95`, `:105-108` | `R:rtl/modules/scheduler/decode2/source_reg_allocator.sv:12-14`; `:104-166`, `:183-207` allocate ports in slot order and stop at the limit, so a later operand reads 0. `m0` needs no mask port (`:86`, `:207`); the compiler and checker count it anyway (conservative) | `S:decode2.py:65`, `:171-175` |
| R3 | Vector issue: at most one GSAU op (`gemm.vv`, `lw.vi`), one move-to-scalar, and two lane ops (vector ALU, multiply, exp, reductions, compares) | `C:packetizer.py:25-26` (`VEC_LANE_FUS`, `MAX_VEC_LANES = 2`), `:298-300`: one op per lane kind and two lane kinds in total, GSAU counted as a lane kind | `F:packet_checker.py:53-57,59,62`: 1 each of `ALU.V`, `MULT.V`, `EXP.V`, `SQRT.V`, `GEMM`, `SHIFT`; **no joint limit of two lane ops** | `R:rtl/modules/scheduler/scheduler_core.sv:389-397` (one `gsau_in`), `:404-408` (`lane_idx < vector_pkg::LANE_ISSUE_W`), `R:rtl/include/vector/vector_pkg.vh:13` (`LANE_ISSUE_W = 2`), `:357-370` (one move-to-scalar) | `S:decode2.py:66`, `:176-181` |
| R4 | Vector load/store: at most one VLSU op per scratchpad; SDMA: at most one per scratchpad; no `vreg.st` and SDMA on the same base register in one packet | every memory-touching op (scalar load/store, VLSU, SDMA, GSAU) is chained after the previous one (`C:packetizer.py:31`, `:203-208`), so a packet holds at most one of them; SDMA also `:303` | `VEC_MEM` 2 (`F:packet_checker.py:58`), `SDMA` 1 (`C:ci/packet_legality.py:85,90`) | `R:dependency_checker.sv:300-307` (simulation `$error`: "vreg.st and scpad op share r%0d in one packet") | `S:decode2.py:67-68`, `:182-189` |
| R5 | Independence inside the packet: no instruction reads or writes a register another instruction of the same packet writes | `C:packetizer.py:305-308` | not in `ci/packet_legality.py`; enforced when the image is built: `F:build_compiler.py:1600-1622` (`_validate_prepacked`, called from `compile_packetized_asm` and `compile_prepacked_asm`) raises | `R:docs/programming_model.md:64`; the scoreboard compares a packet only with *earlier* packets (`R:dependency_checker.sv:173-196`) | checked by its dependency checker (`S:src/atalla/check.py`) |
| R6 | Control flow is alone in its packet and every branch/jump target starts a packet | `C:packetizer.py:139-147` (blocks start at labels and after control), `:224-225`, `:286-294` | `F:build_compiler.py:1608-1617` raises | `R:rtl/modules/scheduler/execution_units/control.sv:40-45` (target = packet `PC` + `imm*5`, so the instruction must sit in slot 0); `R:.../kernels/rtl_image.py:16-21` | `S:src/scheduler/elf.py:34` |
| R7 | Every opcode has a resource model | `C:packetizer.py:63-70` raises on an unmodelled mnemonic | `C:ci/packet_legality.py:130-135` reports "no resource model" (fails closed) | - | - |

Notes.

* R1, R2 and the single-unit parts of R3/R4 are what `ci/packet_legality.py` decodes and checks on the
  encoded image. That checker is the one the compiler's own CI runs (`C:.github/workflows/compiler_validation.yml:151-154`).
* R1b, R1c and the two-lane limit of R3 are **gaps in the compiler's checker**: it accepts `jal` + `lui.s`,
  `div.s` + `mv.stm`, and three lane ops in one packet; atalla-sim's transcription of the RTL rejects all three
  (reproduce: `docs/experiments/legal_packets_2026-11-29/checker_gap_cases.py`, then `rtl_contract_audit.py`
  on the same images). No packetizer in this repo or in the compiler emits the first and third today (control
  is always alone; the packetizer's own lane limit is stricter). The second is reachable in principle because
  the packetizer has no unit for `mv.stm`; it does not occur in any of the seven models. The harness therefore
  adds these three limits on top of the compiler's checker (`RTL_SHARED_UNITS` in
  `atalla-graph/codegen/packet_legality.py`, rule keys `rtl:EX1`, `rtl:EX2`, `rtl:lanes`), and
  `docs/proposals/` holds patches that would put them into the compiler.
* **The compiler packetizer is not a proof of legality by itself.** Its `OP_TO_FU` table has no entry for
  `slt.s`, `sltu.s`, `slti.s`, `sltui.s`, `slt.bf` and `mv.stm`, so it applies no unit limit to them and can
  co-issue, for example, `add.s` with `slt.s` (both EX1). The checker does model those opcodes, so such a row
  is caught by the audit and fails the run; none occurs in the seven models at these pins. This is why the
  audit runs on every emitted image instead of trusting the packetizer, and why
  `tests/kernels/test_packet_legality.py` carries a canary for the unmapped set
  (`docs/proposals/compiler_packetizer_unmapped_scalar_units.patch`).
* The boot sequence this repo emits is two packets, `jal main` alone and `halt.s` alone
  (`F:build_compiler.py:1625-1632`), so it does not have the `jal` + `lui.s` boot packet that `rtl_image.py`
  has to rewrite for the hand-built kernel images. The stack pointer is set by the harness, as in
  atalla-sim's C entry (`S:src/atalla/atalla_platform.py:57-64`).
* Not a rule: branch and jump immediates. The compiler encodes them relative to the instruction, the RTL
  relative to the packet; they agree because of R6 (`rtl_image.py:16-21`).

### What atalla-inference does

atalla-inference (the ELF path other teams run) does not have a packetizer of its own.
`compile_kernels.py:42` calls `api.ir_to_object([module], arch, packetize=True)`, i.e. the same
`ppci.arch.atalla.packetizer.packetize` (`C:ppci/codegen/codegen.py:199-226`, `:415-466`), stall rows
included. `atalla-models` now reaches the same function through
`F:build_compiler.py:1460-1470` (`schedule_assembly`) from `compile_packetized_asm` (`:1472-1516`). The
difference that remains is the compile flags (atalla-inference `-O2`, this repo no `-O`), not the packing.

## 3. What the legacy packetizer got wrong

`functional_sim/build_compiler.py::schedule_program` admits an instruction into the current packet if
there is a free slot, at most one vector op, at most one memory op, control alone, and no register conflict
(`F:build_compiler.py:607-633`, `_can_admit`). It has no per-unit limit for scalar instructions, so
address arithmetic packs as `addi.s, addi.s, addi.s, addi.s`. The RTL executes the first and drops the rest.

Classification of the legacy images, default configuration of each model (seed 42, AlexNetSmall scale 0.01),
from the run folders of `docs/baselines-2026-11-29/` (legacy, re-audited with this branch's audit) :

| Model | Images | Legacy: packet rows | Legacy: violating rows | Rule broken (rows) | RTL contract (atalla-sim), legacy | Compiler packetizer: rows | Violating rows, both checkers |
|---|---:|---:|---:|---|---:|---:|---:|
| basic | 10 | 1,531 | 95 (6.2%) | R1 scalar ALU / EX1 (95) | 95 | 2,535 | 0 |
| layernorm_smoke | 3 | 622 | 41 (6.6%) | R1 scalar ALU / EX1 (41) | 41 | 1,153 | 0 |
| alexnet_small @0.01 | 21 | 3,629 | 237 (6.5%) | R1 scalar ALU / EX1 (237) | 237 | 6,167 | 0 |
| vit_micro | 19 | 3,405 | 205 (6.0%) | R1 scalar ALU / EX1 (205) | 205 | 5,810 | 0 |
| gpt2_mlp | 6 | 1,095 | 68 (6.2%) | R1 scalar ALU / EX1 (68) | 68 | 1,919 | 0 |
| gpt2_attn | 15 | 2,685 | 163 (6.1%) | R1 scalar ALU / EX1 (163) | 163 | 4,605 | 0 |
| gpt2_block | 21 | 3,780 | 231 (6.1%) | R1 scalar ALU / EX1 (231) | 231 | 6,524 | 0 |

Every violating legacy row breaks the same rule, R1 for the scalar ALU (two to four EX1 instructions in one
packet). No legacy row breaks a read-port, vector, memory or control rule. `fu:ALU.S` (the compiler
checker's wording) and `rtl:EX1` (the shared-unit rule) count the same rows. atalla-sim's independent
transcription of the RTL contract gives the same row counts ("EX1 takes one instruction a packet"), and
0 rows for the compiler-packetizer images of all seven models (the "RTL contract" column;
`docs/experiments/legal_packets_2026-11-29/rtl_contract_audit.py`).

Run-time confirmation on atalla-sim a7f2209, `basic` single program (`run_graph.py --mode schedule
--verify-schedule`, seed 42), image exactly as emitted (`cycle_sim/run_schedule.py --as-emitted`):

| Packetizer of the image | Static rows | Audit: violating rows | atalla-sim, default machine | Node outputs vs BF16 PyTorch |
|---|---:|---:|---|---|
| `legacy` (opt-in) | 2,006 | 99 | **hangs at cycle 57,344, no result**: "1 packet broke the hardware's packet rules, first at 0x7eb8: EX1 takes one instruction a packet: lui.s, addi.s"; x2 is never written and decode 2 waits on it forever | - |
| `compiler` (default) | 3,600 | 0 | halts after **1,359,761 cycles**; 172,817 packets issued, 314,171 fetched; `--check` finds nothing | 10 of 10 exact |
| `compiler-compact` | 2,054 | 0 | halts after **1,349,126 cycles** (-0.8%); 172,817 issued, 191,164 fetched; `--check` finds nothing | 10 of 10 exact, final output bit-identical to the row above |

The functional simulator executed 291,782 packets for the default image, 172,817 of them non-empty: the same
172,817 atalla-sim issues. For reference, `docs/crossref/README.md` measured 1,359,020 cycles for this program
recompiled by atalla-sim's own compiler (4830deaa, `-O0 -p`); the as-emitted image is within 0.06% of it.
This program is dominated by the element-wise copy glue (divider stalls), so stall rows matter little here
(-0.8%); for the GEMM kernels they are 12% (section 5).

## 4. How the repo guarantees it

| Piece | Where |
|---|---|
| Packetizer choice, default `compiler` | `atalla-graph/codegen/packet_legality.py` (`packetizer_choice`), used by `codegen/c_emitter.py::assemble_asm` for every path: validate mode, single-program schedule mode, the bench harness, the workbench UI (all go through `compile_and_assemble`) |
| Packing | the compiler's `packetize`, through `functional_sim/build_compiler.compile_packetized_asm`; nothing is re-implemented here. The in-process `ppci` import is pinned to the submodule and a mismatch raises |
| Audit of every emitted image | `packet_legality.audit_image`: the compiler's `ci/packet_legality.audit_image` (decode + `packet_checker.is_valid_packet`) plus the three shared-unit limits; R5/R6 are enforced while the image is built |
| Record | `metrics.json` / `schedule_verify.json` `packet_legality` block and per-layer `packetizer`, `packet_rows_checked`, `packet_violating_rows`, `packet_rule_counts`; `summary.json` schema 1.2 (`docs/benchmark_metrics.md`) |
| Verdict | `run_graph.end_to_end_verdict` adds a `packet legality: ...` strict-fail reason when a default run has a violating or unaudited row (exit 1). Schedule mode raises the same way |
| Opt-outs, all visible in the record | `ATALLA_PACKETIZER=legacy` (stamped `rtl_legal: false`, never fails on legality), `ATALLA_PACKETIZER=compiler-compact` (section 5, same gate), `ATALLA_PACKET_AUDIT=0` (skips the audit; a default run then fails strict as unaudited) |
| Tests | `atalla-graph/tests/test_packet_legality_nosim.py` (pure Python, in CI), `tests/kernels/test_packet_legality.py` (negative cases incl. hand-placed illegal packets and a run that ships illegal packets under the default label; three packetizers bit-identical on one GEMM), `atalla-graph/tests/test_packet_legality_models.py` (all seven models + single-program schedule) |
| Pin-bump tripwire | `atalla-graph/codegen/packet_rules_pin.json` holds a fingerprint of the compiler's and simulator's rule tables (opcode -> unit, port demand, limits, latencies) and of the functions the harness calls. `tests/kernels/test_packet_legality.py::test_tripwire_*` fail after a submodule bump that changes any of them, with instructions |
| Kernel unit tests | `tests/kernels/test_*.py` already compile with `atalla_cc -p` and assemble with `--prepacked` (compiler packets) |
| Cycle programs | `cycle_sim/gen_gemm.py` emits C; atalla-sim compiles it with its compiler and `-p`. Those programs never went through the legacy packetizer (section 6) |

After a compiler or simulator pin bump: run `tests/kernels/test_packet_legality.py`. If the tripwire fires,
read the diff of `ci/packet_legality.py`, `ppci/arch/atalla/packetizer.py`, `latency.py` and
`functional_sim/src/misc/packet_checker.py`, update section 2 here, rebaseline if counts moved, then
`cd atalla-graph && python -m codegen.packet_legality --write-pin`.

## 5. Why legal packets are more packets, and how much of that is inherent

Measured on the functional simulator, validate mode, chained, seed 42, AlexNetSmall scale 0.01, this branch.
`compiler` is the default. `compact` is the same packing with the all-NOP rows removed. The `what-if` rows
patch one rule out of the compiler packetizer in memory to see what it costs; their images are illegal and
are not candidates (`docs/experiments/legal_packets_2026-11-29/inflation_ablation.py`).

| Model | legacy dyn (illegal) | `compiler` dyn (default) | ratio | of which stall rows | `compact` dyn (legal) | ratio vs legacy | what-if no R1 | what-if no R2 | static rows legacy / compiler / compact | retired legacy / compiler |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| basic | 2,783 | 6,342 | 2.28x | 3,317 (52%) | 3,025 | 1.09x | 2,751 | 3,025 | 1,531 / 2,535 / 1,600 | 3,245 / 3,255 |
| layernorm_smoke | 1,046 | 2,429 | 2.32x | 1,306 (54%) | 1,123 | 1.07x | 1,029 | 1,123 | 622 / 1,153 / 641 | 1,224 / 1,229 |
| alexnet_small @0.01 | 98,980 | 319,364 | 3.23x | 206,004 (65%) | 113,360 | 1.15x | 100,185 | 113,360 | 3,629 / 6,167 / 3,814 | 117,593 / 117,614 |
| vit_micro | 37,699 | 113,516 | 3.01x | 71,685 (63%) | 41,831 | 1.11x | 38,027 | 41,831 | 3,405 / 5,810 / 3,513 | 46,483 / 46,630 |
| gpt2_mlp | 24,444 | 77,472 | 3.17x | 49,996 (65%) | 27,476 | 1.12x | 24,728 | 27,476 | 1,095 / 1,919 / 1,130 | 30,084 / 30,154 |
| gpt2_attn | 25,152 | 77,043 | 3.06x | 48,837 (63%) | 28,206 | 1.12x | 25,548 | 28,206 | 2,685 / 4,605 / 2,785 | 31,083 / 31,163 |
| gpt2_block | 49,596 | 154,515 | 3.12x | 98,833 (64%) | 55,682 | 1.12x | 50,276 | 55,682 | 3,780 / 6,524 / 3,915 | 61,167 / 61,317 |

All 42 runs exit 0 with the same final cosine per model; `dyn` = packets executed by the functional simulator. The what-if columns are the `compact` schedule with one rule removed (illegal images: 44 to 261 violating rows without R1; none without R2, i.e. the port limit never binds once R1 holds).

Reading it:

* **The stall rows are most of the increase.** The compiler packetizer emits an empty packet for every cycle
  it waits on a producer's latency (`C:packetizer.py:260-271`, `:325`; latency table
  `C:ppci/arch/atalla/latency.py`: `vreg.ld` 15, `gemm.vv` 45, reductions 20, BF16 ops 3 to 5, ...). The
  functional simulator executes them as packets, so they show up one for one in `dyn_packets`.
* **The legality rules themselves cost little.** With the stall rows removed, legal packing is within
  7% to 15% of the legacy dynamic packet count. Removing the one-per-scalar-unit rule (R1)
  from the compact schedule recovers that difference almost exactly; removing the read-port limit (R2)
  changes nothing measurable in these models.
* **Retired instructions do not change** with the packing (compiler vs compact identical; legacy differs by
  under 0.4% because its assembler has a scalar peephole pass that `compile_packetized_asm` does not run).

Are the stall rows needed? Not by the RTL rules of section 1: the scoreboard holds a packet whose inputs are
not ready. They are also not free on the cycle simulator. The six GEMM programs of
`docs/gemm_schedule_cycle_study.md`, atalla-sim a7f2209, `-O0 -p`, same inputs, with the stall packets
removed from the packetized assembly before assembly (`ATALLA_CYCLE_STRIP_STALL_ROWS=1`,
`cycle_sim/run_atalla_sim.py`):

| shape (MxNxK) | schedule | stall rows kept: default | rtl_like | warm | stall rows removed: default | Δ vs kept | Δ vs baseline | rtl_like | warm | packets fetched kept -> removed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 128x32x32 | baseline | 38,411 | 38,675 | 37,557 | 33,890 | -11.8% |  | 33,890 | 33,589 | 22,618 -> 7,388 |
| 128x32x32 | double_buffer | 37,840 | 38,167 | 36,897 | 33,201 | -12.3% | -2.0% | 33,201 | 32,929 | 22,377 -> 7,183 |
| 128x32x32 | weight_stationary | 29,646 | 29,646 | 28,646 | 25,777 | -13.1% | -23.9% | 25,777 | 25,446 | 18,055 -> 5,421 |
| 32x32x128 | baseline | 38,411 | 38,705 | 37,557 | 33,890 | -11.8% |  | 33,890 | 33,589 | 22,510 -> 7,292 |
| 32x32x128 | double_buffer | 35,231 | 35,642 | 34,274 | 30,595 | -13.2% | -9.7% | 30,595 | 30,306 | 22,083 -> 6,963 |
| 32x32x128 | weight_stationary | 37,050 | 37,556 | 36,050 | 32,404 | -12.5% | -4.4% | 32,404 | 32,073 | 22,195 -> 7,047 |

`default`, `rtl_like`, `warm` are the machine configurations of the cycle study (16 KB cold icache, per-row order;
8 KB, per-pad order; preloaded icache). Stall rows removed: 165 to 173 static packets of 430 to 438 per program.

Outputs are bit-identical to the unstripped runs, `--golden` reports every register write matching the
functional simulator in order, and `--check` (atalla-sim's dependency checker) finds nothing, in all six.
In the profile the empty packets appear as `frontend:refill` (15,267 cycles of 38,411 for the baseline
schedule): they are fetched and decoded but issue nothing. Without them the same wait shows up as
scoreboard stalls on the real dependency (`stall:hazard:gemm`, `stall:hazard:vreg_load`), and fewer
packets are fetched (22,618 -> 7,388).

What was done with this:

* **Default stays `compiler`**, stall rows included, because that is byte for byte what the RTL toolchain
  and the ELF path ship, and the point of this change is to report what they would run.
* **`ATALLA_PACKETIZER=compiler-compact`** is available as a measured, equally legal option
  (`c_emitter._compile_compiler_compact`: runs the compiler packetizer unchanged, drops rows with no
  instruction, re-encodes). It is a baseline set of its own (`compact-packetizer` rows).
* A compiler-side switch for stall rows is written up in `docs/proposals/` (not applied to the submodule).
* Instruction ordering fed to the packetizer was looked at and not pursued: the packetizer already
  reorders inside a basic block by critical path (`C:packetizer.py:272`), blocks are short at `-O0`
  (most rows hold one instruction because each statement is load, operate, store through the frame), and
  with stall rows gone the remaining gap to the unconstrained schedule is the R1 cost above. The larger
  lever is `-O2`, which the GEMM kernels do not survive yet (`docs/gemm_schedule_cycle_study.md` section 4).

Not measured: stall rows on the RTL itself (no HDL simulator on this machine); `compact` on atalla-sim for
whole models other than the `basic` single program above.

## 6. Did earlier cycle numbers use legal packets?

Yes. Every cycle count this repo has published was produced by atalla-sim compiling C with its own
compiler and `-p` (`cycle_sim/run_atalla_sim.py`, `cycle_sim/run_schedule.py` without `--as-emitted`,
`docs/crossref`): the legacy packetizer was never in that path, and atalla-sim refuses an illegal packet.
The new default does not change those programs. Verified by regenerating and rerunning the six GEMM
programs on this branch: generated C, inputs and packetized assembly are byte-identical to
`cycle_runs/sim_a7f2209_merged/`, and all 18 `-O0` cycle counts (three machine configurations) reproduce
exactly (38,411 / 37,840 / 29,646 for 128x32x32 and 38,411 / 35,231 / 37,050 for 32x32x128, default
configuration). Artifacts: `cycle_runs/legal_packets_2026-11-29/`.

What did change: the `.in` image `run_graph.py --mode schedule` writes is now runnable on atalla-sim as
emitted (table in section 3), where before it hung on the first illegal packet
(`docs/crossref/README.md`).
