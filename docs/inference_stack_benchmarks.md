# Inference-stack benchmarks (atalla-inference ELF on functional sim + atalla-sim)

Status: measured 2026-11-29 on the verified compatible set. Results:
`docs/baselines-inference-2026-11-29/README.md`. Code: `bench/inference/`.

Evidence labels used in this document: **measured** = produced by a command
run for this document, with the artifact committed; **read** = read in the
code at the stated SHA; **claim** = stated in another repo's README and not
reproduced here.

## 1. Why this exists

The 2026-11-29 repository audit (`docs/atalla_repo_map_2026-11-29.md`,
sections 4, 7, 8) found that the compiler, simulator and RTL teams run whole
models through `atalla-inference` + `atalla-kernels`: one linked ELF per
model, executed unchanged on the functional simulator, on cycle-accurate
`atalla-sim` and (after `elf2mem.py`) on RTL. `atalla-models` compiles one
standalone program per FX node, has no ELF output and has no interface to
atalla-sim or RTL, so its numbers describe a path nobody else executes.

`bench/inference/` lets the Software Benchmarking harness measure the path
that is in use. It builds nothing of its own: the model ELF, the kernels, the
compiler policy, both simulators and the numerical verifier are the other
teams' code at stated SHAs. The harness adds provenance, read-only observers
for per-layer attribution, and an ingest step into the existing
`summary.json` schema.

## 2. How a run is produced

```
python bench/inference/run_inference_benchmark.py --stack-root <dir> --model alexnet_small --scale 0.01
```

`run_inference_benchmark.py` (needs only git and the standard library):

1. resolves the six checkouts, records SHA / branch / `git describe` / dirty
   flag for each, the SHAs atalla-inference pins as gitlinks, and refuses to
   run if a checkout is not at the expected SHA (default: the verified set);
2. launches `sb_stack_runner.py` in a Python that has torch, numpy and pillow,
   with `cwd` = the atalla-inference checkout, logging to `run.log`;
3. calls `sb_ingest.summarize()` on the `raw/` directory the runner wrote.

`sb_stack_runner.py` calls the other teams' entry points without modifying
their files:

| Step | Entry point (atalla-inference 0707ac4 unless noted) | What it does (read) |
|---|---|---|
| Build | `build_model.build(model, out_dir, seed, scale)` | FX-trace, emit `graph_schedule.c`, compile every source with `compile_kernels.py` (ppci API, O2, `packetize=True`), link code + DRAM image into `output.elf`, write `kernel_manifest.json`, `tensor_manifest.json` |
| atalla-sim run + check | `verify_model.verify(..., backend="cycle-accurate")` | rebuilds the same ELF, `scheduler.elf.load_elf`, `build_atalla_platform(strict=True)`, ticks until halt, compares every scheduled result with the BF16 PyTorch graph, writes `numerical_report.json` |
| Functional run | `inference.run_functional_elf(elf, ...)` | converts the ELF to `.in`, runs `atalla-functional-sim` through `functional_fourpad.fourpad_run` with four scratchpads |
| Trained checkpoint | `inference.infer(weights, image, out_dir, limit, sim_root, functional_root, backend)` once per backend | loads the checkpoint, prepares the image, builds the ELF, runs it, writes `inference.json` |

`verify_model.py --backend functional` is not used: at 0707ac4 it passes two
scratchpads and flips the GEMM operand, and fails (audit, section 4.1).
`inference.run_functional_elf` is the functional path that works at this SHA.

What the runner adds (all read-only with respect to simulator state):

* **atalla-sim**: `atalla.atalla_platform.build_atalla_platform` is wrapped so
  that atalla-inference's call also gets `profile=True`. That attaches
  atalla-sim's own `PerfMonitor` and per-packet `Profiler`. A third observer
  of the same kind (`LayerObserver`, ticked after them) charges each cycle to
  the kernel call in flight.
* **functional sim**: `Memory.read_instr` is wrapped to see each fetched
  packet address, and the `ExecuteUnit`'s `PerfMetrics` are snapshotted at
  kernel-call boundaries.
* **accuracy on the functional sim, and for checkpoint runs**:
  `compare_layers()` in the runner repeats `verify_model.verify`'s comparison
  (same FX capture, same `read_tensor`, same `compare_cosine_max_mean`, same
  atol / rtol) on the memory of either simulator, and adds rel-L2 / rel-max
  and a bit-for-bit comparison between the two simulators.

Checks that the observers did not change the result (measured, every run):
the cycle count equals the one `verify_model` reports and the audit's
un-instrumented count; `sb_cycle_report.json` equals `numerical_report.json`
field by field (`sb_matches_upstream_report`); per-layer cycles plus glue plus
halt drain equal the total (`cross_checks.layer_cycle_sum_equals_cycles`).

### Files in a run directory

| File | Written by | Content |
|---|---|---|
| `run.log` | harness | first line = exact runner command; then stdout+stderr of atalla-inference and the runner |
| `config.json` | harness | provenance: every repo's path, SHA, branch, describe, commit date, dirty flag, the atalla-inference gitlink it should equal, expected-SHA prefix; commands; host; UTC time; wall seconds |
| `summary.json` | `sb_ingest.py` | harness schema + `inference_stack` block (section 3) |
| `layers.csv` | `sb_ingest.py` | one row per kernel call |
| `raw/kernel_manifest.json`, `raw/tensor_manifest.json`, `raw/numerical_report.json`, `raw/inference.<backend>.json` | atalla-inference | copied byte for byte |
| `raw/functional_perf.out` | atalla-functional-sim | its `PerfMetrics` dump |
| `raw/atalla_sim_perf.json` | atalla-sim | `PerfMonitor.report()` |
| `raw/atalla_sim_profile.json` | atalla-sim | `Profiler.report()` rolled up by ELF function symbol, plus the 40 hottest packets |
| `raw/sb_layer_attribution.json`, `raw/sb_functional_report.json`, `raw/sb_cycle_report.json`, `raw/sb_schedule_calls.json`, `raw/sb_runner_meta.json` | runner | Software Benchmarking measurements and metadata (`sb_` prefix) |

The build tree (ELF, objects, simulator memory dumps) goes to `--work-root`
(default `out/inference-work/`, git-ignored). The ELF is identified by
`provenance.elf_sha256`.

## 3. What each number is

`summary.json` has every key `bench/run_benchmark.py` writes
(`bench/inference/tests/test_sb_ingest.py::test_harness_key_list_matches_run_benchmark`
fails if that list drifts). Keys with no equivalent are `null`.

| `summary.json` key | Source | Notes |
|---|---|---|
| `cycles` | atalla-sim `PerfMonitor.report().cycles` (= `numerical_report.json.cycles`) | cycle-accurate model, see section 5 for its configuration |
| `stalls` | sum of `cycle_breakdown` buckets starting with `stall` | cycles in which decode 2 held a packet back |
| `dyn_packets` | functional sim `packets_executed` | includes packets whose four slots are all NOP. This is the count atalla-inference prints as "packets" |
| `dyn_packets_non_nop` (new) | functional sim `packets_executed_non_nop` | equals atalla-sim's issued-packet count in every run (`cross_checks.packets_equal`) |
| `retired_instructions` | functional sim `instructions_executed` | equals atalla-sim's issued op count (`cross_checks.ops_equal`) |
| `sched_packets`, `sched_slots_filled`, `static_fill` | functional sim `packets_static_total`, `packet_slots_filled`, `/ packet_slots_total` | whole linked ELF, including library code a model never calls |
| `dynamic_fill` | `packet_slots_executed_filled / packet_slots_executed` | denominator includes NOP packets |
| `sched_slot_histogram` | `null` | not produced by this path |
| `bytes_loaded`, `bytes_written`, `bytes_*_sp0/sp1`, `bytes_total` | functional sim SDMA byte counters | SP2 / SP3 traffic is in the totals but has no per-pad counter in the simulator |
| `flops`, `flops_matmul/vector/scalar` | functional sim counters | **counted by the simulator**, not analytic as in the legacy path. vector + matmul equals atalla-sim's lane + array FLOPs (`cross_checks.flops_equal`) |
| `dyn_retired_<class>` | functional sim | same eight classes as the legacy harness |
| `final_cosine`, `max_abs_error` | last scheduled node, from `numerical_report.json` (atalla-sim vs PyTorch); for checkpoint runs from `sb_cycle_report.json` | |
| `rel_l2`, `rel_max` | runner `compare_layers`, same definitions as `docs/benchmark_metrics.md` | |
| `strict_pass`, `strict_fail_reasons` | all of: `numerical_report.passed`, runner's atalla-sim comparison, runner's functional comparison | pass rule is atalla-inference's: every element within atol 0.01 + rtol 0.03 of PyTorch. This is a different rule from `run_graph.py --strict-end` |
| `validate_inputs` | constant `chained (single linked ELF)` | each layer consumes the simulated output of the previous one inside one program |
| `coverage_emulated` / `coverage_total_nodes` | `len(kernel_manifest.bindings)` | a node folded into its consumer (e.g. `mul` into `add` as a scale) has a binding but no call, so this can exceed `emulated_layer_count` |
| `emulated_layer_count`, `layers[]` | kernel calls parsed from `graph_schedule.c`, matched to bindings | |
| `provenance.*` | `config.json` + `sb_runner_meta.json` | legacy keys plus `atalla_inference_sha`, `atalla_kernels_sha`, `atalla_sim_sha`, `datasets_sha`, `repos{}`, `elf_sha256`, `compiler_opt_level`, `compiler_policy`, `ppci_imported_from`, `atalla_sim_config{}`, `functional_sim_config{}` |

`inference_stack` block:

| Key | Content |
|---|---|
| `cycle_accurate.cycle_breakdown` | atalla-sim's buckets, verbatim: every cycle is in exactly one of `issue`, `stall:<cause>`, `frontend:icache`, `frontend:refill`, `halt:drain` |
| `cycle_accurate.cycle_shares` | the same, as fractions that sum to 1: `issue`, `frontend_icache_miss`, `frontend_refill_after_flush`, `stall_register_hazard` (with `stall_hazard_waiting_on` by producing unit), `stall_other`, `halt_drain` |
| `cycle_accurate.unit_busy`, `unit_utilisation` | cycles in which a unit had work / total cycles: `systolic_array` (MAC activity), `gsau`, `vector_lanes`, `vector_load_store` (per VLSU), `transpose`, `scalar_execute` (per EX unit), `scalar_lsu`, `dcache`, `sdma` (per scratchpad), `dram_channel`. Units overlap; these do not sum to 1 |
| `cycle_accurate.instruction_mix`, `instruction_mix_by_unit` | ops issued by atalla-sim class, and rolled up to scalar / scalar_mem / branch / vector / vector_mem / systolic / sdma |
| `cycle_accurate.issue`, `memory`, `work` | atalla-sim verbatim: packets and ops per cycle, slot fill, flushes; DRAM bursts and bytes per master (icache, dcache, four scratchpads), icache fills and wait cycles, dcache stats; FLOPs per cycle, array MAC utilisation, arithmetic intensity against real DRAM bytes |
| `cycle_accurate.cycles_by_function`, `top_packets` | Profiler rows grouped by ELF function symbol; 40 hottest packets with their wait causes |
| `functional.perf` | the whole `functional_perf.out` |
| `accuracy` | layers passed / total, minimum cosine, maximum absolute error, `bit_exact_functional_vs_cycle_all_layers` |
| `cross_checks` | independent counters of the two simulators that should agree for one ELF |
| `attribution` | glue and halt-drain rows, validity flags |
| `inference` | `inference.json` per backend (checkpoint runs) |

### Per-layer attribution rule

A layer is one kernel call in `run_graph`. The tracker watches the stream of
issued packet addresses (atalla-sim: the packet in the D2/EX latch when
`PerfMonitor` counts an issue; functional sim: each `read_instr`). A layer
starts when a packet outside `run_graph` / `main` / the boot stub is issued
after one inside them, and ends when control is back in `run_graph`. The
list of entered functions must equal the list of calls parsed from
`graph_schedule.c`, otherwise the attribution is marked invalid and
`sb_ingest` drops the per-layer cycle columns and writes a note.

Per layer the summary has: `cycles`, `cycle_share`, `cycle_breakdown` /
`cycle_shares`, `cycles_by_function`, `unit_busy_cycles` /
`unit_utilisation`, `instruction_mix`, `ca_packets_issued`, `icache_fills`,
`dram_bytes`, `array_mac_ops` (atalla-sim), and the legacy columns
`dyn_packets`, `retired_instructions`, `bytes_*`, `flops*`, `dyn_retired_*`
(functional sim deltas), plus accuracy on both simulators.

Boundary effects (read from the observer code; small in the measured runs):

* Front-end cycles spent fetching a kernel's first packets are counted as
  glue until that kernel's first packet issues; work still in flight when a
  kernel returns (DMA, dcache writebacks) is charged to whatever issues next.
* For front-end buckets the "function" is the fetch PC, which can be a
  wrong-path address; that is why a layer's `cycles_by_function` can show a
  few cycles in an unrelated function.
* A kernel that calls another kernel is one layer; `cycles_by_function` shows
  the callee split.

## 4. Simulator configuration behind the cycle numbers

Recorded per run in `provenance.atalla_sim_config` (measured from the live
platform object, not copied from documentation):

* atalla-sim 42245aa, package version 1.3.0 (`git describe`: v1.3.0-6-g42245aa),
  79 opcodes.
* Platform built by atalla-inference with `build_atalla_platform(strict=True)`
  and otherwise that function's defaults, which are the values in
  `configs/atalla-0x01.toml`: MEISSA 32x32 systolic array, 16 lanes, vector
  length 32, four scratchpads.
* Instruction cache: 128 lines x 64 B = **8 KB**, direct-mapped, **cold** at
  start. (The RTL contract in the audit lists 16 KB; at this atalla-sim SHA
  `src/scheduler/icache.py` has `LINES = 128`.)
* Data cache 4 KB, 4-way, 64 B lines.
* DRAM: **fixed latency of 6 cycles**, 8-byte bursts, no AXI bus, no Ramulator
  DDR4 model.
* Pure-Python models; the optional native extension was not built.
* Compiler optimisation: `build_model.compile_c` default `-O 2` through
  `compile_kernels.py` (callee-save x9, x11, x18-x27; the CFG CleanPass is
  omitted for `conv_2d_nchw_fchw.c`, `pooling_nchw_max.c`, `layout.c`,
  `graph_tiles.c`); packetised by the compiler.

Cycle counts change with the atalla-sim SHA and configuration: the audit
measured `basic` at 36,940 cycles on 42245aa and 35,643 on a7f2209. Quote the
SHA with every cycle number.

## 5. Results at the verified set (measured 2026-11-29)

Stack: atalla-inference 0707ac4, atalla-kernels 760e389, compiler 4830deaa,
functional sim d3bff9d, atalla-sim 42245aa, datasets c660570; every checkout
clean and equal to atalla-inference's gitlink. Full tables, per-layer rows and
the exact commands: `docs/baselines-inference-2026-11-29/README.md`.

| Run | Cycles (atalla-sim) | Stall cycles | Dyn packets (fsim) | Non-NOP packets | Retired instrs | Layers within tolerance | fsim == atalla-sim bit-exact | ELF sha256 |
|---|---|---|---|---|---|---|---|---|
| `basic` (seed 42) | 36,940 | 13,315 | 16,393 | 5,205 | 5,666 | 9/9 | yes, 9/9 | `07c162815f9873a7...` |
| `alexnet_small` scale 0.01 (seed 42, random input) | 4,772,253 | 1,945,996 | 1,749,271 | 1,452,612 | 1,668,408 | 22/22 | yes, 22/22 | `1d56f6d49edecb88...` |
| `shapes-low.pt` + `tests/tri_wide.jpg` (trained, scale 0.03125) | 7,639,820 | 3,348,561 | 2,902,293 | 2,304,087 | 2,660,038 | 14/22 | yes, 22/22 | `d536687ff7814588...` |

Cross-checks that hold in all three runs (measured; `inference_stack.cross_checks`):
functional-sim non-NOP packets = atalla-sim issued packets; functional-sim
retired instructions = atalla-sim issued ops; functional-sim vector + matmul
FLOPs = atalla-sim lane + array FLOPs; per-layer cycles + glue + halt drain =
total cycles; the runner's atalla-sim comparison equals atalla-inference's
`numerical_report.json` (`basic`, `alexnet_small`).

The shapes checkpoint predicts `triangle` with softmax confidence 0.98997 and
logits [-2.875, -1.3125, -2.015625, 3.8125] on both simulators. Eight of its
22 layers (conv2d_4, relu_4, pool_2, flatten, add, relu_5, matmul_1, add_1)
are outside atol 0.01 + rtol 0.03 of PyTorch (largest absolute error among
the failing layers 0.0390625; minimum cosine over all layers 0.999941), so
`strict_pass` is `false` for that run. The RTL repo's README reports the same
eight-layer deviation and uses bit-exactness against the functional sim as
the criterion for this case; that criterion holds here between the two
simulators.

What the atalla-sim reports say about `alexnet_small` scale 0.01 (measured):

* **Where cycles go:** 30.4% issue a packet, 38.0% are register-hazard stalls
  (24.2% waiting on a scalar ALU result, 6.0% on a scalar load), 15.2% are
  instruction-cache misses, 13.6% are front-end refill after a flush
  (143,607 flushes), 2.8% other stalls.
* **Unit utilisation:** the systolic array is active in 1.2% of cycles (MAC
  utilisation 0.036% of 32x32 cells x cycles), vector lanes 2.6%, each SDMA at
  most 0.5%, scalar load/store unit 10.9%, dcache 10.4%, DRAM channel 12.6%.
* **Instruction mix:** of 1,668,408 ops, 68.5% scalar ALU / BF16 / convert,
  17.0% branches, 9.2% scalar load/store, 3.9% vector lane, 1.0% vector
  register load/store, 0.2% systolic (gemm + lw.vi), 0.1% SDMA.
* **By operator:** conv2d 86.9% of cycles (the first conv layer alone
  2,956,268 cycles, 61.9%), max_pool2d 11.1%, matmul 0.86%, relu 0.64%,
  add 0.32%, flatten 0.21%; glue 2,057 cycles, halt drain 312.
* **By function:** `atalla_stage_row` 52.5% and `atalla_extract_row` 15.1%
  (the on-device im2col gather and result scatter in atalla-kernels
  `graph_tiles.c`), `conv_kernel` 11.4%, `maxpool_kernel` 9.5%,
  `atalla_write_value` 4.9%, `atalla_compute_tile` 4.6%, `matmul_kernel` 0.9%.
* **Hottest packet:** `bne.s` at `atalla_stage_row_block3+120`: 132,922
  cycles for 11,776 issues, 121,054 of them waiting on a scalar load.
* **Memory:** 67,667 icache line fills; the icache read 4,330,688 bytes from
  DRAM, the four scratchpads moved 251,264 bytes and the dcache 242,112.

Read together: at this scale (1 to 3 channels per conv layer) the model's
cycle count on atalla-sim is set by scalar address-generation code, branch
flushes and instruction-cache refills, not by the systolic array or DMA.
That statement is about this model size and this simulator configuration
(8 KB cold icache, fixed 6-cycle DRAM); it is not a statement about RTL.

Host wall-clock (`elapsed_s_wall`, per-backend `elapsed_s`) is recorded but is
not a hardware metric and is not reproducible: the runs shared the machine
with other jobs (load average above 100) and the laptop slept during the
checkpoint run.

## 6. Relation to RTL

No RTL simulation was run for this document.

What was measured: the ELFs built here are byte-identical to the two ELFs
checked into the RTL repo (`SoCETOrganization/atalla` at 40b7fcd9,
`FA26_integration_memory`, `tb/elf/alexnet_small/`). `build_inference_readme.py
--rtl-repo` computes the sha256 of `git show 40b7fcd9:<path>`:

| RTL repo file | sha256 | Run here with the same ELF sha256 |
|---|---|---|
| `tb/elf/alexnet_small/alexnet_small.elf` | `1d56f6d49edecb880f2b8b8dae023d57e2118bf43193f18fd98c577aaedd0a92` | `alexnet_small__scale0.01__20261129-1634` |
| `tb/elf/alexnet_small/shapes_triangle.elf` | `d536687ff7814588ebe01fa4557959b307532ed760ab67b0a00edfd32279c213` | `alexnet_small_checkpoint__shapes-low-tri_wide__20261129-1634` |

So the per-layer packet counts, instruction mix and accuracy in section 5
describe exactly the programs the RTL testbench runs (`run_alexnet.sh`
converts the ELF with `tb/elf/elf2mem.py` and checks the DRAM dump with
`check_alexnet.py`).

What the RTL repo's README states (`tb/elf/alexnet_small/README.md` at
40b7fcd9, section "Reference results"). These are **claims from that README**,
labelled by whether this document reproduced them:

| README statement | Status here |
|---|---|
| `random`: all 22 layers pass on atalla-sim, 4,772,253 cycles | reproduced: 4,772,253 cycles, 22/22 |
| `random`: all 22 layers pass on the Verilator RTL, 6,058,305 cycles | **claim, not reproduced** |
| `triangle`: functional sim 2,902,293 packets | reproduced: 2,902,293 |
| `triangle`: atalla-sim 7,639,820 cycles, same logits as the functional sim | reproduced: 7,639,820 cycles; logits identical on both simulators |
| `triangle`: Verilator RTL 9,703,180 cycles, matches the functional sim bit for bit in all 22 layers, predicts triangle 99.0% | **claim, not reproduced** |
| `triangle`: 8 of 22 layers (conv2d_4 to add_1) outside atol 0.01 vs PyTorch | reproduced on both simulators (same eight layers) |
| PyTorch gives triangle 99.1% | not checked |

If the two RTL cycle claims are taken at face value, the RTL count is 1.27
times the atalla-sim count measured here in both cases (6,058,305 / 4,772,253
= 1.2695; 9,703,180 / 7,639,820 = 1.2701). Nothing in this repository
explains that ratio. Known configuration differences that could contribute
(read, not quantified): atalla-sim here uses a fixed 6-cycle DRAM and an 8 KB
instruction cache, while the audit's reading of the RTL lists a 16 KB
direct-mapped icache and the README's Questa flow uses a Micron DDR model;
the README does not state the memory model of the Verilator run. Until
someone runs both with matched memory configuration, treat atalla-sim cycles
as a model of the pipeline and scheduler with idealised DRAM, not as an RTL
cycle prediction.

For kernel-level RTL numbers (the eight `p1_add ... p8_gelu` programs under
`tb/unit/memory/axi_adapters/system_prog/kernels`) this harness has no path;
they are built with `atalla_cc -O 2 -p -S`, not through atalla-inference.

## 7. How these differ from the legacy per-node atalla-models numbers

The legacy rows in `docs/baselines/` come from `bench/run_benchmark.py` ->
`atalla-graph/run_graph.py`: one standalone program per FX node, compiled with
`python -m ppci atalla_cc -m atalla -S` (no `-p`, no `-O`) and packetised by
the functional simulator's legacy `compile_asm` scheduler
(`atalla-graph/codegen/c_emitter.py:1622-1654`, read), run on functional sim
f159f0d, with Python moving tensors between nodes.

Same model (AlexNetSmall, scale 0.01, seed 42, same node names), measured
both ways. Legacy: `docs/baselines/alexnet_small__scale0.01-chained__20261104-1458`.
ELF: `docs/baselines-inference-2026-11-29/alexnet_small__scale0.01__20261129-1634`.

| Metric (functional sim unless noted) | Legacy per-node | atalla-inference ELF | ELF / legacy |
|---|---|---|---|
| Final cosine vs PyTorch | 0.9999991720 | 0.9999991720 | |
| Max abs error, final output | 0.00048828125 | 0.00048828125 | 1.00x |
| Layers executed on the simulator | 21 (+4 passthrough on the host) | 22 (0 passthrough) | |
| Static packets | 3,720 (sum of 21 programs) | 2,700 (one ELF) | 0.73x |
| Static slot fill | 29.4% | 22.2% | |
| Dynamic packets | 101,215 | 1,749,271 | 17.28x |
| Dynamic packets excluding all-NOP packets | not recorded | 1,452,612 | |
| Retired instructions | 119,805 | 1,668,408 | 13.93x |
| Retired: scalar_alu | 38,951 | 1,086,635 | 27.90x |
| Retired: branch_control | 10,481 | 283,199 | 27.02x |
| Retired: scalar_mem | 40,882 | 154,164 | 3.77x |
| Retired: vector_alu | 1,738 | 63,191 | 36.36x |
| Retired: vector_mem | 22,479 | 16,969 | 0.75x |
| Retired: gemm_systolic | 3,208 | 3,456 | 1.08x |
| Retired: sdma | 301 | 2,271 | 7.54x |
| SDMA bytes loaded / written | 97,652 / 9,276 | 187,264 / 51,328 | 1.92x / 5.53x |
| FLOPs | 3,124,918 (analytic) | 6,637,712 (counted) | 2.12x |
| FLOPs matmul | 3,031,040 | 3,538,944 | 1.17x |
| Cycles | not measurable | 4,772,253 (atalla-sim 42245aa) | |

The per-layer version of this table is in
`docs/baselines-inference-2026-11-29/README.md`.

Why they differ. Each reason is tied to a measured row or to code that was
read; none of them is a defect in either measurement.

1. **The ELF contains the whole program; the legacy path measures kernels in
   isolation.** Legacy `conv` nodes get their im2col matrix from host Python
   (`c_emitter.py:329` calls the functional sim's `build_conv_tiled.im2col`)
   and the emitted program is a GEMM. In the ELF, `conv_kernel` gathers
   im2col rows on the device (`atalla_stage_row`, `atalla_extract_row` in
   atalla-kernels `graph_tiles.c`, called from `conv_2d_nchw_fchw.c`).
   Measured: the five conv layers retire 11.8x to 14.8x more instructions
   in the ELF, while the systolic work is the same (conv2d: 2,048 gemm-class
   instructions and 2,097,152 matmul FLOPs in both).
2. **Max pooling is scalar code in the ELF.** `pool` retires 1,006
   instructions per-node and 122,590 in the ELF (121.9x); its ELF instruction
   mix is 89,158 scalar and 16,714 branch ops against 512 vector-lane ops.
3. **Nodes the legacy path leaves on the host run on the device.** `flatten`
   is a passthrough in the legacy run and a kernel call (3,609 instructions,
   10,009 cycles) in the ELF; so is every hand-off between layers.
4. **Padded tiles.** atalla-inference stores every tensor as padded 32x32
   BF16 tiles (2,048 bytes) and its kernels process whole tiles. `relu_2`
   (1x3x8x8) loads 384 bytes per-node and 6,144 bytes in the ELF. The legacy
   FC `matmul` nodes retire slightly more instructions than the ELF's
   (ELF / legacy 0.59x to 0.81x) but the ELF's counted matmul FLOPs are
   131,072 against an analytic 4,096, because the array computes full tiles.
5. **FLOPs are counted, not analytic.** The legacy harness derives FLOPs from
   operator geometry. Here they are the functional simulator's counters and
   include the scalar and vector arithmetic of address generation (ELF vector
   FLOPs 2,022,112 against 55,616).
6. **Different packetiser and optimisation level.** Legacy: no `-O`, no `-p`,
   packets formed by the simulator's legacy scheduler (the compiler team
   documents it as more permissive than hardware; audit section 4.1). ELF:
   compiler `-O 2` with the compiler's packetiser. The ELF's executed stream
   contains 296,659 packets with no non-NOP instruction (17.0% of 1,749,271);
   atalla-sim does not count those as issued. Static and dynamic fill are
   therefore not comparable between the two paths.
7. **Different pins.** Legacy: compiler 351b5fab, functional sim f159f0d. ELF:
   compiler 4830deaa, functional sim d3bff9d (which changed `lw.vi` load
   order; atalla-models main does not produce correct output on d3bff9d,
   audit section 7).

Consequences for reporting:

* Legacy rows answer "how much work is one kernel, given inputs the host
  prepared". ELF rows answer "what does the accelerator execute to run the
  model". For `alexnet_small` at scale 0.01 the second is 13.9x the first in
  retired instructions, and the difference is almost entirely scalar and
  branch instructions.
* Only the ELF rows have cycles, and only they describe a program that also
  runs on RTL.
* Models that atalla-inference cannot build (ViT micro, GPT-2 blocks:
  layernorm, softmax, GELU, attention have no callable kernel in
  atalla-kernels 760e389) exist only as legacy rows. Their numbers carry the
  caveats above and have no cycle or RTL counterpart.
* `docs/benchmark_metrics.md` still says cycles are not measured; that is
  true for the legacy path and no longer true for this one.

## 8. Limits of these numbers

Not measured or not verified here:

* Any RTL run (section 6).
* atalla-sim with the DDR4 / Ramulator configuration
  (`configs/atalla-0x01-ddr4.toml`), a warm icache, or any SHA other than
  42245aa. The audit measured `basic` at 35,643 cycles on a7f2209.
* More than one seed or input per model. `basic` and `alexnet_small` use
  atalla-inference's seed-42 random weights and input; the checkpoint run uses
  one image.
* `verify_model.py --backend functional` (broken at 0707ac4; not used).
* Why the compiler's packetiser emits all-NOP packets, and what they cost on
  RTL. Only their count is reported.
* Per-scratchpad byte counts for SP2 / SP3 on the functional sim (no counter).

Provenance caveat: `provenance.atalla_models_sha` in the three committed runs
is a4bfa93 (`main`), the commit the worktree was based on; `bench/inference/`
was uncommitted at run time and was committed afterwards on
`close/inference-ingest`. After the runs started, `sb_ingest.py` gained the
per-layer `retired_instructions` fix, the `dyn_packets_non_nop` columns and
the `cross_checks` block, and the three `summary.json` / `layers.csv` files
were regenerated from the unchanged `raw/` directories with
`python bench/inference/sb_ingest.py <run_dir>`. `sb_stack_runner.py` changed
only in how it looks up `build_atalla_platform`'s signature (a `basic` re-run
gave the same `atalla_sim_config` and the same counts).

## 9. Reproduce

```bash
S=<dir with the six checkouts at the verified SHAs>     # see bench/inference/README.md
PY=<python with torch, numpy, pillow>
O=docs/baselines-inference-2026-11-29

$PY bench/inference/run_inference_benchmark.py --stack-root $S --link-submodules --model basic --out-root $O --python $PY
$PY bench/inference/run_inference_benchmark.py --stack-root $S --model alexnet_small --scale 0.01 --out-root $O --python $PY
$PY bench/inference/run_inference_benchmark.py --stack-root $S --weights weights/shapes-low.pt \
    --image tests/tri_wide.jpg --tag shapes-low-tri_wide --out-root $O --python $PY

python bench/inference/build_inference_readme.py --baselines $O \
    --legacy-run docs/baselines/alexnet_small__scale0.01-chained__20261104-1458 \
    --rtl-repo <atalla checkout> --rtl-rev 40b7fcd9

python -m pytest -q bench/inference/tests        # ingest tests, no toolchain needed
```

Environment used: Python 3.11.6, torch 2.10.0, numpy 2.2.4 (recorded per run in
`provenance`). `ppci` was imported from the compiler checkout, not from
site-packages (`provenance.ppci_imported_from`).

`bench/build_workbook.py --baselines docs/baselines-inference-2026-11-29`
can read these `summary.json` files because the legacy keys are all present;
that was not run for this document, and the workbook has no columns for the
`inference_stack` block.
