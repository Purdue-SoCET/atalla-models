# Atalla benchmark metrics

This document defines every column of the benchmark table produced by
`bench/run_benchmark.py` (per run: `docs/baselines/<run>/summary.json`) and
collected by `bench/build_workbook.py` into
`output/Atalla_Benchmarking_Workbook.xlsx` and `docs/baselines/README.md`.

Every value comes from the **functional simulator** path driven by
`atalla-graph/run_graph.py --mode validate --metrics-json ...`. The harness
never computes a metric itself; it only renames and rolls up keys from the
`metrics.json` that `run_graph.py` writes. The exact source key is given for
each metric so a row can be traced back to the raw file.

## How a run is produced

```
cd atalla-models        # repo root, submodules at the pins
python bench/run_benchmark.py --model basic --tag strict-chained --seed 42    # strict gate is the default
python bench/build_workbook.py
```

`run_benchmark.py` executes, with `cwd = atalla-graph/`:

```
python run_graph.py --model <M> --mode validate [--scale S] [--seed N] \
    --out-dir <run>/out --metrics-json <run>/metrics.json \
    --layer-metrics-csv <run>/layers.csv [extra args]
```

Environment switches that `run_graph.py` reads (e.g. `ATALLA_SDPA_FLASH=1`
for the fused flash-attention trial on ViT Micro) are passed with
`--env KEY=VAL` and recorded in `config.json`/`summary.json.flags`.
`--dry-run` prints the command without running it.

It writes to `docs/baselines/<model>__<tag>__<YYYYMMDD-HHMM>/`:

| file | content |
|---|---|
| `run.log` | stdout+stderr of `run_graph.py` (the exact command is the first line) |
| `config.json` | provenance: model, scale, seed (requested and effective), flags, shapes of every emulated node, git SHA/branch/dirty of the atalla-models worktree and of the `aihw-ppci-compiler` and `functional_sim` submodules, python/torch/numpy versions, hostname, platform, UTC timestamp, wall-clock elapsed seconds, return code, notes |
| `metrics.json` | raw `run_graph.py --metrics-json` output |
| `layers.csv` (+ `layers_template_summary.csv`) | raw `run_graph.py --layer-metrics-csv` output |
| `summary.json` | Sprint-2 columns (below) + `layers[]` rows + `provenance` block; missing keys are `null`, never an error |
| `out/` | graph dump, generated `.c`, assembled `.s`, `.in` inputs, sim `*_mem.out` / `*_perf.out` per kernel |

`run_graph.py` on `main` accepts `--seed` (default 0). For older checkouts
whose `run_graph.py` rejects `--seed`, the harness retries without it and
records a note; `seed` in `summary.json` is then the effective seed (42, which
those versions hard-coded) and `seed_requested` is what was asked for.

## Metric definitions

Key notation: `metrics.json` path `->` `summary.json` field. `agg` =
`aggregate_metrics`, `km[]` = `kernel_metrics[]` (one entry per emulated
layer), `e2e` = `end_to_end`.

### Output accuracy

| Metric | Functional-sim value | Meaning | Why it matters |
|---|---|---|---|
| Final cosine | `e2e.cos_sim -> final_cosine` | Cosine similarity of the final chained Atalla output vs the PyTorch reference output | One headline number for "did the model run correctly on Atalla"; 1.0 = same direction |
| rel-L2 | `e2e.rel_l2_error -> rel_l2` | `‖emu − ref‖₂ / ‖ref‖₂` on the final output | Scale-aware error; catches magnitude errors cosine hides |
| rel-max | `e2e.rel_max_abs_error -> rel_max` | `max|emu − ref| / max|ref|` on the final output | Worst single element; catches one bad tile that averages away |
| Max abs error | `e2e.max_abs_error -> max_abs_error` | absolute worst element | Debug aid for the two above |
| Strict pass | `strict_pass`, `strict_fail_reasons`, `verdict` (evaluated on every chained run; enforced by default, `--relaxed-end` opts out) | `run_graph.py` asserts cos ≥ 0.999, rel-L2 ≤ 0.02, rel-max ≤ 0.05 (and gradient/loss checks in `--training`) | Pass/fail gate for CI-style regression |

### Per-node accuracy

| Metric | Functional-sim value | Meaning | Why it matters |
|---|---|---|---|
| Per-layer cosine / rel-L2 / rel-max | `km[].cos_sim`, `km[].rel_l2_error`, `km[].rel_max_abs_error -> layers[].cos_sim / rel_l2 / rel_max` | Same metrics per emulated node, computed against the reference activation of that node | Localises which kernel introduces error |
| Validate-inputs mode | `validate_inputs` | `chained`: emulated output of node *i−1* feeds node *i* (true end-to-end; per-layer error accumulates). `oracle`: every node gets reference inputs (per-layer error isolated; final output can look right even when a matmul is wrong) | The two modes are **not comparable** row-to-row; the baseline table uses `chained` |

### Target coverage

| Metric | Functional-sim value | Meaning | Why it matters |
|---|---|---|---|
| Coverage E / N / P | `stats.emulated / stats.numpy / stats.passthrough -> coverage_emulated / coverage_numpy / coverage_passthrough` (fallback: count of `km[].backend` values, see `backend_values_seen`) | Number of FX graph nodes executed on the Atalla functional sim (**E**mulated), in the NumPy fallback kernel (**N**), or **P**assed through from the PyTorch reference (reshapes, unsupported ops) | Says how much of the model actually ran on Atalla. A perfect cosine with low E means little |
| Total nodes | `stats.total -> coverage_total_nodes` | nodes in the lowered FX graph | denominator for coverage |
| Emulated layers | `agg.emulated_layer_count -> emulated_layer_count` | length of `km[]` | should equal Coverage E |

Observed `km[].backend` values so far: `emulator`. `run_graph.py` also labels
nodes `numpy` (fallback kernels) and `passthrough` in its `stats` block; the
latter never appear in `km[]`, which is why `stats` is the authoritative source.

### Packet work

| Metric | Functional-sim value | Meaning | Why it matters |
|---|---|---|---|
| Scheduled packets | `agg.total_sched_packets -> sched_packets` | Static packet (VLIW bundle, ≤ 4 slots) count in the compiled program, summed over emulated kernels | Code size / static ILP proxy |
| Dynamic packets | `agg.total_emu_packets -> dyn_packets` | Packets actually issued by the functional sim (loops unrolled at run time) | Closest available proxy for issue cycles; the sim has no stall model |
| Retired instructions | `agg.total_emu_instructions_retired -> retired_instructions` | Slot-instructions retired at run time | Work actually done |
| Static fill | `agg.aggregate_static_slot_efficiency -> static_fill` | `total_sched_slots_filled / (4 × sched_packets)` | How well the scheduler packs bundles |
| Dynamic fill | `agg.aggregate_dynamic_slot_efficiency -> dynamic_fill` | `retired_instructions / (4 × dyn_packets)` | Run-time bundle utilisation |
| Slot histogram | `agg.aggregate_sched_slot_histogram -> sched_slot_histogram` | `{slots_filled: packet_count}` | Shows whether fill is dominated by 1-wide packets |
| Retired by class | `agg.total_dyn_retired_<c> -> dyn_retired_<c>` for `c ∈ {branch_control, sdma, scalar_mem, scalar_alu, vector_mem, vector_alu, gemm_systolic, move_convert}` | Retired-instruction mix per execution class | Instruction mix; the `O_*` operands of the future cost model |

### External traffic (data movement)

| Metric | Functional-sim value | Meaning | Why it matters |
|---|---|---|---|
| Bytes loaded / written | `agg.total_bytes_loaded / agg.total_bytes_written -> bytes_loaded / bytes_written` | Bytes DMA'd from external memory into the scratchpads / written back | DRAM bandwidth demand; denominator of arithmetic intensity |
| SP0 / SP1 split | `agg.total_bytes_loaded_sp0/sp1`, `agg.total_bytes_stored_sp0/sp1 -> bytes_loaded_sp0/sp1`, `bytes_stored_sp0/sp1` | Same bytes split by scratchpad | Scratchpad balance (weights vs activations) |
| Bytes total | `agg.total_bytes_memory_traffic -> bytes_total` | loaded + written | |

### Compute work

| Metric | Functional-sim value | Meaning | Why it matters |
|---|---|---|---|
| FLOPs | `agg.total_flops -> flops` | Floating-point operations counted by the functional sim as instructions execute (`2·m·n·k` per executed `gemm` instruction, plus executed vector and scalar FP operations), summed over emulated nodes | Numerator of arithmetic intensity |
| FLOPs by class | `Σ km[].flops_matmul / flops_vector / flops_scalar -> flops_matmul / flops_vector / flops_scalar` | Split by systolic (GEMM) / vector / scalar unit | Which unit the model stresses |
| Arithmetic intensity | `agg.aggregate_arithmetic_intensity -> arithmetic_intensity` | `flops / (bytes_loaded + bytes_written)` | Roofline x-axis |
| FLOPs per dynamic packet | `flops / dyn_packets -> flops_per_dyn_packet` (harness-derived) | useful work per issued bundle | cheap efficiency indicator |

### Provenance

| Field | Source | Why |
|---|---|---|
| model, model_class, tag, scale, seed, seed_requested, flags, validate_inputs | CLI args + `metrics.model`, `metrics.validate_inputs` | identifies the configuration |
| shapes | `km[].shape` per node | sanity check that the same graph was compiled |
| atalla_models_sha/branch, compiler_sha, functional_sim_sha | `git -C <path> rev-parse HEAD` / `--abbrev-ref HEAD`, plus `dirty` flag | rows from different compiler/sim revisions are not comparable |
| python, torch, numpy, hostname, platform, timestamp_utc, elapsed_s_wall | `platform`, module `__version__`, `socket.gethostname()` | reproducibility |

### Timing (future)

| Field | Value today |
|---|---|
| `cycles`, `stalls` | `null` — **not measured**. The functional sim has no cycle, latency or stall model. |
| `elapsed_s_run_graph`, `elapsed_s_wall` | host wall-clock seconds of the Python pipeline; **not** a hardware metric |

## `summary.json` schema

`summary.json` carries `"schema_version"` (first key). Current version: **1.3**
(`SUMMARY_SCHEMA_VERSION` in `bench/run_benchmark.py`).

| Version | Date | Change |
|---|---|---|
| (missing key, read as `0`) | 2026-11-04 | The 18 run folders in `docs/baselines/` and every run written before 2026-11-29. Same fields as 1.0 without the key. |
| `1.0` | 2026-11-29 | `schema_version` added. No field removed, renamed or redefined. |
| `1.1` | 2026-11-29 | `verdict` and `strict_enforced` added (strict end-to-end gate became the default). `strict_pass` is now measured on every chained run instead of only with `--strict-end`. No field removed or renamed. |
| `1.2` (size) | 2026-11-29 | Written by branch `close/size-push` only (the 40 run folders in `docs/baselines-size-2026-11-29/`; legacy packetizer, no packet fields). `model_size` (size parameters the model was built with) and `host_compile_s`, `host_sim_s`, `host_compile_cpu_s`, `host_sim_cpu_s` (host seconds summed over emulated nodes) added. No field removed or renamed. |
| `1.2` (packets) | 2026-11-29 | Written by branch `close/legal-packets` only (the 40 run folders in `docs/baselines-2026-11-29-legal/`; no `model_size` / `host_*` fields). Packet legality: `packetizer`, `packet_rtl_legal`, `packet_rows_checked`, `packet_violating_rows`, `packet_rule_counts`, `packet_legality`, `sched_packets_empty`, `dyn_packets_non_nop` and per-layer `packet_violating_rows` / `dyn_packets_non_nop` added. No field removed or renamed. **The default packetizer changed from `legacy` to `compiler`**, so `sched_packets`, `dyn_packets`, `static_fill` and `dynamic_fill` of a default 1.2 row are comparable with a row of version 1.1 or older only if that row was run with `ATALLA_PACKETIZER=compiler`. A violating or unaudited packet row is now a strict failure (`strict_fail_reasons` gets a `packet legality: ...` entry). |
| `1.3` | 2026-11-30 | The union of the two `1.2` field sets above (the two branches each took `1.2` on the same day; a `1.2` row has one set or the other, tell them apart by the presence of `packetizer`). No field removed or renamed. Default packetizer is `compiler`. |

Rules: bump the minor number when a field is added; bump the major number when
a field is removed, renamed, or changes meaning or units. A reader that sees a
higher major number than it knows must refuse the file instead of guessing.
`metrics.json` (raw `run_graph.py` output) and `config.json` are not versioned;
`summary.json` is the only file other tools should parse. `bench/test_run_benchmark.py`
fails if the table below and the keys written by `summarize()` drift apart.

Every field may be `null` when the run did not produce it (failed run, flag not
set); a missing metric is never an error and never a zero.

<!-- summary-schema-begin -->
| Field | Type | Unit | Meaning |
|---|---|---|---|
| `schema_version` | string | - | layout version of this file, `"MAJOR.MINOR"` |
| `run_id` | string | - | run folder name, `<model>__<tag>__<YYYYMMDD-HHMM>` (UTC) |
| `model` | string | - | `--model` name given to `run_graph.py` |
| `model_class` | string | - | Python class of the traced module |
| `tag` | string | - | free-text configuration label from `--tag` |
| `scale` | number or null | - | AlexNetSmall channel scale; null for other models |
| `model_size` | object or null | - | size parameters from `run_graph.py`: `scale` and `input` for `alexnet_small`; `tokens`, `dim`, `hidden`, `blocks`, `heads` for the transformer models; null for the fixed-size models and before 1.2 |
| `seed` | int | - | effective torch/numpy seed for weights and input |
| `seed_requested` | int or null | - | seed passed on the command line |
| `validate_inputs` | string | - | `chained` or `oracle` |
| `flags` | string | - | extra `run_graph.py` arguments followed by ` KEY=VAL` for each `--env` |
| `timestamp_utc` | string | ISO 8601 | start time of the run |
| `strict_pass` | bool or null | - | whether the strict thresholds (cos >= 0.999, rel-L2 <= 0.02, rel-max <= 0.05) were met; measured on every chained run since 1.1 (null in oracle mode, and in runs before 1.1 made without `--strict-end`) |
| `strict_enforced` | bool or null | - | whether a strict miss fails the run (true by default; false with `--relaxed-end` or oracle inputs); null before 1.1 |
| `verdict` | string or null | - | `pass`, `relaxed_pass` or `fail` (`run_graph.end_to_end_verdict`); null before 1.1 |
| `strict_fail_reasons` | list of string or null | - | one entry per violated threshold |
| `run_returncode` | int | - | exit code of `run_graph.py` |
| `final_cosine` | number | - | cosine similarity, final emulated output vs BF16 PyTorch |
| `rel_l2` | number | - | relative L2 error of the final output |
| `rel_max` | number | - | max abs error divided by max abs reference, final output |
| `max_abs_error` | number | output units | worst element of the final output |
| `sched_packets` | int | packets | static packets in the compiled programs, summed over emulated nodes |
| `sched_slots_filled` | int | instruction slots | non-nop slots in those packets |
| `dyn_packets` | int | packets | packet rows executed by the functional sim, all-NOP stall rows included |
| `dyn_packets_non_nop` | int or null | packets | executed packet rows that carry at least one instruction (`dyn_packets` minus executed stall rows). This is the number of packets a pipeline issues: atalla-sim's `issue: N packets` for the same image equals it (checked on the `basic` single program, 172,817). Use it, not `dyn_packets`, to compare packetizers. Null before 1.2 |
| `retired_instructions` | int | instructions | slot-instructions retired at run time |
| `static_fill` | number | fraction 0-1 | `sched_slots_filled / (4 * sched_packets)` |
| `dynamic_fill` | number | fraction 0-1 | `retired_instructions / (4 * dyn_packets)` |
| `sched_slot_histogram` | object | packets | `{slots_filled: packet_count}` for 0 to 4 slots |
| `sched_packets_empty` | int | packets | static packets with no instruction (the compiler packetizer's latency-stall rows; 0 with `legacy` and `compiler-compact`, which drop them). Included in `sched_packets` |
| `packetizer` | string or null | - | packetizer that scheduled every image: `compiler` (default), `compiler-compact` or `legacy` (`ATALLA_PACKETIZER`); null before 1.2 |
| `packet_rtl_legal` | bool or null | - | true when every emulated image was audited with the compiler's `ci/packet_legality.py`, no row violates a rule, and the packetizer is not `legacy`. `legacy` is always false. Null before 1.2: **a row without this field must be treated as not RTL-legal** |
| `packet_rows_checked` | int or null | packets | packet rows decoded and checked (equals `sched_packets`) |
| `packet_violating_rows` | int or null | packets | rows that break at least one packet rule |
| `packet_rule_counts` | object or null | packets | `{rule: rows}`; rules are `fu:<UNIT>` (more instructions for one functional unit than it takes per packet), `ports:scalar` / `ports:vector` / `ports:mask` (register-file read ports), `rtl:EX1` / `rtl:EX2` / `rtl:lanes` (RTL units shared by several checker units: scalar ALU + control, divider + `mv.stm`, lane issue ports), `exclusion`, `unmodelled` (opcode without a resource model), `unparsed`. A row that breaks two rules counts under both |
| `packet_legality` | object or null | - | the full block from `metrics.json`: the fields above plus `schema`, `checked`, `images`, `images_checked`, `images_with_violations`, `examples` (up to 5 offending rows) and `checker` (`name`, `compiler_sha`, `functional_sim_sha`, `rule_fingerprint`, `fu_limits`, `port_limits`, `rtl_shared_units`). Rows are comparable on packet counts only when `packetizer` and `checker.rule_fingerprint` match |
| `bytes_loaded` | int | bytes | SDMA DRAM-to-scratchpad traffic (2 bytes per BF16 element) |
| `bytes_written` | int | bytes | SDMA scratchpad-to-DRAM traffic |
| `bytes_loaded_sp0`, `bytes_loaded_sp1` | int | bytes | `bytes_loaded` split by scratchpad |
| `bytes_stored_sp0`, `bytes_stored_sp1` | int | bytes | `bytes_written` split by scratchpad |
| `bytes_total` | int | bytes | `bytes_loaded + bytes_written` |
| `flops` | number | FP operations | simulator FLOP counter summed over emulated nodes |
| `flops_matmul`, `flops_vector`, `flops_scalar` | number or null | FP operations | `flops` split by systolic / vector / scalar unit |
| `flops_per_dyn_packet` | number | FP operations per packet | `flops / dyn_packets` |
| `arithmetic_intensity` | number | FP operations per byte | `flops / bytes_total` |
| `emulated_layer_count` | int | nodes | nodes with a `layers[]` row; equals `coverage_emulated` |
| `coverage_emulated`, `coverage_numpy`, `coverage_passthrough` | int | nodes | graph nodes run on the functional sim / on the NumPy reference / passed through |
| `coverage_total_nodes` | int | nodes | nodes in the lowered FX graph, including placeholders and attributes |
| `coverage_source` | string | - | `metrics.stats` (authoritative) or `kernel_metrics.backend` (fallback) |
| `backend_values_seen` | object | nodes | count of each `backend` label among `layers[]` |
| `dyn_retired_<c>` | int | instructions | retired instructions of class `<c>`: `branch_control`, `sdma`, `scalar_mem`, `scalar_alu`, `vector_mem`, `vector_alu`, `gemm_systolic`, `move_convert`; the eight sum to `retired_instructions` |
| `elapsed_s_run_graph`, `elapsed_s_wall` | number | seconds (host) | Python wall-clock time; not a hardware metric |
| `host_compile_s`, `host_sim_s` | number or null | seconds (host, wall) | summed over emulated nodes: AtallaC -> assembly -> packets -> `.in` text, and the functional-simulator run (image load, execute, state dumps); depends on host load; null before 1.2 |
| `host_compile_cpu_s`, `host_sim_cpu_s` | number or null | seconds (host, CPU) | the same two phases as user + system CPU time of the run_graph process and its children; not a hardware metric; null before 1.2 |
| `cycles`, `stalls` | int or null | cycles | null unless the leg's target is the cycle simulator (atalla-sim): the functional sim has no timing model, and RTL cycles are reported only in `target_metrics.rtl.cycles`, never here |
| `layers` | list of object | - | one row per emulated node: `node`, `op`, `backend`, `shape`, `elems`, `cos_sim`, `rel_l2`, `rel_max`, `max_abs_error`, `sched_packets`, `dyn_packets`, `retired_instructions`, `static_fill`, `bytes_*`, `flops*`, `arithmetic_intensity`, `map_kind`, `dyn_retired_<c>`, `dyn_packets_non_nop`, `packet_violating_rows`, with the units above |
| `provenance` | object | - | `atalla_models_sha`, `atalla_models_branch`, `compiler_sha`, `functional_sim_sha`, `python`, `torch`, `numpy`, `hostname`. `dirty` flags and the full command are in `config.json`. No absolute filesystem path since 1.4: an ELF leg's `repos.<name>.path` and `ppci_imported_from` are relative to the atalla-inference checkout or a bare name (`schema.validate` rejects a leg summary that carries one) |
| `path` | string | - | graph-compilation path: `fx` (atalla-graph/run_graph.py), `elf` (atalla-inference linked ELF) or `mlir` (ITaP atalla-graph MLIR compiler); added in 1.4 |
| `target` | string | - | where the program ran: `fsim` (functional simulator), `cycle` (atalla-sim) or `rtl` (Verilator testbench); `fsim+cycle` only from a stand-alone two-backend `bench/inference/run_inference_benchmark.py` run |
| `run_group` | string or null | - | group id when the run is one leg of a `bench/atalla_bench.py run` group; null for a stand-alone run |
| `leg_status` | string | - | `ran` (the simulator executed the program to completion; an accuracy miss is still `ran`) or `failed` |
| `leg_status_reason` | string or null | - | why the leg failed. An ELF leg that ran but whose runner recorded an error (a comparison or tensor dump that raised) carries that error here too; `bench/atalla_bench.py` then fails the leg, because its driver exited non-zero without a fail verdict that explains it |
| `opt_level` | string or null | - | compiler optimisation level actually used (`O0` for the FX per-node programs, `O2` for ELF programs); null when it could not be determined, never guessed |
| `program` | object | - | `kind` (`fx-node-images` or `elf`), `builder`, `linked`, `count`, `sha256` (for images: SHA-256 of the sorted `name:sha256` lines), `bytes` |
| `tools` | object | - | `harness`, `path_driver`, `compiler`, `kernels`, `simulator`, `rtl`: each null or `sha`, `short_sha`, `branch`, `dirty` plus a `name` (and `invocation` / `config`); `rtl` also has `verilator`, `docker_image`, `image_id`, `testbench`, `binary_sha256`, `binary_mtime_utc` (the prebuilt testbench binary; `sha` is only the HEAD of the checkout it sits in) and `memory_model` (read from the RTL build script, the binary is not inspected). No filesystem paths |
| `target_metrics` | object | - | exactly one key equal to `target` (two, `fsim` and `cycle`, for `fsim+cycle`). `fsim`: `dyn_packets`, `dyn_packets_non_nop`, `retired_instructions`, `bytes_loaded`, `bytes_written`, `bytes_total`, `flops`, `programs_run`, `scope`. `cycle`: `cycles`, `stalls`, `cycle_breakdown`, `cycles_by_function`, `per_program`, `programs_run`, `programs_failed`, `nodes_not_simulated`, `limit`, `scope`. `rtl`: `cycles`, `timed_out`, `timeout_cycles`, `verilator_wall_s` (the simulation alone, as Verilator prints it), `docker_wall_s` (the whole `docker run` step, container start included), `axi_summary`, `axi_by_master`, `dump_bytes`, `scope`. `scope` says what was summed (one linked ELF, or N per-node programs from cold starts) |
| `output_check` | object | - | `verdict` (`pass`, `fail` or `not_checked`), `reference`, `method`, `source`, `atol`, `rtol`, `nodes_total`, `nodes_passed`, `failing_nodes`, `final_cosine`, `reason` (always given when `not_checked`). This is the per-leg tolerance check against the PyTorch reference, not a comparison between simulators. On the FX path only run_graph's `pass` is `pass`: a `relaxed_pass` (strict thresholds missed, final cosine > 0.95) is recorded as `fail` with that reason while the top-level `verdict` keeps `relaxed_pass`; an unknown run_graph verdict is `not_checked`. A check that compared no element (an empty reference, a reference whose tensors hold no values, an empty accuracy report, or an MLIR runner PASS without a compared output element) is `not_checked`, never `pass`. On RTL a tensor whose dump region holds unknown (`x`) bytes fails |
| `cross_checks` | list or null | - | copies of the group's cross-check records that involve this leg (`pair`, `legs`, `program_equal`, `values`, `cycles`, `verdict`, `reason`); `[]` when none was requested; null for a stand-alone run. `verdict` is `pass` (same program, same tensor set, every raw DRAM region bit-equal), `fail` or `not_comparable` (nothing was compared, which is not a pass: the run exits 4). `values` has `tensors_common` (nodes both legs list), `tensors_compared` (those compared element by element), `tensors_equal`, `elements_compared` (halfwords compared; a pass needs at least one), `not_compared` (nodes with an empty or differently sized value list, with the reason), `only_in_a`, `only_in_b`, `unknown_value_nodes`, `inconsistent`, `first_mismatch`. A leg whose `tensors.json` names another program than the leg's own fails the pair |
| `notes` | list of string | - | harness remarks (for example a rejected `--seed`) |
<!-- summary-schema-end -->

## Functional-sim limitations

* **Counts only, no timing.** The simulator retires packets and instructions
  but has no pipeline, latency, bank-conflict or DMA-stall model. Dynamic
  packets are an *issue-slot* proxy, not cycles. Nothing in this table can be
  turned into seconds or throughput without a cycle model.
* **Packets are RTL-legal by default; the stall rows are part of the count.**
  Since schema 1.2 `run_graph.py` schedules every image with the compiler's
  packetizer (`ATALLA_PACKETIZER=compiler`, the one `atalla_cc -p`, the ELF path,
  atalla-sim and the RTL flow use) and audits it with the compiler's
  `ci/packet_legality.py`; a violating row fails the run. That packetizer also
  emits an all-NOP row for every cycle of producer latency it waits out
  (`sched_packets_empty`; about a third of the static rows). Those rows are legal
  and are what the ELF path ships, but they are a property of the packetizer's
  latency table, not of the packet rules: `ATALLA_PACKETIZER=compiler-compact`
  drops them and is equally legal. `dyn_packets` therefore counts stall rows the
  hardware would mostly spend stalled anyway; it is still an issue-slot proxy,
  not cycles (`docs/packet_legality.md` sections 4 and 5).
* **`legacy` rows are not hardware numbers.** `ATALLA_PACKETIZER=legacy`
  (`functional_sim/build_compiler.compile_asm` -> `schedule_program`, the default
  before 1.2 and the packetizer behind every row in `docs/baselines/` and the
  non-`compiler-packetizer` rows of `docs/baselines-2026-11-29/`) puts several
  scalar-ALU instructions in one packet. The RTL issues one instruction per
  scalar execute unit per packet and drops the rest. Such rows carry
  `packet_rtl_legal: false` and a note. Only compare packet counts between rows
  with the same `packetizer`, `compiler_sha` and `functional_sim_sha`.
* **Chained vs oracle.** See *Validate-inputs mode* above; baseline rows are
  `chained`.
* **FLOPs are simulator counters**, incremented when arithmetic instructions
  execute (`functional_sim/src/components/gemm.py`, `execute.py`). They depend
  on the kernel and schedule (for example `basic` is 7,884 with the baseline
  GEMM schedule and 7,863 with `double_buffer`) and on the compiler/sim
  revision. Nodes that run on NumPy or pass through contribute zero, so FLOPs
  of rows with different E/N/P coverage are not comparable.
* **Byte counts are DMA bytes** between external memory and the scratchpads.
  Scratchpad-internal reads/writes and register traffic are not counted.
* **Coverage is node-level.** A single passthrough node can hide most of the
  model's work (e.g. an attention op passed through from PyTorch). Always
  read E/N/P together with FLOPs.
* **Not measured:** cycles, stalls, latency, power, area, real DRAM traffic,
  host-side launch overhead.

## Cost model (future item — NOT implemented)

The Sprint-2 report proposes an estimated-cost model built from the counts
above:

```
Ĉ = c0 + c_dma · B + c_sys · O_sys + c_vec · O_vec + c_scalar · O_scalar + c_branch · O_branch + stalls
```

where

| term | source column in this table |
|---|---|
| `B` | `bytes_total` (`bytes_loaded + bytes_written`) |
| `O_sys` | `dyn_retired_gemm_systolic` |
| `O_vec` | `dyn_retired_vector_alu + dyn_retired_vector_mem` |
| `O_scalar` | `dyn_retired_scalar_alu + dyn_retired_scalar_mem` |
| `O_branch` | `dyn_retired_branch_control` |
| `c0, c_dma, c_sys, c_vec, c_scalar, c_branch` | **unknown** — must be fitted against measured cycles |
| `stalls` | **not modelled** |

**Status: not implemented.** Every operand `B`, `O_*` is already recorded in
`summary.json`, but the coefficients require measured cycles from an RTL or
cycle-accurate simulation that does not exist in this repository. Until then
the `cycles` and `stalls` columns stay `null` and no estimated-cost column is
emitted; emitting one with guessed coefficients would be fabricated data.
