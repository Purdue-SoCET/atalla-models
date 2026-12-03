# Unified benchmark harness

`bench/atalla_bench.py` is the one command that runs a model through a
graph-compilation path onto one or more simulators and tracks, compares and verifies
the results. The command is the centre; the workbench (`bench/workbench.sh`, Harness
view) is a visual front end that launches the same command and shows what it wrote.

* **Paths** (how the program is built): `fx` (this repository's `atalla-graph/run_graph.py`,
  one program per graph node), `elf` (ITaP atalla-inference: one linked ELF per model),
  `mlir` (ITaP atalla-graph, the MLIR compiler).
* **Targets** (where it runs): `fsim` (functional simulator), `cycle` (atalla-sim),
  `rtl` (the `system_tb` testbench built with Verilator, run in Docker).
* Every path builds its program with the AtallaC compiler (aihw-ppci-compiler); which
  checkout and which optimisation level is recorded per leg (`tools.compiler`, `opt_level`).

One invocation is a **group**: one model, one path, N targets. Each (path, target)
that runs is a **leg**: an ordinary run directory with a `summary.json`
(schema 1.4, `docs/benchmark_metrics.md`). A combination that cannot run is reported
as unsupported with the reason; it is never faked and never replaced by another
simulator.

Not every combination works. The table below repeats what the tool itself prints
(`matrix`). A unit test keeps the Level column of the table, and the names of the
"Not in v1" items, equal to the code; the other two columns are copied by hand.

## Commands

```bash
PY=python                                     # an interpreter with torch and numpy
$PY bench/atalla_bench.py doctor              # what is configured, at which commits, what is usable here
$PY bench/atalla_bench.py matrix --model basic            # level, availability and reason per path x target
$PY bench/atalla_bench.py run --model basic --path fx  --targets fsim
$PY bench/atalla_bench.py run --model basic --path fx  --targets fsim,cycle
$PY bench/atalla_bench.py run --model basic --path elf --targets fsim,cycle,rtl --cross-check
$PY bench/atalla_bench.py run --model basic --path elf --targets cycle,rtl --cross-check cycle-rtl
$PY bench/atalla_bench.py run --model mlp_pytorch_fixture --path mlir --targets fsim,cycle
$PY bench/atalla_bench.py run ... --dry-run   # prints the decisions and the commands, creates nothing
$PY bench/atalla_bench.py list runs --model basic --path elf
$PY bench/atalla_bench.py compare <group id>              # legs side by side + every pairwise cross-check
$PY bench/atalla_bench.py compare <leg id> <leg id>       # any legs, also across paths
$PY bench/atalla_bench.py verify <group id>               # re-evaluate the output checks from stored tensors
$PY bench/atalla_bench.py verify <group id> --targets     # ... and cross-check every pair of its legs
```

`--cross-check` needs at least two targets, and `verify --pair` / `--targets` need a
group: a cross-check that was asked for and cannot be formed is a usage error (exit 2),
it is never dropped.

`list` and `compare` also read summaries written before schema 1.4, which do not record
path and target. Both are then inferred by one rule (`bench/harness/schema.py`
`infer_leg`, also used by the workbench): a summary with `inference_stack` is an ELF run
(`fsim+cycle` when it has packets and cycles), anything else is FX on the functional
simulator. An inferred label is printed with a `*` and a legend line.

`run`, `compare`, `verify`, `matrix`, `list` and `doctor` all take `--json`.
`run --progress-jsonl FILE` appends one JSON event per line (`start`, `leg_start`,
`leg_done`, the FX node events, `program_done`, `rtl_container`, one terminal `done`
or `error`).

Models: `basic`, `alexnet_small`, `layernorm_smoke`, `vit_micro`, `gpt2_mlp`, `gpt2_attn`, `gpt2_block` (FX and ELF paths), and
`mlp_pytorch_fixture` (MLIR path; other MLIR text with `--path mlir --mlir-file FILE`).
A name no path knows is a usage error (exit 2) and creates nothing.

## Support matrix

`supported`: runs and is checked. `experimental`: runs, with the limits listed, and
its numbers should be quoted with them. `unsupported`: the tool refuses with the
reason in the last column. "Available on this machine" is a separate question
(`doctor`, `matrix`): a supported combination whose checkout or tool is missing is
refused the same way, with what is missing.

<!-- support-matrix-begin -->
| Path | Target | Level | What the leg reports | Limits the tool prints |
|---|---|---|---|---|
| fx | fsim | supported | packets, instructions, bytes, FLOPs, per-layer accuracy, strict verdict from run_graph.py | Per-node programs with host hand-off; numpy/host nodes are not simulated. |
| fx | cycle | experimental | atalla-sim cycles per emulated node and their sum | cycle counts for the per-node programs; values are checked on the functional simulator only<br>Sum of cold-start per-node programs; host-executed ops are not counted.<br>Legacy-packetized images are rejected by atalla-sim.<br>An unexplained DRAM difference near the vector-spill area was seen under --golden, so there is no full-memory parity claim.<br>Run so far on basic only (atalla-sim a7f2209 on 2026-12-01, 42245aa on 2026-12-02). |
| fx | rtl | unsupported | n/a | FX per-node `.in` images have never been loaded on the RTL testbench (only linked ELFs and hand-assembled kernel images have), and the single-program graph_schedule.in hangs as emitted. |
| elf | fsim | supported | whole-ELF packets, instructions, bytes, FLOPs; per-layer accuracy vs PyTorch bf16 | Needs an interpreter with torch and pillow.<br>Only --scale and --seed; model sizes are fixed by atalla-inference. |
| elf | cycle | supported | atalla-sim cycles, stalls, breakdown, per-function profile, per-layer accuracy | The cycle count depends on the simulator commit and config; the simulator short SHA is printed with every number.<br>gpt2_block misses the tolerance on one layer (verdict fail, the leg still ran). |
| elf | rtl | supported | RTL cycles ("Halted and flushed after N"), AXI burst lines, memory dump, per-tensor output check vs the PyTorch reference | behavioural DDR model; the RTL build script sets MEM_BYTES = 1 << 22 (4 MB), the prebuilt binary itself is not inspected; Verilator in Docker<br>The testbench binary is prebuilt: results carry its SHA-256, not a proof of which RTL commit it was built from.<br>Only programs whose image stays below 0x1f0000.<br>No register state is dumped, so the program's exit status is not observable.<br>RTL and atalla-sim cycle counts are reported side by side and not expected to match.<br>Recorded 2026-11-30, not rerun: gpt2_attn, gpt2_block, vit_micro miss the PyTorch tolerance on RTL; alexnet_small takes about 18 minutes. |
| mlir | fsim | experimental | packets, pass/fail from run_model.py (bit compare against golden or scalar host reference) | runs existing MLIR text only (fixtures); none of the seven benchmark models goes through MLIR on this machine<br>No per-layer metrics; uses the MLIR toolchain's own pinned simulators.<br>Accelerated kernels need --mlir-inputs and --mlir-expected to be judged; the verdict is the MLIR runner's, except that a PASS that compared no output element is not_checked. |
| mlir | cycle | experimental | atalla-sim (the MLIR toolchain's pin) cycles, pass/fail | runs existing MLIR text only (fixtures); none of the seven benchmark models goes through MLIR on this machine<br>No per-layer metrics; uses the MLIR toolchain's own pinned simulators. |
| mlir | rtl | experimental | RTL cycles; output check not_checked in v1 | One ad hoc run exists (outputs matched the golden by hand); there is no checker.<br>behavioural DDR model; the RTL build script sets MEM_BYTES = 1 << 22 (4 MB), the prebuilt binary itself is not inspected; Verilator in Docker |
<!-- support-matrix-end -->

## Two different checks

They answer different questions and both are printed, so neither is read as the other.

* **Output check** (per leg, always): are the leg's values within a tolerance of the
  PyTorch reference? ELF and RTL legs: per tensor, `|actual - expected| <= atol + rtol * |expected|`
  (defaults 0.01 and 0.03). FX legs on the functional simulator: `run_graph.py`'s strict
  end-to-end gate (cos >= 0.999, rel-L2 <= 0.02, rel-max <= 0.05, packet legality).
  Elements are counted, not only tensors: a node passes only when at least one element
  was compared and all are inside the tolerance, and a reference tensor that holds no
  element (or not as many as its shape says) fails its node.
  `not_checked` always carries the reason and is never a pass:
  * FX on atalla-sim: values are not read back from atalla-sim, so that leg reports cycles only.
  * a run that compared no element (empty reference, a reference whose tensors hold no
    values, empty accuracy report).
  * MLIR: the runner said PASS but its report lists no compared output element.
  * `run_graph.py --relaxed-end`: a "relaxed pass" missed the strict thresholds and is
    recorded as `fail` with that reason (the top-level `verdict` keeps `relaxed_pass`).
* **Cross-check** (per pair of legs, **opt-in**): did two simulators that ran the *same
  program* (equal SHA-256) leave bit-identical raw DRAM regions for the *same set* of
  tensors? No tolerance. A tensor counts as compared only when both legs hold at least one
  element of it and equally many; the record carries `elements_compared`, and a pass needs
  every common tensor compared and at least one element. A leg whose `tensors.json` names
  another program than the leg's own fails the pair. It runs only with `--cross-check` (at run time) or
  `verify --targets` / `--pair` (afterwards, from the stored tensors); nothing is
  cross-checked by default. The cycle gap between atalla-sim and the RTL is printed
  (delta and ratio) and never decides a verdict: the two are not expected to match.

A leg can pass its output check and fail a cross-check (two simulators that differ
by a few ulp), and the reverse. A cross-check that cannot compare (no tensor file, no
tensor in common, different programs) is `not_comparable`, which is not a pass (exit 4);
tensor files that are there but hold no elements make it `fail`.

| Pair | Path | What is compared | What decides the verdict |
|---|---|---|---|
| fsim-cycle | elf | same ELF sha; raw DRAM halfwords of every tensor region from both legs | bit equality of the same tensor set |
| cycle-rtl | elf | same ELF sha; raw DRAM halfwords of every tensor region (atalla-sim leg vs RTL dump); cycle delta and ratio | bit equality only; the cycle gap is informational |
| fsim-rtl | elf | same ELF sha; raw DRAM halfwords of every tensor region (functional-sim leg vs RTL dump) | bit equality of the same tensor set |
| fsim-cycle | fx | same images hash; cycles listed | not_comparable (exit 4): values are not read back from atalla-sim for FX programs |
| any | mlir | program sha and cycles only | not_comparable (exit 4) in v1: no tensor files |
| across paths (compare) | fx vs elf vs mlir | headline numbers side by side | no value compare: different programs and different compiler commits |

`verify` additionally fails a leg whose tensor file contradicts itself (logical values
that are not what its own raw DRAM region decodes to), and a tensor whose RTL dump
region holds unknown (`x`) bytes fails every check and every comparison.

## Exit codes and group status

`run`, first match wins:

| Code | Meaning |
|---|---|
| 2 | usage error: unknown model, target or pair, `--cross-check` with fewer than two targets, a name that is not a plain name; nothing ran, nothing was created |
| 5 | the build or a leg failed to execute: a crash, the wall-clock limit, or a driver that exited non-zero without a fail verdict that explains it |
| 1 | an output check or a requested cross-check has verdict `fail` |
| 3 | a requested target is unsupported, or not available on this machine |
| 4 | a requested cross-check compared nothing (`not_comparable`) |
| 0 | nothing requested was refused and nothing failed |

`--allow-unsupported` turns 3 and 4 into 0; `group.json` still records what did not run
and what was not compared. Exit 0 is **not** "cross-verified": it says that only when a
cross-check was requested, and the last line of every run says which (`cross-check pass: ...`,
`no cross-check requested`, or `cross-check requested but not performed: ...`). An output
check that is `not_checked` does not change the exit code; the last line names those legs.

`verify`: 2 for a usage error (an unknown or malformed pair, `--pair` or `--targets` on a
single leg); 1 when any verdict is `fail`; 4 when a requested pair is `not_comparable`,
when `--targets` finds fewer than two legs that ran, when a leg of the group failed, or
when nothing at all was re-evaluated (only stored verdicts were shown, each marked
"stored verdict, not re-evaluated"); 0 otherwise. Legs of the group that were refused or
failed are printed with their reason; a refused leg does not change the exit code. `compare`: 1 when a pair differs,
4 with `--strict` when a pair is not comparable, 0 otherwise.

Group status in `group.json`: `done` (every requested leg ran), `partial` (some were
refused as unsupported), `refused` (none ran: every one was refused), `failed` (exit 5).

## Configuration

Nothing is hard-coded. Per key: environment variable > config file > discovery next to
this repository > unset. The config file is the first of `--config FILE`,
`$ATALLA_BENCH_CONFIG`, `bench/harness.local.toml` (git-ignored; start from
`bench/harness.example.toml`). `doctor` prints every value with its source, the commit
and dirty flag of every checkout, each probe, and what is usable.

* **Which cycle simulator?** `checkouts.atalla_sim`. Unset, it is the `atalla-sim`
  directory inside the atalla-inference checkout, that is the commit atalla-inference
  pins. When that directory is missing or empty, discovery falls back to an `atalla-sim`
  checkout next to this repository, which need not be the pinned commit; `doctor` prints
  the directory it took and its commit. Cycle counts depend on that commit and on the simulator's machine config, so the
  simulator's short SHA is printed with every cycle number and stored in
  `tools.simulator`. If you configure another atalla-sim, the leg's line carries a note
  that it is not the pinned commit.
* **RTL**: `checkouts.rtl` must hold a testbench binary that was already built
  (`rtl.binary`), and the Docker image `rtl.docker_image` must be present. `doctor`
  reports a Docker probe that timed out as unknown, and any other failure with its
  return code and first output line, not as "image missing". The harness
  never builds the RTL and never pulls an image. Each RTL leg records the binary's
  SHA-256 and modification time; the checkout's SHA is only where the binary sits, and a
  note is added when the checkout is dirty or the binary is older than its HEAD commit.
  The memory model is read from the RTL build script (`MEM_BYTES = 1 << 22`), not from
  the binary.
* **ELF path**: the atalla-inference checkout's own submodule slots must be populated;
  the harness never modifies an external checkout.

## What a run writes

```
<out-root>/<model>__<tag>__<YYYYMMDD-HHMM>/            the group
    group.json      spec, build, artifact (kind, sha256), legs, cross_checks, notes, exit_code
    group.log       full command lines and tool output            (git-ignored: absolute paths)
    artifacts/      the built program and reference tensors       (git-ignored)
<out-root>/<group id>__<path>-<target>/                one leg, an ordinary run directory
    summary.json    schema 1.4
    config.json, run.log, layers.csv, raw/ ...                    (see below for who writes them)
    rtl.log, prog.*, rtl.dump                                     (RTL legs; git-ignored)
    tensors.json    values read back from the simulator (ELF legs) (git-ignored: large)
```

The default out-root is `docs/baselines`, or `$ATALLA_BENCH_OUT_ROOT` when set (the
workbench reads the same variable). `group.json` and the 1.4 part of every leg's
`summary.json` carry no absolute path (`tools` and `provenance` are checked; file
arguments in `group.json` are written relative to the repository or by name).
`summary.json` does carry the machine's host name (`provenance.hostname`), as before 1.4.

Who writes the other leg files decides what they contain:

* FX legs on the functional simulator and ELF legs on `fsim` / `cycle`: `config.json`,
  `run.log` and `raw/` come from the path's own driver (`bench/run_benchmark.py`,
  `bench/inference`) and do contain local paths, as the baselines committed before the
  harness do. Read them before committing. `raw/sb_runner_meta.json` and
  `raw/kernel_manifest.json` are git-ignored under `docs/baselines` for that reason.
* FX legs on atalla-sim and RTL legs: the harness writes `run.log` (and `rtl.log`) itself.
  Its command lines name directories by label (`<out-root>`, `<checkouts.rtl>`,
  `<leg dir>`, `<group>`), and the per-node atalla-sim lines are relabelled the same way.
  Other tool output in these logs is copied as the tool printed it.

`progress.jsonl` and `rtl.log` under `docs/baselines` are git-ignored as well.

Model, tag and group id must be plain names (letters, digits, `_`, `.`, `-`), without
`..` and, for model and tag, without `__` (ids are `<model>__<tag>__<stamp>`).

## Time limits and cancelling

`--limit` and `--rtl-timeout` bound a program in simulated packets / cycles.
`--wall-timeout SECONDS` (default 7200, 0 = none) bounds the whole group: a build,
simulator or `docker run` step still running then is killed with everything it started
(each child gets its own process group, the per-node atalla-sim programs and the RTL
leg's `elf2mem.py` step included; the RTL container is stopped by its own name) and the
leg is recorded as failed. The budget is counted on the monotonic clock, the one that
also times the kill, so time the machine spends suspended may not count (on macOS it
does not). On SIGTERM / Ctrl-C the
command stops what it started and nothing else, and writes `group.json` with the
cancelled legs. The RTL leg prints a line when its container starts and records
`docker_wall_s` (the whole docker step) next to `verilator_wall_s` (the simulation alone).

## Not in v1

* **prebuilt ELF / .in input (--program FILE)**: the harness builds every program from a registry model or MLIR text; a prebuilt file has no tensor manifest, so nothing could be checked
* **per-kernel programs**: single kernels and GEMM shape programs are run by cycle_sim/ scripts, not by this command
* **multi-model sweeps in one command**: one group is one model on one path; loop in the shell
* **RTL for FX images**: FX per-node `.in` images have never been loaded on the RTL testbench (only linked ELFs and hand-assembled kernel images have), and the single-program graph_schedule.in hangs as emitted.
* **MLIR export of the seven benchmark models**: No MLIR text for this model: export needs torch-mlir, which is not installed; AlexNet MLIR compiles to C but was never run on a simulator.
* **RTL with the real DDR model**: it needs Questa and the encrypted Micron model; only the behavioural DDR is available
* **atalla-sim machine config selection for ELF legs (RTL-like 8 KB icache config)**: ELF legs run atalla-inference's verify_model.py, which uses the simulator's default config; the config is recorded, not selectable

## The older entry points

They still work and write the same schema; the harness drives them.

* `bench/run_benchmark.py` (FX path on the functional simulator). It finds the compiler
  and the functional simulator in `ATALLA_COMPILER_PATH` / `ATALLA_SIM_PATH`, then the two
  submodule directories, then `checkouts.compiler` / `checkouts.functional_sim` of the
  harness config, so it behaves like `atalla_bench.py` in the same checkout. With none of
  them it stops with exit code 2 and says what to set, before creating anything.
* `bench/inference/run_inference_benchmark.py` (ELF path, both simulators in one run:
  `target` is then `fsim+cycle`).
* `tests/kernels/test_packet_legality.py` and the other emulator-backed suites need the
  compiler submodule populated; they are not run by the harness.

## Workbench

`bench/workbench.sh` serves the UI; its **Harness** view is this command with a form:
model, path, simulators (each with the tool's level, availability and reason), opt-in
cross-check pairs, then the group's legs, verdicts, cross-check table and a "verify from
stored results" box. It launches `bench/atalla_bench.py run ... --progress-jsonl` as an
argv list and reads `group.json` and the legs' summaries; it implements no check of its
own. The Runs table shows each leg with its path and simulator. Endpoints:
`bench/ui/API_CONTRACT.md` section F. One job at a time across single runs and groups.

## Tests

`python -m pytest bench/harness/tests bench/inference/tests bench/ui/test_groups.py bench/test_run_benchmark.py`
needs no simulator, compiler or Docker (fakes and recorded tool output). The CI job
(`.github/workflows/tests.yml`) runs it together with two `atalla-graph/tests` files. They pin: the Level column of this
file's matrix against the code, the exit codes, that a requested cross-check is never
dropped, that neither check passes on zero compared elements or on a subset of the
tensors (tested with empty value lists and with missing tensors), the adapters'
decisions on canned tool output, the labels inferred for pre-1.4 summaries, and the
workbench's request validation. `bench/harness/tests/test_collectors.py` needs
`openpyxl` and is skipped without it; the CI job installs it.

## What has been run

On 2026-12-02, on one machine (macOS, Docker), at commit `106547c` of this branch with a clean
tree. Tools as `doctor` printed them: functional simulator `d3bff9d`, atalla-sim `42245aa` (the
commit atalla-inference pins), atalla-inference `e765f23` (`feat/transformer-blocks`), its compiler
`4830deaa` (ELF programs, `O2`), the FX path's compiler `a9f5d529` (`O0`), RTL checkout `40b7fcd9`
with uncommitted changes and a prebuilt testbench (SHA-256 `a8eafdea5e3f...`), Verilator 5.028 in Docker.

| Command (`bench/atalla_bench.py run ...`) | Result | Exit |
|---|---|---|
| `--model basic --path fx --targets fsim,cycle` | fsim: 6,342 dyn packets, 3,255 retired instructions, output check pass. cycle: 20,979 cycles summed over 10 per-node programs, output not checked (by design) | 0 |
| the same with `--cross-check` | fsim-cycle `not_comparable` (values are not read back for FX programs) | 4 |
| `--model basic --path fx --targets fsim,rtl` | fsim ran; rtl refused as unsupported with the reason; status `partial` | 3 |
| `--model basic --path elf --targets fsim,cycle,rtl --cross-check` | fsim: 16,393 dyn packets. cycle: 36,940 cycles. rtl: 40,823 RTL cycles. Output check pass 9/9 nodes on all three. Cross-checks fsim-cycle, cycle-rtl, fsim-rtl: pass, 9/9 tensors bit-equal; RTL / atalla-sim cycle ratio 1.105 (informational) | 0 |
| `--model gpt2_block --path elf --targets cycle` | 169,993 cycles; output check fail, 20/21 nodes (`matmul` outside tolerance), final cosine 0.999996 | 1 |
| `--model mlp_pytorch_fixture --path mlir --targets fsim,cycle,rtl --cross-check` | fsim: 9,236 dyn packets, pass. cycle: 30,499 cycles, pass (the MLIR runner's own verdicts). rtl: 32,288 RTL cycles, output not checked (no checker in v1). All three cross-checks `not_comparable` | 4 |
| `--model gpt2_block --path mlir --targets fsim` | refused: no MLIR text for this model; status `refused` | 3 |
| `--model basic --path elf --targets fsim,cycle --wall-timeout 3` | build killed at the limit, both legs failed, no process left behind | 5 |
| `--model nosuchmodel ...`, `--targets fsim,fpga`, `--tag ../x` | usage error, nothing created | 2 |

`verify <elf group> --targets` recomputed all three output checks and all three cross-checks (exit
0). On a copy of that group: a 3-ulp change to one element of the RTL leg's tensors kept the output
check at pass (it is inside the tolerance) and failed the cross-checks (exit 1); changing the logical
values without the raw region failed `verify` (exit 1). `verify <fx group>` exits 4: it can only show
stored verdicts. The workbench launched the ELF group (fsim, cycle, cross-check pass), showed a
refused fx -> rtl request with the tool's reason, and cancelled a group during its RTL leg (the
container was stopped, no process was left).

### Rerun on 2026-12-03 after the review fixes

Same machine and the same tool commits as above. The runs were made at commit `bb3a5d7`
of this branch; the `verify` checks at `1462489`, which differs only in how `verify`
counts the passed nodes of a leg that compared nothing.

| Command | Result | Exit |
|---|---|---|
| `run --model basic --path elf --targets fsim,cycle --cross-check` | fsim: 16,393 dyn packets. cycle: 36,940 cycles. Output check pass 9/9 nodes on both. Cross-check fsim-cycle pass, 9/9 tensors, 9,216 halfwords compared | 0 |
| `run --model basic --path fx --targets fsim,cycle` | fsim: 6,342 dyn packets, output check pass. cycle: 20,979 cycles summed over 10 per-node programs, output not checked (by design) | 0 |
| `run --model basic --path elf --targets fsim,cycle,rtl --cross-check` | as on 2026-12-02: 40,823 RTL cycles, three cross-checks pass, ratio 1.105 | 0 |
| `run --model basic --path fx --targets fsim --cross-check` | usage error: `--cross-check` needs at least two targets; nothing created | 2 |
| `run --model basic --path elf --targets fsim,cycle --wall-timeout 3` | build killed at the limit, both legs failed | 5 |
| `verify <elf group> --targets` | three output checks recomputed (9/9 nodes, 288 elements each), three cross-checks pass | 0 |
| `verify <elf group> --pair bogus`, `verify <elf leg> --pair cycle-rtl` | usage error, one `error:` line | 2 |
| `verify <fx fsim,rtl group of 2026-12-02>` | stored verdict of the fsim leg, and the line "rtl: refused as unsupported: ..." | 4 |
| `list runs --out-root docs/baselines-inference-2026-11-29` | the three pre-1.4 ELF runs as `elf*  fsim+cycle` with the legend line and atalla-sim's SHA | 0 |

On copies of the first group: setting `program_sha256` in the cycle leg's `tensors.json`
to zeros failed the cross-check ("is of another program", exit 1). Emptying every value
list and removing the raw regions in the reference and both legs gave output check
`not_checked` with 0/9 nodes and 0 elements on both legs and cross-check `fail` 0/9
(exit 1); before the fixes this printed pass 9/9 everywhere and exited 0.

In the fx-cycle `run.log`, the RTL leg's `run.log` and `rtl.log`, and both `group.json`
files of these runs, a search for the home directory found nothing.

The CI test set plus `bench/test_run_benchmark.py` passed (187 tests, with `openpyxl` installed).

Not rerun on 2026-12-03: the `gpt2_block` and MLIR rows of the table above, the workbench
launches, and a cancel during a leg. The SIGTERM path for the per-node atalla-sim
programs and for `elf2mem.py` is covered by unit tests only (the child is registered and
runs in its own session); no cancel was sent to a real run after the change.

Not run here: any model other than `basic` on the RTL or on the FX -> atalla-sim combination,
`alexnet_small`, `layernorm_smoke`, `vit_micro`, `gpt2_mlp` and `gpt2_attn` on any path through this
command, a second simulator commit, and the workflow on a GitHub runner (the tests were run locally).
The limits in the matrix that are dated 2026-11-30 are earlier results, not reruns.
