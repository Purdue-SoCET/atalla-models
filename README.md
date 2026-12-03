# atalla-models

End-to-end pipeline: PyTorch model → AtallaC → Atalla assembly → **atalla-functional-sim** emulator.

## Upstream sources

Two **Git submodules** plus an in-tree graph frontend (not a submodule). Since Oct 2026 the compiler and
simulator live on Purdue's GitHub Enterprise (ITaP); this repo stays on github.com.

| Path | Upstream | Branch | Pin on `main` |
|------|----------|--------|------|
| `aihw-ppci-compiler/` | `github.itap.purdue.edu/SoCETOrganization/aihw-ppci-compiler` | `atalla-arch` | `a9f5d529` (2026-11-28) |
| `functional_sim/` | `github.itap.purdue.edu/SoCETOrganization/atalla-functional-sim` | `main` | `d3bff9d` (2026-11-11) |
| `atalla-graph/` | in-tree SoCET Python pipeline (originally forked from Vihaan's graph code; the ITaP `SoCETOrganization/atalla-graph` is now his separate C++/MLIR rewrite and is **not** a dependency) | — | — |

Graph/compiler/emulator deltas are summarized in `pipeline_reference.md` §9. Setup details, versions and
gotchas: **`docs/ENVIRONMENT.md`**. Visual map of the repo and pipeline: **`docs/REPO_GUIDE.md`**.
End-of-semester status, requirements versus delivered, and limitations: **`docs/STATUS_2026-11-29.md`**.
Which graph front-end is which (FX here, MLIR on ITaP, FX copies in atalla-sim / atalla-inference):
**`docs/frontend_decision.md`**.

**Branches:** `main` is the branch to clone; since the 2026-11-16 merge (PR #3) it carries the harness,
GPT-2 blocks, kernel suite, workbench and docs, and its submodule pins resolve on ITaP. `robert` has the
same tree as `main` and is kept only for history. `inference-dev` (multi-tiling team: single-program
schedule mode, backprop) pins an older toolchain (compiler `0df04a93`, sim `13ad7e5`); its merge into
`main` is PR #6, open as of 2026-11-29. The pins are dated 2026-11-03 and are behind the ITaP heads
(compiler `atalla-arch` `a9f5d529`, sim `main` `d3bff9d` on 2026-11-29); see "Upstream `lw.vi` change" below.

## Clone and submodules

```bash
git clone git@github.com:Purdue-SoCET/atalla-models.git
cd atalla-models                     # main
git submodule update --init          # pins only; never --remote
git submodule status                 # expect a9f5d529... and d3bff9db... with no leading '+'
```

You need **`functional_sim`** and **`aihw-ppci-compiler`** populated for validate mode (both require a
Purdue ITaP login over ssh). The nested `aihw-ppci-compiler/functional_sim` copy is not used.

Python: a **3.11** venv with `torch numpy pytest pydot openpyxl` and `pip install -e aihw-ppci-compiler`
(never `-r requirements.txt`). Homebrew python 3.14 does not work. See `docs/ENVIRONMENT.md`.

## What this repo produces and does not produce

| Question | Answer at pins `a9f5d529` / `d3bff9d` (2026-11-29) |
|---|---|
| What does `--mode validate` run? | **One program per graph node.** Each emulated node is compiled to its own AtallaC `.c`, assembled to its own `.in` (instructions + that node's DRAM image), and run on a fresh functional-sim state. Python carries activations between nodes (`activation_cache`); with `--validate-inputs chained` (default) node *i* gets the emulator output of node *i-1*. |
| What is the reference? | The same `nn.Module` run in **BF16 PyTorch** on the host, with **seeded random weights and a seeded random input** (`--seed`, default 0; every committed baseline uses 42). There is no trained checkpoint and no stored golden tensor in this repo; a run recomputes the reference. |
| What does a pass mean? | The strict end-to-end gate is the default: the final output must meet cos >= 0.999, rel-L2 <= 0.02, rel-max <= 0.05 or the run exits 1. `--relaxed-end` downgrades a strict miss with cos > 0.95 to `RELAXED PASS` (exit 0). Every run also prints a `COVERAGE` line; read the verdict together with the emulated / NumPy / passthrough counts (`--strict-coverage` exits 3 if anything ran on the host). |
| What happens to a node with no kernel? | It is computed on the host: NumPy reference (`numpy`) or reshape-only (`passthrough`). There is **no scalar-core C fallback**; an unmapped node never runs on the simulator. |
| What does `--mode schedule` emit? | `graph_schedule.c`: the whole graph as one AtallaC `main()` with the kernel sources inlined, plus `dram.bin`. `--verify-schedule` compiles it, runs it once on the functional sim and compares every node with PyTorch (measured 2026-11-29, seed 42: `basic`, `vit_micro`, `gpt2_block` pass at every node; `alexnet_small` at scale 0.01 passes at the output with one intermediate, `relu_3`, at rel-L2 0.0200424 against 0.02, printed as a warning; see `docs/schedule_verify_relu3.md`). |
| Is there a whole-model program? | **Yes, for the functional sim** (single-program schedule mode from `inference-dev`, PR #6). It is one packetized `.in`, not an ELF. Since 2026-11-29 it is packed by the compiler's packetizer and audited, so its packets obey the RTL packet rules (`docs/packet_legality.md`); before that it hung on atalla-sim at the first illegal packet (`docs/crossref/README.md`). |
| Is there a linked ELF for atalla-sim or RTL? | **No.** Nothing in this repo links an ELF. The ELF-producing model builders are `atalla-sim/models` and `atalla-inference` on ITaP (`basic`, `alexnet_small` at scale 0.01); see `docs/frontend_decision.md`. A flat-RAM hex made from a `.in` here has a code/data overlap at `0x3C` (`docs/flat_ram_layout_finding.md`). |
| Timing, cycles, energy? | **None.** The functional sim counts packets, instructions and DMA bytes; `cycles` and `stalls` in `summary.json` are always `null` (`docs/benchmark_metrics.md`). |

Model shapes behind every number in `docs/baselines/`:

| Model | Shape | Note |
|---|---|---|
| `basic` | `BasicModule(dim=32, depth=2)`, input 1x32 | smoke model |
| `alexnet_small` | `AlexNetSmall(scale=0.01, num_classes=10)`, input 1x3x32x32 | channel-scaled AlexNet, **not** torchvision AlexNet. Baselines are scale 0.01 only; see `docs/STATUS_2026-11-29.md` for larger scales |
| `layernorm_smoke` | `LayerNormSmoke(dim=32)`, input 1x32 | |
| `vit_micro` | `ViTMicro(dim=32, n_tokens=32)`, input 1x32x32 | 1 head; fused attention kernel exists for N=32, D=32 only |
| `gpt2_mlp`, `gpt2_attn`, `gpt2_block` | N=32 tokens, D=32, 1 head, MLP hidden 128, input 32x32 | GPT-2-style blocks sized to one 32-wide tile. **Not GPT-2 Small** (D=768, 12 heads) |


## Pipeline flow

```
PyTorch nn.Module
    |  torch.fx.symbolic_trace + ShapeProp + lower_linear_modules
    v
FX graph (normalized ops: conv, matmul, relu, softmax, maxpool, add, …)
    |  tile_planner.py
    v
Tiled FX graph
    |  c_emitter.py + kernels/*.py
    |  ├─ AtallaC source per node
    |  └─ DRAMWriter: config table + tensors as .data section
    v
AtallaC .c ─────────────────────────── DRAMWriter (data section)
    |  ppci atalla_cc -S                      |
    v                                         |
ppci .s                                       |
    |  functional_sim/build_compiler.compile_packetized_asm()
    |  (compiler packetizer + encoding; every image audited
    |   against the RTL packet rules, docs/packet_legality.md)
    v                                         |
instruction section ──── + ────── data section
                         |
                    render_testfile()
                         |
                         v
                 .in file (complete)
                         |
                    functional_sim (emulator)
                         |
                         v
                   layer output → activation_cache
```

## Directory layout

```
atalla-models/
    atalla-graph/
        graph/                 fx_capture.py, tile_planner.py (+ upstream export/lower/allocator)
        codegen/               c_emitter.py, kernel_schedule.py, schedule_ops.py, dram_builder.py
        kernels/               AtallaC generators (*.py) + static reference kernels (*.c)
        model/                 basic.py, alexnet_small.py, layernorm_smoke.py, vit_micro.py, ...
        scripts/               generate_schedule.py, golden/regression harnesses
        tests/                 graph-capture, backward and override tests (need functional_sim); test_frontend_nosim.py (torch only)
        run_graph.py           validate | schedule | both, --training
    tests/kernels/             Standalone kernel suite (compile -> spill check -> assemble -> sim -> golden)
    run_kernel_tests.sh        Runner for tests/kernels (uses the venv)
    bench/                     run_benchmark.py (harness), build_workbook.py (xlsx), ui/ (workbench), test_run_benchmark.py
    docs/                      STATUS_2026-11-29, REPO_GUIDE, ENVIRONMENT, benchmark_metrics, frontend_decision, baselines/,
                               flat_ram_layout_finding, sprint-1-*/ sprint-2-*/ (evidence), senior-design-* (proposal, roadmap)
    .github/workflows/         tests.yml (pure-Python tests only)
    functional_sim/            Submodule (emulator + build.py + build_compiler + merged_in_to_ram_hex.py)
    aihw-ppci-compiler/        Submodule (ppci / atalla_cc / packetizer)
    pipeline_reference.md      Technical deep-dive
    CONTRIBUTING.md            How to add a kernel
```

## Usage

```bash
cd atalla-graph

python run_graph.py --model basic --mode validate --strict-end
python run_graph.py --model alexnet_small --mode validate --scale 0.01 --seed 42 --strict-end
python run_graph.py --model gpt2_block --mode validate --seed 42 --strict-end

python run_graph.py --model basic --mode schedule --out-dir out/graph

# Compile the complete forward schedule, simulate it, and compare with PyTorch.
python run_graph.py --model basic --mode schedule --out-dir out/schedule --verify-schedule

# Compile and verify prediction, loss, and all parameter gradients together.
python run_graph.py --model basic --training --mode schedule --out-dir out/schedule-training --verify-schedule

# Also fail on intermediate kernel outputs over the limits (default: graph outputs gate, intermediates warn).
python run_graph.py --model alexnet_small --mode schedule --verify-schedule --strict-intermediates

# Fail (exit 3) if any operator ran on host NumPy or was filled from the PyTorch reference.
python run_graph.py --model vit_micro --mode validate --strict-coverage

# List every missing kernel/configuration before generation.
python run_graph.py --model vit_micro --training --mode schedule --check-schedule

python run_graph.py --model alexnet_small --mode validate --metrics-json metrics_alexnet.json

# training path: forward + MSE loss + backward graph, gradients validated on the emulator
python run_graph.py --model basic --mode validate --training --out-dir out/train
```

Models (`--model`): `basic`, `alexnet_small`, `layernorm_smoke`, `vit_micro`, `gpt2_mlp`, `gpt2_attn`,
`gpt2_block`. `load_model` returns `(model, example_input, expected_output_or_None)`.
`--training` works in validate and schedule mode for `basic` (measured 2026-11-29: default `--mode both`
exits 0; `--mode schedule --verify-schedule` passes 28 of 28 comparisons at seed 42). An operator without a
schedule adapter exits 2 with a message; `--check-schedule` lists them.


Schedule mode prints every kernel call in graph order, including its source,
output shape, and output address. `codegen/schedule_ops.py` registers the available
kernel sources, interfaces, and restrictions; `kernel_schedule.py` connects them
in one program. Coverage includes GEMM/linear, convolution, add/mul/ReLU, softmax,
LayerNorm, GELU, evaluation BatchNorm, pooling, nearest upsampling, and attention.
Attention lowers to GEMM, scaling, softmax, and GEMM using existing kernels.
Convolution uses GEMM with runtime im2col and output-layout conversion. Pooling's
horizontal reduction also executes on the simulator. Batch-one AlexNetSmall is
supported with its default 32x32 input, including all five convolutions and three pools.
Reshapes, transposes, permutations, broadcasts, and BF16/FP32 conversions execute
in the schedule. Basic-model backward schedules also execute MSE forward/backward,
leading-axis sums, and ReLU backward, and return predictions, loss, and named
parameter gradients. Loss arithmetic uses the available BF16 kernels with explicit
FP32 input/output conversions. This computes gradients without updating weights.
Captured training adapters include convolution, LayerNorm, GELU, and softmax
backward, native max-pool with int64 indices and backward, arbitrary-axis sums,
and tuple-result selectors. The new kernels use device scalar loops and live
buffers. AlexNetSmall, LayerNorm smoke, and ViT Micro training graphs pass
`--check-schedule`; numerical accuracy is checked separately by
`--verify-schedule`. There are no reference fallbacks in schedules.
See `atalla-graph/README.md` for exact kernel shape/mode restrictions.

`--verify-schedule` compiles `graph_schedule.c` to `graph_schedule.s`, assembles
`graph_schedule.in`, and runs the whole program once in the functional simulator.
It compares every kernel output and the graph outputs against the traced BF16
PyTorch graph, with no reference intermediates injected into execution. It writes
`schedule_verify.json` (errors and pass/fail) and `schedule_outputs.npz` (result and
reference tensors). Verification requires cosine >= 0.999, relative L2 <= 0.02,
and relative maximum error <= 0.05; a failure exits with a nonzero status.
These limits apply to every intermediate as well as the final output. In the
default AlexNetSmall example, the final prediction passes, while one intermediate
ReLU has relative L2 error 0.020042 against the 0.02 limit; the overall check
therefore reports failure rather than hiding accumulated BF16 numerical error.
The input/output addresses are in `schedule.json`, and `dram.bin` contains initial
data and zero-initialized intermediate buffers. Generation alone does not compile
or simulate the schedule.


### Tests

```bash
python -m pytest atalla-graph/tests -q     # graph front-end + overrides; needs the functional_sim submodule
python -m pytest tests/kernels -q          # standalone kernels on the emulator (~35 s); needs both submodules
python -m pytest atalla-graph/tests/test_frontend_nosim.py bench/test_run_benchmark.py -q   # torch only
./run_kernel_tests.sh avgpool              # one kernel, verbose
```

Counts measured on 2026-11-29 at the pins are in `docs/ENVIRONMENT.md` section 4. CI
(`.github/workflows/tests.yml`) runs only the last line, because the submodules are on ITaP and a
github.com runner cannot fetch them; the emulator-backed suites are run locally.

### Benchmark harness

`bench/run_benchmark.py` runs validate with provenance (model, shape, seed, submodule revisions, flags) and
writes a metrics JSON per run under `docs/baselines/`; `bench/build_workbook.py` collects them into
`output/Atalla_Benchmarking_Workbook.xlsx`. Field definitions: `docs/benchmark_metrics.md`.

### Visual workbench

`bench/workbench.sh` starts the benchmarking workbench (FastAPI + browser UI) on this machine's LAN IP
and prints the URLs (`--local` binds 127.0.0.1 only, `--port N`, `--reload` for development):

```bash
bench/workbench.sh          # http://<your-ip>:8765
```

On macOS the first launch triggers the firewall's "accept incoming network connections" prompt for the
venv's Python; click Allow (or add it once with `sudo /usr/libexec/ApplicationFirewall/socketfilterfw
--add <python> --unblockapp <python>`), otherwise other machines get no answer while localhost works.

In the browser: pick a model, inspect the exact FX call graph with every node labelled by its backend
(emulator kernel / NumPy reference / pass-through), click a node to see the kernel it maps to, its tile
configuration and DRAM address, force a node to `numpy`, `emulator` or `skip`, pick kernel variants
(GELU horner/tanh, SDPA flash/numpy), launch a run and watch per-node cosine and packets stream in,
then export the run to `output/runs/<run>.xlsx` and rebuild `output/Atalla_Benchmarking_Tracker.xlsx`
(same layout as the team's Atalla Benchmarking Tracker sheet). API and file layout: `bench/ui/README.md`,
contract: `bench/ui/API_CONTRACT.md`. The same overrides work from the CLI:
`run_graph.py --overrides ov.json --progress-jsonl progress.jsonl`.

> **Weight-load order (pins `a9f5d529` / `d3bff9d`, 2026-11-29):** `lw.vi` now always shifts its vector in at
> systolic column 0, so `atalla-graph/kernels/gemm.py` pushes weight rows last-to-first. The pins and that
> kernel change must move together: at the old pins (`351b5fab` / `f159f0d`) the current kernel is wrong, and
> at the new pins the old kernel is wrong (basic cosine 0.42). Measured deltas and the committed baselines'
> pin set: `docs/experiments/pin_bump_2026-11-29.md`.

## Results and metrics

Measured numbers are **not** kept in this README. The table of record is
**`docs/baselines/README.md`** (generated by `bench/build_workbook.py` from
`docs/baselines/*/summary.json`: 18 runs, seed 42, compiler `351b5fab`, sim `f159f0d`, 2026-11-04) for the old
pins and **`docs/baselines-2026-11-29/README.md`** (33 runs, seed 42, clean tree, strict gate on every run,
compiler `a9f5d529`, sim `d3bff9d`) for the current ones; `docs/baselines-2026-11-29/DELTA.md` compares the two, and
`docs/STATUS_2026-11-29.md` summarises it with its caveats. Field definitions and the `summary.json`
schema: `docs/benchmark_metrics.md`. The spring-2026 tables that used to be here (for example AlexNetSmall
cos 0.996, FLOPs 85,559) came from an older toolchain and a different FLOP counter and must not be
compared with the current rows.

To produce a row:

```bash
python bench/run_benchmark.py --model alexnet_small --scale 0.01 --seed 42 --tag my-run --extra-args="--strict-end"
python bench/build_workbook.py     # regenerates docs/baselines/README.md and the workbook
```

or, without the harness, `run_graph.py ... --metrics-json m.json` (raw per-layer `kernel_metrics` and
`aggregate_metrics`). All values are functional-simulator counts (packets, retired instructions, SDMA
bytes); none is a time.

## Design notes

- **Decoupled Architecture (Operation Without Kernels):** `atalla-models` operates independently of custom kernel compilation. Any op without a custom AtallaC kernel or marked `skip_emulator = True` automatically falls back to PyTorch/NumPy reference passthrough, allowing models to validate end-to-end without custom kernels.
- **Standalone C Goldens:** Newer kernels are developed as standalone `.c` files with vector intrinsics and 0 stack spills in the loop, verified independently against NumPy goldens on `atalla-functional-sim` (`tests/kernels/`). The ITaP MLIR `atalla-graph` has its own runtime kernels and does not consume these files today (`docs/frontend_decision.md`).
- **Compiler path for compute ops.** Conv, Linear, Matmul, ReLU, Softmax, MaxPool, Add, Mul, LayerNorm, GELU (opt-in), fused SDPA (opt-in) and the training ops go through AtallaC → ppci → `build_compiler` → emulator. `basic` runs with 10 emulated nodes and no NumPy node.
- **Two kernel sources.** `ATALLA_KERNEL_SOURCE=generated` (default) uses the Python generators in `atalla-graph/kernels/*.py`: dimensions are literals in the C, with the GEMM schedules, wide-row softmax, tiled max-pool and the single-program schedule mode described above; every baseline and number in `docs/` was measured this way. `ATALLA_KERNEL_SOURCE=runtime` uses the standalone runtime-configured `.c` kernels (see "Kernel source files" below): add, mul, relu, GEMM, row softmax up to 32 wide and LayerNorm read their shapes from config memory, graph `MaxPool2d` runs `pooling_nchw_max.c` (batch, padding, dilation, ceil mode, no host post-processing) and GELU runs `gelu_piecewise.c` on the emulator. Schedule mode is not available with the runtime kernels.
- **Strict forward contract (`ATALLA_KERNEL_SOURCE=runtime`).** Chained validation executes supported kernels and explicit host operations using cached execution results. Alias, dtype copy/conversion, and ones-like operations run on the host; reshapes and transposes also use actual cached data. Unsupported nodes raise an error in chained mode. Oracle mode permits reference fallback and reports its count separately; it tests individual kernels rather than independent end-to-end execution. Explicit NumPy implementations are counted separately from reference fallback. This replaces the default passthrough-and-report behaviour (`--strict-coverage`).
- **Passthrough ops** (flatten, transpose, dropout at inference): reshapes only — no `.in` file.
- **Graph owns `.data`.** `DRAMWriter` (ADDR_TABLE at `0x3C`) + `render_testfile()`; see `pipeline_reference.md` §6.2. The instruction section starts at 0 and overlaps `0x3C` in a flat RAM image; see `docs/flat_ram_layout_finding.md` before handing `.in` files to RTL.
- **Per-layer emulator run.** Fresh emulator state per layer; `activation_cache` passes BF16-aligned activations.
- **Stack / DRAM.** Scalar `x2` placed above tensor data to avoid overlap with spills and globals.

See **`CONTRIBUTING.md`** to add a new op end-to-end.

## Kernel source files

This section describes the runtime-configured kernels, selected with
`ATALLA_KERNEL_SOURCE=runtime` (default `generated`; see "Design notes").

Accelerator kernel bodies live in `atalla-graph/kernels/` as ordinary `.c`
files. Python wrappers read those files without substituting source text.
The graph emitter writes dimensions, strides, masks, and DMA control words
into configuration memory at address 60. Each C kernel reads its runtime
parameters from there. `kernels/common.py` defines the configuration layouts;
`codegen/c_emitter.py` writes integer and FP32 words with the correct types.

Vector load/store widths and scratchpad IDs are ISA immediates. Kernels use
fixed 32-lane instructions, runtime DMA dimensions, and masks where needed.
GEMM explicitly zeroes inactive weight lanes. Elementwise buffers are padded
to complete DMA tiles. MaxPool iterates its window in C; its existing
horizontal postprocessing remains in the graph runner. Existing unsupported
shape fallbacks (such as wide Softmax) are unchanged.

Run the source and numerical regression checks separately from the legacy
standalone-kernel suite, which uses a conflicting top-level `kernels` package:

```bash
../.venv/bin/python3 -m pytest tests -q
../.venv/bin/python3 -m pytest atalla-graph/tests/test_runtime_kernels.py atalla-graph/tests/test_chained_host_ops.py -q
```

## Analytical pipelining estimate

`atalla-graph/scripts/pipelining_latency_model.py` estimates ideal input
prefetch overlap for **uniform tiles**. Results are unvalidated estimates,
not hardware cycle measurements. The default 520 cycles per 64-byte line is
a heuristic. Compute cycles and tile count must be supplied explicitly;
simulator retired packets can instead be selected as an explicit proxy.

From this repository, using the workspace Python environment:

```bash
../.venv/bin/python3 atalla-graph/scripts/pipelining_latency_model.py \
  --name example --tiles 2 --bytes-loaded 128 --bytes-written 128 \
  --compute-cycles 20 --lat-scpad 10 --assume-packed-transfers

../.venv/bin/python3 atalla-graph/scripts/pipelining_latency_model.py \
  --perf out/graph/add_perf.out --tiles 1 \
  --use-packets-as-compute-proxy --assume-packed-transfers
```

Use `--dir out/graph` instead of `--perf` to analyze multiple files. All
files use the supplied uniform tile count and assumptions; this does not
infer geometry from a graph. CLI byte/cycle overrides apply to each file.

Byte and compute inputs are **totals over all tiles**. Packed mode assumes
one contiguous, aligned transfer in each direction per tile and rounds each
tile separately. Alternatively, repeat `--load-transfer-bytes N` and
`--store-transfer-bytes N` for independent aligned transfers **within each
tile**. Their sums times the tile count must match byte totals, if supplied.
For strided rows, specify each row separately. Unaligned transfers require
an external transaction model; useful-byte counters alone cannot recover
physical DRAM traffic.

For per-tile load cost L, compute budget C, store cost S, tile count K, and
extra total pipeline overhead H, the assumed schedule is:

```text
serial    = K * (L + C + S)
pipelined = L + C + (K - 1) * max(L, C) + K * S + H
```

Set `--pipeline-overhead-cycles H` to explore additional setup/control
costs. Stores are charged serially outside the overlap phase. The model
assumes sufficient buffers and independent load/compute resources; it does
not prove that the hardware or generated code supports this schedule.
Packet proxies include DMA/control/scalar work and are not isolated compute
measurements. Contention, bandwidth, dependencies, uneven tiles, and actual
buffer lifetimes are not modeled. Calibrate against timed RTL or hardware
before using these estimates as performance claims.

Run analytical/CLI regression tests with:

```bash
../.venv/bin/python3 -m pytest tests/test_pipelining_latency_model.py -q
```
