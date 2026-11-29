# atalla-models

End-to-end pipeline: PyTorch model → AtallaC → Atalla assembly → **atalla-functional-sim** emulator.

## Upstream sources

Two **Git submodules** plus an in-tree graph frontend (not a submodule). Since Oct 2026 the compiler and
simulator live on Purdue's GitHub Enterprise (ITaP); this repo stays on github.com.

| Path | Upstream | Branch | Pin (robert / inference-dev) |
|------|----------|--------|------|
| `aihw-ppci-compiler/` | `github.itap.purdue.edu/SoCETOrganization/aihw-ppci-compiler` | `atalla-arch` | `351b5fab` |
| `functional_sim/` | `github.itap.purdue.edu/SoCETOrganization/atalla-functional-sim` | `main` | `f159f0d` |
| `atalla-graph/` | in-tree SoCET Python pipeline (originally forked from Vihaan's graph code; the ITaP `SoCETOrganization/atalla-graph` is now his separate C++/MLIR rewrite and is **not** a dependency) | — | — |

Graph/compiler/emulator deltas are summarized in `pipeline_reference.md` §9. Setup details, versions and
gotchas: **`docs/ENVIRONMENT.md`**. Visual map of the repo and pipeline: **`docs/REPO_GUIDE.md`**.

**Branches:** `main` (shared integration; its old sim pin `ef513d0b` is dangling after the ITaP move),
`inference-dev` (inference pipeline), `robert` (this semester's working branch: training path, benchmark
harness, kernel suite, docs).

## Clone and submodules

```bash
git clone git@github.com:Purdue-SoCET/atalla-models.git
cd atalla-models && git checkout robert
git submodule update --init          # pins only; never --remote
```

You need **`functional_sim`** and **`aihw-ppci-compiler`** populated for validate mode (both require a
Purdue ITaP login over ssh). The nested `aihw-ppci-compiler/functional_sim` copy is not used.

Python: a **3.11** venv with `torch numpy pytest pydot openpyxl` and `pip install -e aihw-ppci-compiler`
(never `-r requirements.txt`). Homebrew python 3.14 does not work. See `docs/ENVIRONMENT.md`.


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
    |  functional_sim/build_compiler.compile_asm()
    |  (legacy VLIW scheduling + encoding; the compiler's
    |   own packetizer, atalla_cc -p, is used by tests/kernels)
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
        tests/                 CPU graph-capture tests (pytest)
        run_graph.py           validate | schedule | both, --training
    tests/kernels/             Standalone kernel suite (compile -> spill check -> assemble -> sim -> golden)
    run_kernel_tests.sh        Runner for tests/kernels (uses the venv)
    bench/                     run_benchmark.py (harness), build_workbook.py (xlsx)
    docs/                      REPO_GUIDE, ENVIRONMENT, benchmark_metrics, baselines/, flat_ram_layout_finding
    functional_sim/            Submodule (emulator + build.py + build_compiler + merged_in_to_ram_hex.py)
    aihw-ppci-compiler/        Submodule (ppci / atalla_cc / packetizer)
    pipeline_reference.md      Technical deep-dive
    CONTRIBUTING.md            How to add a kernel
```

## Usage

```bash
cd atalla-graph

python run_graph.py --model basic --mode validate
python run_graph.py --model alexnet_small --mode validate --scale 0.01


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

Models: `basic`, `alexnet_small`, `layernorm_smoke`, `vit_micro` (`load_model` returns
`(model, example_input, expected_output_or_None)`; names not yet re-registered raise `Unknown model`).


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
python -m pytest atalla-graph/tests -q     # graph capture, CPU only
python -m pytest tests/kernels -q          # standalone kernels on the emulator (~15-25 s)
./run_kernel_tests.sh avgpool              # one kernel, verbose
```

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

> **Pending upstream change:** the compiler/sim `investigate-weight-load-order` branches flip `lw.vi`
> weight loading to last-to-first. When the submodule pins move past that, reverse the weight loop in
> `atalla-graph/kernels/gemm.py` or every GEMM-backed layer fails validation.

## Validation snapshot (representative)

| Model | Emulated | NumPy | Passthrough | End-to-end cos sim |
|-------|----------|-------|-------------|-------------------|
| BasicModule (dim=32, depth=2) | 9 | 1 (`mul`) | 1 | ≈ **0.99999** |
| AlexNetSmall (`scale=0.01`) | 21 | 0 | 4 | ≈ **0.996** |


## Performance metrics (poster / roofline)


```bash
cd atalla-graph
python run_graph.py --model basic --mode validate --metrics-json metrics_basic.json
python run_graph.py --model alexnet_small --mode validate --metrics-json metrics_alexnet.json
```

Each emulated layer gets a row in `kernel_metrics`; the file also contains `aggregate_metrics` over **all** emulated layers. Tables below used **fixed seeds** (`torch`/`numpy` 42), **`scale=0.01`** for AlexNetSmall, current `main` submodules.

### Metrics from Akshath

| Metric | Meaning |
|--------|---------|
| **Static VLIW slot efficiency (scheduled)** | `sched_slots_filled / (sched_packets × 4)` from `build_compiler` packets. Measures how full each **4-slot** issue row is in the **static** `.in` program. |
| **Non-empty packet efficiency** | Same numerator; denominator uses only packets with **≥1** non-`nop` issue (excludes scheduler padding rows). Reported as `aggregate_static_slot_efficiency_nonempty`. |
| **Dynamic slot efficiency** | `instructions_retired / (emu_packets × 4)` from the functional model (counts what actually retired). Loops / control flow differ from static schedule. |
| **Bytes loaded / written** | BF16 traffic counted on **SDMA loads** (`scpad.ld`) and **stores** (`scpad.st`) in the emulator (2 bytes per element moved). Does not yet count every scalar/GMEM path. |
| **FLOPs (`flops_total`)** | Emulator counters: vector ALU + matmul contributions (approximate; use for relative comparisons). |
| **Arithmetic intensity** | `flops_total / (bytes_loaded + bytes_written)` after the layer run (“roofline-style” bytes moved for modeled DMA). **`arithmetic_intensity_loads`** uses **loads only** in the denominator. |
| **`sched_slot_histogram`** | Count of scheduled packets by **number of filled slots** (0–4). Explains padding-heavy schedules. |

### What these enable

- **Kernel comparison:** same op with handwritten `build_*.py` vs ppci output — compare static slot efficiency and bytes moved.
- **Tiling comparison:** baseline vs pipelined / different tile sizes — watch total bytes and intensity.
- **Per-layer insight:** e.g. large **conv** tiles should show high byte traffic; **matmul** depth shows in FLOPs vs bytes.

### Full model aggregates

| Model | Emul. layers | Static slot η (all pkts) | Static slot η (non-empty) | Dynamic slot η | Bytes L / W | Total bytes | FLOPs (cnt) | AI (FLOP/B) |
|-------|--------------|-------------------------|----------------------------|----------------|-------------|-------------|-------------|-------------|
| BasicModule | 9 | 0.037 | **0.269** | 0.063 | 7168 / 576 | 7744 | 1528 | 0.20 |
| AlexNetSmall (`scale=0.01`) | 21 | 0.043 | **0.271** | 0.097 | 94196 / 9276 | 103472 | 85559 | 0.83 |

### Per-layer samples (same runs)

| Node (model) | Op | Static slot η | Bytes load / store | FLOPs | AI (FLOP/B) |
|--------------|-----|---------------|--------------------|-------|-------------|
| `matmul` (Basic) | matmul | 0.042 | 2176 / 64 | 278 | 0.12 |
| `relu` (Basic) | relu | 0.051 | 64 / 64 | 159 | 1.24 |
| `add` (Basic) | add | 0.027 | 128 / 64 | 94 | 0.49 |
| `conv2d` (AlexNetSmall) | conv | 0.042 | 59072 / 2048 | 50504 | 0.83 |


## Design notes

- **Decoupled Architecture (Operation Without Kernels):** `atalla-models` operates independently of custom kernel compilation. Any op without a custom AtallaC kernel or marked `skip_emulator = True` automatically falls back to PyTorch/NumPy reference passthrough, allowing models to validate end-to-end without custom kernels.
- **Standalone C Goldens:** Kernels are developed as standalone `.c` files with vector intrinsics and 0 stack spills, verified independently against NumPy goldens on `atalla-functional-sim`, and designed to be ported directly to the native C++ MLIR compiler (`atalla-graph`).
- **Compiler path for compute ops.** Conv, Linear, Matmul, ReLU, Softmax, MaxPool, Add go through AtallaC → ppci → `build_compiler` → emulator. **`mul`** on the basic module may still use a NumPy fallback unless a kernel is added.
- **Passthrough ops** (flatten, transpose, dropout at inference): reshapes only — no `.in` file.
- **Graph owns `.data`.** `DRAMWriter` (ADDR_TABLE at `0x3C`) + `render_testfile()`; see `pipeline_reference.md` §6.2. The instruction section starts at 0 and overlaps `0x3C` in a flat RAM image; see `docs/flat_ram_layout_finding.md` before handing `.in` files to RTL.
- **Per-layer emulator run.** Fresh emulator state per layer; `activation_cache` passes BF16-aligned activations.
- **Stack / DRAM.** Scalar `x2` placed above tensor data to avoid overlap with spills and globals.

See **`CONTRIBUTING.md`** to add a new op end-to-end.
