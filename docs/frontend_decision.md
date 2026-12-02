# Graph front-ends: what exists and where they could meet

Written 2026-11-29 from the repositories as cloned that day. Facts only; no front-end has been chosen as
"the" product path, and this note does not choose one. It exists so that a reader can tell the four code
bases apart and see the artifact boundary they could share.

## The four code bases

| | FX in `atalla-models` (this repo) | MLIR `atalla-graph` (ITaP) | FX copy in `atalla-sim/models` | FX copy in `atalla-inference` |
|---|---|---|---|---|
| Location, head | `Purdue-SoCET/atalla-models` `main` a4bfa93 (2026-11-16); `atalla-graph/` directory | `SoCETOrganization/atalla-graph` `main` 7732b2d (2026-10-25, 5 commits); branch `cleanup/atallac-backend` 4fc8200 (2026-11-11, 6 commits ahead) | `SoCETOrganization/atalla-sim` `master` a7f2209 (2026-11-25); `models/`, added 2026-11-05 | `SoCETOrganization/atalla-inference` `main` 0707ac4 (2026-11-22); first commit 2026-11-04 |
| Language, input | Python; `torch.fx` trace of an `nn.Module` | C++17 on LLVM/MLIR; StableHLO or Linalg MLIR text exported by PyTorch (Torch-MLIR), JAX or TensorFlow | Python; `torch.fx` trace | Python; `torch.fx` trace |
| Shared ancestry | the original | none (a rewrite; commit bae282d "Replace Python frontend with native MLIR compiler") | `graph/` (5 files), `model/`, `scripts/generate_schedule.py` copied from this lineage; no `codegen/`, no `run_graph.py`. `tile_planner.py` is 417 lines there, 541 here | same 13 files as atalla-sim's copy; 3 of them differ (`kernel_backend.py`, `run_schedule.py`, `generate_schedule.py`) |
| What it emits | validate: one AtallaC program and one `.in` per graph node. schedule: `graph_schedule.c` + `dram.bin` (stub kernels on `main`). PR #6: one AtallaC `main()` for the whole graph | `main`: verified Linalg MLIR text only. Branch: `graph_schedule.c/.h`, `graph_schedule.kernels.c/.h`, `graph_schedule.dram.bin`, `graph_schedule.plan.json`; `tools/build_atallac.py` compiles them with PPCI (`-S -p -O 2`) | one linked `output.elf` with data at `0x80000`, plus `dram.bin`, `graph_schedule.c`, `kernel_manifest.json`, `tensor_manifest.json` | same as atalla-sim's copy; kernels come from the `atalla-kernels` submodule |
| Memory model | padded 32x32 BF16 tiles; per-node config table at `0x3C`, tensors from `0x1000` | dense buffers in one arena (not 32x32 tile descriptors); MLIR One-Shot Bufferize plus a lifetime-based arena planner; `KernelABI.h` version 3 | padded 32x32 BF16 tiles; shared callable C kernel library | same as atalla-sim's copy |
| Kernels | Python generators and static C in `atalla-graph/kernels/`, using the systolic array and vector intrinsics | `runtime/atallac/`: vector add adapted from the compiler's `add.c`; matmul, convolution and pooling are scalar-loop baselines (its `docs/ATALLAC.md`) | `models/kernels/src`: add, mul, mul_scalar, relu, matmul, conv2d, max_pool2d, avg_pool2d listed in `capabilities.json` (schema 2); README states average pooling, layernorm, GELU and attention are not implemented | `atalla-kernels` submodule |
| Models | basic, alexnet_small, layernorm_smoke, vit_micro, gpt2_mlp / gpt2_attn / gpt2_block (N=32, D=32) | 4-8-3 MLP examples; full 224x224 AlexNet schedule with synthetic parameters | basic, alexnet_small (scale 0.01) | basic, alexnet_small; trained checkpoints in `weights/` (shapes, mnist, pets) with `train.py` and `inference.py` |
| Executes on | functional sim, per node (whole graph on PR #6) | host C (numerical tests); target build produces assembly. Its docs describe simulator encoding with `build_compiler.py --prepacked`; no model-level simulator result is recorded in the repo | atalla-sim (cycle-accurate), whole model as one ELF | atalla-sim or the functional sim, whole model as one ELF |
| Recorded verification | 18 baseline runs, final cosine >= 0.99999 at seed 42 (`docs/baselines/`) | host numerical execution against an independent BF16 reference (`tests/test_alexnet_reference.py`) | README: basic exact on 9 results; alexnet_small 22 results within atol 0.01 / rtol 0.03, about 21 minutes of simulation | README repeats the same figures; adds dataset training and image inference |
| Compiler pin | 351b5fab | reference commit aa7bdbf6 named in its docs; no submodule | 4830deaa (`third_party/aihw-ppci-compiler`); functional sim d3bff9d | 4830deaa |
| Unique capability | per-node error and counter attribution, transformer blocks, training graph, benchmark harness and workbench | framework-independent input; alias and lifetime analysis from MLIR; explicit target precision checks | the only path with whole-model cycle counts | the only path with trained weights and task-level inference |

Not verified here: none of the three other repositories was built or run for this note; their capabilities
are as stated in their own READMEs and docs at the commits above. The MLIR C backend exists only on an
unmerged branch.

## Observations

1. The three FX code bases started from the same files and have diverged. A fix made in one (for example the
   tile planner changes here, or the weight packing in `atalla-sim/models`) is not present in the others.
2. This repo is the only one that does not produce an ELF, and the only one with transformer operators,
   per-node metrics and a results harness.
3. The MLIR compiler and the FX code bases disagree on the memory model (dense arena versus 32x32 tiles) and
   on the kernel ABI, so their `graph_schedule.c` files are not interchangeable even though the name is the same.
4. All four can already agree on one thing without code changes: a model is a program, an initial memory
   image, and a description of where the tensors are.

## An artifact boundary both sides could share

A runner (functional sim, atalla-sim or an RTL testbench) and a results harness need the following and
nothing about how it was produced:

| Artifact | Content | Closest existing form |
|---|---|---|
| Program | one linked ELF (or one packetized `.in`) for the whole model, built with `atalla_cc -p` | `output.elf` in `atalla-sim/models`; single-program `.in` on PR #6 |
| Initial data image | BF16 constants and inputs at fixed addresses | `dram.bin` (all four) |
| Tensor manifest | per tensor: name, address, shape, byte size, layout, dtype | `tensor_manifest.json` in `atalla-sim/models` (`address`, `shape`, `bytes`, `storage_layout`, `gather_addr`, `gather_bytes`); `graph_schedule.plan.json` in the MLIR branch |
| Kernel manifest | which kernel implements each node, kernel library revision, unsupported nodes | `kernel_manifest.json` in `atalla-sim/models` (`schema_version`, `kernel_revision`, `bindings`, `unsupported`, `kernel_coverage`) |
| Node provenance | map from emitted call back to the source graph node (many-to-many after fusion or splitting) | node names in the FX manifests; `patterns` in the MLIR plan |
| Reference outputs | expected tensor per checked node, with the tolerance used | `numerical_report.json` in `atalla-sim/models`; recomputed live here |
| Build record | compiler, simulator and kernel revisions, flags, seed | `config.json` / `summary.json` here (`docs/benchmark_metrics.md`) |

If both the FX path and the MLIR path wrote this set, `bench/run_benchmark.py` could run either without
knowing which front-end produced it. What this repo would have to change to meet the boundary: emit through
`atalla_cc -p`, link one program (PR #6 is the first step), and write the two manifests. What is undecided
and needs owners from each side: the memory model (tiles or arena), the kernel ABI, and which repository
holds the kernel library.
