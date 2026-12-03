# Contributing: how to add a new kernel

This guide walks through adding a compute kernel to the Atalla pipeline: standalone checks first, then AtallaC reference, then parameterized generator, then graph wiring.

## Prerequisites

- Clone **with submodules** (`functional_sim`, `aihw-ppci-compiler`, both on Purdue ITaP). See `README.md` and `docs/ENVIRONMENT.md`.
- Python **3.11** venv with **PyTorch**, **NumPy**, **pytest**, and `pip install -e aihw-ppci-compiler`.
- Run the two test suites before and after: `python -m pytest atalla-graph/tests -q` and `python -m pytest tests/kernels -q` (or `./run_kernel_tests.sh`). Both need the submodules; expected counts are in `docs/ENVIRONMENT.md` section 4.
- From repo root, emulator code lives in **`functional_sim/`** (submodule); graph code in **`atalla-graph/`**.

## Architecture (four layers)

```
Layer 1: functional_sim/kernels/build_*.py — hand-written asm + DRAMWriter; run on emulator
Layer 2: aihw-ppci-compiler/test_validation_kernels/*.c — fixed-shape reference AtallaC (compiler team's CI kernels)
Layer 3: atalla-graph/kernels/*.py   — parameterized AtallaC strings for arbitrary shapes
Layer 4: atalla-graph/codegen/c_emitter.py — emit_* + DRAMWriter + graph plumbing
```

Work bottom-up: validate Layer 1 on the emulator, then promote. Layers 1 and 2 live in the submodules and are
optional reading; kernels added this semester started at Step 2b (static `.c` + `tests/kernels/`) and that is the
recommended route. Paths below were checked against the 2026-11-03 pins (compiler `351b5fab`, sim `f159f0d`); the pins are now `a9f5d529` / `d3bff9d`.

## Step 0: Study `relu`

| Layer | File | Role |
|-------|------|------|
| 1 | `functional_sim/kernels/build_relu.py` | Small BF16 tile, mask+ReLU, `render_testfile` |
| 2 | `aihw-ppci-compiler/test_validation_kernels/relu.c` | Same idea in AtallaC |
| 3 | `atalla-graph/kernels/relu.py` | `relu_c(total, width)` generator |
| 4 | `c_emitter.py` → `emit_relu()` | DRAM + `relu_c()` + output addr |

Also read **`functional_sim/ASSEMBLY_SYNTAX.md`** for current **`scpad.ld` / `scpad.st`** (three scalar operands + packed metadata) and **`vreg.ld` / `vreg.st`** (five operands: vd/vs, base, row reg, `num_cols`, `sid`).

## Step 1: Ground-truth asm (`functional_sim/kernels/build_<op>.py`)

Hand-write a minimal kernel and DRAM image using **`build.py`**: `DRAMWriter`, `assemble_file` (or scheduled path via `build_compiler.compile_asm` for multi-slot packets), `emit_test_format`, `render_testfile`.

**Do not copy decade-old 5-operand `scpad.ld` text** from informal examples. Follow **`kernels/build_gemms.py`**, **`kernels/build_relu.py`**, or **`emit_sdma_metadata_asm()`** in `build.py` for SDMA setup, and **`ASSEMBLY_SYNTAX.md`** for mnemonics.

Sketch:

```python

import numpy as np
from build import DRAMWriter, assemble_file, emit_test_format, render_testfile

# 1) asm: use li_s / scpad.ld rs1, rs2, rs3 / vreg.ld vd, rs1, rs2, ncols, sid / …
# 2) DRAMWriter: ADDR_TABLE at 0x3C + bf16 payload
# 3) instrs = assemble_file(asm)
# 4) final = render_testfile(emit_test_format(instrs), img.render_data_mem())
```

Run:

```bash
cd functional_sim
python -m kernels.build_myop -o /tmp/myop.in     # e.g. python -m kernels.build_relu -o /tmp/relu.in
python run.py --input_file /tmp/myop.in
```

Compare emulator `.out` regions against NumPy.

## Step 2: Reference C (`aihw-ppci-compiler/test_validation_kernels/<op>.c`)

Use intrinsics consistent with **`atalla-graph/kernels/*.py`** and the compiler README.

| Intrinsic | Role |
|-----------|------|
| `scpad_load(sp, gmem, sdma_ctl)` | DMA DRAM → scratchpad (third arg is packed metadata, often via `li_s`) |
| `scpad_store(sp, gmem, sdma_ctl)` | Scratchpad → DRAM |
| `vector_load(sp_row, row_idx, num_cols_m1, sid)` | Load one row into a `vec` |
| `vector_store(v, sp_row, row_idx, num_cols_m1, sid)` | Store `vec` to scratchpad row |
| `vec_op_masked(...)`, `make_mask(...)` | Masked element ops |
| `load_weights(v)` | `lw.vi` path into systolic |
| `gemm(...)` | MAC into accumulator vector |
| `sqrt(x)` | Scalar BF16 sqrt (where supported) |

**ADDR_TABLE** base is **`0x3C` (decimal 60)** — same constant as `ADDR_TABLE` in `atalla-graph/kernels/common.py`.

**Packed SDMA control:** compute `sdma_ctl_val` in **`atalla-graph/kernels/common.py`**. Runtime-configured kernels (Step 3b) write it into configuration memory and load it in C, with no C statements generated in Python; generated kernels (Step 3a) emit it as a literal with `sdma_ctl_expr` (or mirror the integer in `asm("li_s …")` in standalone C).

Compile:

```bash
cd aihw-ppci-compiler
PYTHONPATH=$PWD python atalla_cc -S test_validation_kernels/relu.c -o /tmp/relu.s   # use the 3.11 venv python
```

Schedule / encode the `.s`:

```bash
cd ../functional_sim
python -c "
import build_compiler as bc
s = open('/tmp/relu.s').read()
text, _, _ = bc.compile_asm(s)
print(text[:800])
"
```

## Step 2b: Static `.c` kernel + standalone test (`atalla-graph/kernels/<op>.c`, `tests/kernels/test_<op>.py`)

Newer kernels (avgpool, batchnorm, gelu, upsample, sum_dim, mse_loss, threshold_backward) are developed as a
**static `.c` file** with a fixed ADDR_TABLE layout, verified by a pytest in `tests/kernels/` that runs the
5-step flow: `atalla_cc -p -S` (compiler packetizer) -> spill check (no `sw_s`/`lw_s` on `x8` inside the loop)
-> `build_compiler.py --prepacked` -> `run.py` -> BF16 NumPy golden diff. Copy `tests/kernels/test_avgpool.py`;
paths come from `tests/kernels/_paths.py` (`ATALLA_COMPILER_PATH` / `ATALLA_SIM_PATH` or the submodules).

Current kernel style: read the config table through a pointer, no inline asm for loads, and finish with
`atalla_halt()`:

```c
int main() {
    int* cfg_ptr = (int*)60;          /* ADDR_TABLE = 0x3C */
    int IN_GMEM  = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);
    ...
    atalla_halt();
    return 0;
}
```

## Step 3: Kernel source (`atalla-graph/kernels/<op>.py`)

Two styles coexist for the graph kernels. `ATALLA_KERNEL_SOURCE` (see `kernels/common.py`) selects which one
`add_c`, `mul_c`, `relu_c`, `gemm_c`, `softmax_c*`, `maxpool_c` and `layernorm_c` return and which emitter
contract `codegen/c_emitter.py` pairs with it: `generated` (default) or `runtime`. A new op needs only one of
the two; say which in the PR.

### Step 3a: Generator (default, `ATALLA_KERNEL_SOURCE=generated`)

Return AtallaC source as a string. Match **argument order** used in **`gemm.py` / `relu.py`** for `vector_load` / `vector_store` / `scpad_load`.
The sketch below still shows the older `asm("lw_s ...")` config loads for reference; new generators should use the `*(cfg_ptr + n)` / `atalla_halt()` form shown in Step 2b (see `kernels/relu.py`).

Example shape (adjust ops and SDMA vars):

```python
# atalla-graph/kernels/myop.py
import math
from kernels.common import ADDR_TABLE, TILE, sdma_ctl_expr

def myop_c(total: int, width: int = 32) -> str:
    rows = math.ceil(total / width)
    w_m1 = width - 1
    sp_rows = min(rows, TILE)
    tile_count = math.ceil(rows / sp_rows)
    tile_bytes = sp_rows * width * 2
    sdma_s = sdma_ctl_expr("sdma_ctl", 0, sp_rows, width, width)

    return (
        "int main() {\n"
        f"    int cfg = {ADDR_TABLE};\n"
        "    int IN_GMEM;\n"
        "    int OUT_GMEM;\n"
        '    asm("lw_s %0, 0(%1)" : "=r"(IN_GMEM)  : "r"(cfg));\n'
        '    asm("lw_s %0, 4(%1)" : "=r"(OUT_GMEM) : "r"(cfg));\n'
        "\n"
        "    int sp = 0;\n"
        "    int ncols = 1;\n"
        f"{sdma_s}"
        "\n"
        "    int tile = 0;\n"
        f"    while (tile < {tile_count}) {{\n"
        "        scpad_load(sp, IN_GMEM, sdma_ctl);\n"
        "\n"
        "        int row = 0;\n"
        f"        while (row < {sp_rows}) {{\n"
        f"            vec v = vector_load(sp, row, {w_m1}, 0);\n"
        "\n"
        "            /* --- your op on v --- */\n"
        "\n"
        f"            vector_store(v, sp, row, {w_m1}, 0);\n"
        "            row = row + 1;\n"
        "        }\n"
        "\n"
        "        scpad_store(sp, OUT_GMEM, sdma_ctl);\n"
        f"        IN_GMEM = IN_GMEM + {tile_bytes};\n"
        f"        OUT_GMEM = OUT_GMEM + {tile_bytes};\n"
        "        tile = tile + 1;\n"
        "    }\n"
        "\n"
        '    asm("halt");\n'
        "    return 0;\n"
        "}\n"
    )
```

### Step 3b: Source wrapper (`ATALLA_KERNEL_SOURCE=runtime`)

Keep the complete algorithm in `kernels/<op>.c`. Python reads it unchanged:

```python
from .source import read_kernel


def myop_c(total: int, width: int = 32) -> str:
    return read_kernel("myop.c")
```

Define runtime configuration offsets in `kernels/common.py`, then write the
values in the emitter using `_write_runtime_params`. Use integer words for
counts, addresses, masks, strides, and SDMA control; use FP32 words for float
parameters. C reads the same offsets relative to address 60. Existing wrapper
arguments can remain for API compatibility; they do not specialize source.

Vector load/store `num_cols_m1` and scratchpad IDs must be compile-time
constants. Prefer fixed 32-lane instructions plus runtime DMA geometry and
lane masks. Ensure inactive lanes are initialized before a reduction or GEMM
can consume them. Pad the final DMA tile and allocate buffers accordingly.

Register in **`atalla-graph/kernels/__init__.py`** if you use a central export.

## Step 4: Graph emitter (`codegen/c_emitter.py`)

Add **`emit_myop()`** building `LayerEmission` (`c_source`, `dram`, `output_addr`, shapes, flags). Dispatch from **`emit_node()`**. Map FX op → **`atalla_op`** string in **`graph/fx_capture.py`** (`_OP_MAP` / `_METHOD_MAP` / `_MODULE_MAP`).

## Step 5: Validate

```bash
cd atalla-graph
python run_graph.py --model basic --mode validate
python run_graph.py --model alexnet_small --mode validate

python run_graph.py --model basic --mode validate --metrics-json metrics_basic.json
```

Expect **`emulator`** (not `NumPy`) for your op; check per-node cosine / `max_diff` in verbose logs.
For the backward path, `--training` validates loss and parameter gradients; add a `_plan_<op>_backward`
in `graph/tile_planner.py` and an `emit_<op>_backward` in `codegen/c_emitter.py`.

Record a baseline with the harness (`bench/run_benchmark.py`, output under `docs/baselines/`; rebuild the
workbook with `bench/build_workbook.py`).

**GEMM note:** the pins (`a9f5d529` / `d3bff9d`) are past the `investigate-weight-load-order` change:
`lw.vi` shifts in at column 0, and `kernels/gemm.py` pushes weight rows last-to-first. Any new kernel that
calls `load_weights` must do the same and must push a full 32-row tile (nothing clears the buffer).
<!--

## Common issues

| Problem | What to check |
|---------|----------------|
| `Unknown mnemonic for scheduling` | `build_compiler.py` aliases / spelling vs `ASSEMBLY_SYNTAX.md` |
| Immediate / offset overflow | Load the parameter from a u32 configuration word (runtime kernels), or `asm("li_s %0, VAL")` / the `sdma_ctl_expr` pattern (generated kernels) |
| `Tree … not covered` / stack errors | Reduce live `vec` variables; compiler frame limits |
| `cos` ≈ 0 or garbage | BF16 layout, ADDR_TABLE, SDMA metadata, GEMM mask (`mv.stm`), spill vs GMEM in emulator |
| Op stuck as NumPy | `skip_emulator` / missing `emit_*` dispatch / unsupported `atalla_op` |
-->

## File quick reference

| Piece | Location |
|-------|----------|
| Emulator loop | `functional_sim/src/functional_sim.py` |
| Scratchpad / GMEM vector access | `functional_sim/src/components/scpad_ls.py` |
| Scheduler + encoder (legacy path used by the graph) | `functional_sim/build_compiler.py` |
| VLIW packetizer (compiler path, `atalla_cc -p`) | `aihw-ppci-compiler/ppci/arch/atalla/packetizer.py` |
| `.in` -> flat RAM hex for RTL | `functional_sim/merged_in_to_ram_hex.py` (see `docs/flat_ram_layout_finding.md`) |
| DRAM + single-issue asm | `functional_sim/build.py` |
| Opcodes | `functional_sim/src/misc/opcode_table.py` |
| Compiler backend | `aihw-ppci-compiler/ppci/arch/atalla/` |
| AtallaC frontend | `aihw-ppci-compiler/ppci/lang/atalla_c/` |
| Deep dive | `pipeline_reference.md` |
