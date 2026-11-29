# Maxpool multi-channel fix and the strict-by-default verdict (2026-11-29)

All numbers were measured on 2026-11-29 in the worktree `sem-close/maxpool` (branch `close/maxpool`, base
`main` a4bfa93, submodules `aihw-ppci-compiler 351b5fab`, `functional_sim f159f0d`), Python
`~/.venvs/atalla/bin/python` (3.11), with `ATALLA_COMPILER_PATH` / `ATALLA_SIM_PATH` pointing at the
worktree's submodules. Model command (from `atalla-graph/`):

```
python run_graph.py --model alexnet_small --mode validate --scale <S> --seed 42 \
    --validate-inputs chained --strict-end --out-dir out/mp/<tag>
```

## Symptom

AlexNetSmall validated at `--scale 0.01` and `0.02`, but from `--scale 0.05` up the first maxpool node
was wrong while `conv2d` and `relu` before it were right (cos 0.999997):

| scale | first pool (C x H x W) | `pool` cos / rel_l2 before | final cos / rel_l2 before | verdict before |
|---|---|---|---|---|
| 0.05 | 3 x 32 x 32 | 0.497055 / 0.867823 | 0.999850 / 0.020024 | `FAIL` (rel_l2 0.020024 > 0.02) with `--strict-end` |
| 0.125 | 8 x 32 x 32 | 0.027710 / 1.16e18 | 0.156352 / 5.27e16 | `FAIL` with `--strict-end`; **exit 0 and no verdict line without it** (measured on the `main` tree) |

## Root cause: `muli_s` signed 12-bit immediate (same class as the `add` multi-tile bug)

`kernels/maxpool.py` computed each channel's DRAM pointer as `IN_BASE + ch * {H*W*2}`. For a 32x32
channel the stride is 2048 bytes and the compiler emitted (`out/mp/s005_before/pool.s`, lines 76 and 81):

```
muli_s x9, x9, 2048      # in_ptr  = ch * 2048
muli_s x9, x9, 1024      # out_ptr = ch * 1024
```

`aihw-ppci-compiler/ppci/arch/atalla/instructions.py` selects the immediate forms for every constant
`< 4096` (`MULI32(reg, CONSTI32)`, `condition=lambda t: t.children[1].value < 4096`; the same bound is on
`ADDI32`, `SUBI32`, `ANDI32`, `ORI32`, `DIVI32`), but the I-type immediate is a signed 12-bit field
(`functional_sim/src/components/decode.py`: `sign_extend(get_bits(instr, 34, 23), 12)`). `* 2048`
therefore executes as `* -2048`: channel 0 is correct, every later channel is loaded from
`IN_BASE - ch*2048`. With 3 channels that reads zeros/the config area (cos 0.497); with 8 channels the
out-of-range loads pull garbage (1e17).

So the trigger is not "output > 512 elements" as such; it is **a per-channel input of 1024 to 2047
elements with more than one channel** (stride literal in [2048, 4095]). Scale 0.01 and 0.02 have a single
channel at the 32x32 pool, which is why they passed. The old kernel also had a second latent limit: it
loaded a whole channel into one scratchpad, so `H > 32` overflowed the 5-bit SDMA row field with no error.

The compiler bound is still `< 4096` at the upstream tip checked on 2026-11-29 (`atalla-arch` a9f5d529,
`audit-clones/itap-aihw-ppci-compiler`), so the fix here is on the kernel side plus a guard.

## Fix

1. **`atalla-graph/kernels/maxpool.py`** — rewritten. Channel/row/column pointers are bumped with `int`
   locals (`in_ch_bytes`, `out_ch_bytes`, `row_in_step`, `row_out_step`, `col_step`), which the compiler
   materialises with `lui_s`/`addi_s` and adds with register-register `add_s`. The kernel now tiles a
   channel over rows (chunks of `(32 - pool) // stride + 1` output rows) and columns (chunks of 32, SDMA
   `full_cols = W`), so any `H` and `W` run on the emulator. The raw output layout `(C, H_out, W)` and the
   `maxpool_post` horizontal pass in `run_graph.py` are unchanged. For `H, W <= 32` the generated loop
   body is the same as before.
2. **Limits made explicit.** `pool > 32` (one window does not fit the 32-row scratchpad; hardware limit)
   raises `ValueError` in `maxpool_c`; the planner routes it to the NumPy fallback with a reason. The old
   silent `W > 32 -> NumPy` fallback is gone. `MaxPool2d` with `padding != 0`, `dilation != 1` or
   `ceil_mode=True` now raises `NotImplementedError` in `_plan_maxpool` (neither the kernel nor the NumPy
   fallback ever implemented them; they were silently ignored).
   Windows of `pool >= 8` did not compile at all, on main or with the first version of this fix: the
   unrolled window keeps `pool - 1` mask values live and ppci fails with
   `Tree MOVMASK[...] not covered` (reproduced with `maxpool_c(16, 16, 1, 8, 8)`). For
   `pool > UNROLL_MAX_POOL` (4) the kernel now walks the window in a runtime loop with one reused mask;
   `pool` 5, 8, 16 and 32 are bit-exact in `tests/kernels/test_maxpool.py`. For `pool <= 4` the
   generated C is byte-identical to the unrolled version, so no registered model's counts change.
3. **`codegen/c_emitter.py::compile_c` guard.** After ppci, the assembly is scanned for scalar I-type
   ops (`addi_s`, `subi_s`, `muli_s`, `divi_s`, `andi_s`, `ori_s`, `xori_s`, `modi_s`) whose immediate is
   outside [-2048, 2047]; any hit raises `RuntimeError` naming the instruction instead of emulating
   sign-wrapped code. `ATALLA_ALLOW_IMM12_OVERFLOW=1` bypasses it. It did not fire on any registered model
   (sweep below).

## Results after the fix

`tests/kernels/test_maxpool.py`: 9 shapes, raw kernel output bit-exact vs NumPy on BF16 inputs and pooled
output equal to `torch.nn.functional.max_pool2d` (C x H x W, pool/stride): 2x8x8 2/2, 3x32x32 2/2,
8x32x32 2/2, 24x16x16 2/2, 2x40x40 2/2, 1x70x40 2/2, 2x64x64 3/2, 1x33x65 3/1, 2x9x100 2/2.

AlexNetSmall, seed 42, chained, strict (thresholds cos >= 0.999, rel_l2 <= 0.02, relmax <= 0.05):

| scale | final cos | final rel_l2 | pool / pool_1 / pool_2 cos | verdict | first failing node |
|---|---|---|---|---|---|
| 0.01 | 0.999999 | 0.001287 | 0.999996 / 0.999995 / 0.999999 | PASS, exit 0 | none |
| 0.02 | 0.999997 | 0.002838 | 0.999997 / 0.999995 / 0.999997 | PASS, exit 0 | none |
| 0.05 | 0.999997 | 0.002652 | 0.999997 / 0.999992 / 0.999993 | PASS, exit 0 | none |
| 0.125 | 0.999980 | 0.006301 | 0.999997 / 0.999990 / 0.999976 | PASS, exit 0 | none |
| 0.25 | 0.999988 | 0.005893 | 0.999996 / 0.999991 / 0.999950 | PASS, exit 0 | none |
| 0.5 | 0.999993 | 0.003755 | 0.999996 / 0.999990 / 0.999923 | PASS, exit 0 (318 s) | none |
| 1.0 | 0.999300 | 0.043785 | 0.999996 / 0.999984 / 0.996172 | **FAIL, exit 1** (rel_l2 0.043785 > 0.02; 1504 s) | `conv2d_3` (not a pool) |

Scale 1.0 is a different problem, not maxpool: every node up to `relu_2` is within rel_l2 0.0104, then
`conv2d_3` (384 -> 256 channels, GEMM K = 3456) drops to cos 0.985865 / rel_l2 0.167947 / relmax 0.960280
and the error carries to the output (`pool_2` only passes its input's error through: 0.0956 in, 0.0874
out). Not root-caused here. Two observations from a quick isolated-GEMM probe (`tests/kernels/
test_gemm_schedule._run_gemm_on_sim`, baseline schedule, random BF16 data, float64 reference):
`M=1, N=64` is clean for K = 1024 ... 4096 (rel_l2 0.008 to 0.017, growing with K), but
`M=2, N=40, K=1024` returns one non-finite element (row 1, column 5) and `M=2, N=40, K=3456` returns NaN
metrics, while `M=2` with N = 32 or 64 is clean. So there is a separate GEMM defect for some
partial-N-tile shapes with M > 1; whether it is what hits `conv2d_3` (N = 256) is not established.

## Verdict: strict is now the default

Before: without `--strict-end` a chained run printed `RELAXED PASS (cos>0.95 only)` (or nothing below
0.95) and exited 0 whatever the error; the scale-0.125 garbage run exited 0.

Now (`run_graph.py`, `end_to_end_verdict`):

| mode | strict thresholds met | missed, output cos > 0.95 | output cos <= 0.95 |
|---|---|---|---|
| default, or `--strict-end` (kept as a no-op) | `PASS (strict: ...)`, exit 0 | `FAIL (strict ...)` + reasons, **exit 1** | `FAIL`, **exit 1** |
| `--relaxed-end` | `PASS (strict: ...)`, exit 0 | `RELAXED PASS ... STRICT THRESHOLDS NOT MET` + reasons, exit 0 | `FAIL (relaxed ...)`, **exit 1** |
| `--validate-inputs oracle` (strict does not apply) | n/a | `RELAXED PASS`, exit 0 | `FAIL (relaxed ...)`, **exit 1** |

* The metrics JSON always carries `strict_pass` (measured on every chained run, `null` only in oracle
  mode), `strict_fail_reasons`, `strict_end_to_end` (was the gate enforced) and a new `verdict`
  (`pass` / `relaxed_pass` / `fail`). NaN metrics now fail the gate.
* `run_validate(...)` as a library call keeps `strict_end_to_end=False`; only the CLI default changed.
* `bench/run_benchmark.py` passes the exit code through and still writes `config.json`/`summary.json`
  (new fields `verdict`, `strict_enforced`); `bench/tracker_export.py` labels such a run "Fails accuracy
  gate"; the workbench "Strict end check" box is on by default and, when off, passes `--relaxed-end`.

Strict was made the default because every registered baseline passes it (measured, seed 42, default
flags, exit 0): basic, layernorm_smoke, vit_micro (default and `ATALLA_SDPA_FLASH=1`), gpt2_mlp (default
and `ATALLA_GELU_KERNEL=tanh`), gpt2_attn, gpt2_block (default, tanh GELU, and
`ATALLA_GEMM_SCHEDULE=double_buffer`), `basic --training`, and alexnet_small at scales 0.01 to 0.5 (scale 1.0 fails the gate, see above; it was never a baseline). The
worst rel_l2 in that set is 0.006301 (alexnet_small 0.125) against the 0.02 threshold.

## Not fixed here

* The compiler pattern conditions (`value < 4096` should be `-2048 <= value < 2048`) in
  `aihw-ppci-compiler`; that is a submodule owned by the compiler team. The `compile_c` guard turns any
  future instance into an immediate error.
* The horizontal half of the pool still runs in Python (`maxpool_post`), as before.

Also repaired: `atalla-graph/scripts/debug_maxpool_golden.py` failed at import on `main`
(`cannot import name 'ADDR_TABLE' from 'kernels'`, the simulator's `kernels` package shadows the graph
one); it now imports through `codegen.c_emitter` and `--case all` reports 6/6 cases passing.
