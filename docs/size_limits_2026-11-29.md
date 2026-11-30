# How large can the models be? Size limits, measured 2026-11-29

Branch `close/size-push` (from `close/fa26-wrapup` 6b9a8fe), compiler `atalla-arch` a9f5d529, functional sim
`main` d3bff9d, Python `~/.venvs/atalla` (3.11.6, torch 2.15.0). Every model run in this document is
`run_graph.py --mode validate --validate-inputs chained --seed 42` through `bench/run_benchmark.py`, with the
strict end-to-end gate enforced (cos >= 0.999, rel-L2 <= 0.02, rel-max <= 0.05; unchanged). All counts are
functional-simulator counters. Host times were taken on a machine with a load average of 45 to 75 from other
jobs, so the CPU-second columns are the comparable ones; wall seconds are an upper bound.

The limitation this replaces: "Models are small: AlexNetSmall at scale 0.01; 32-token, width-32 blocks".

<!-- SUMMARY-BEGIN -->
## Summary

| Model | Size in the baselines | Largest size that passes strict here | FLOPs | Dynamic packets | Functional-sim CPU time (compile + sim) | What stops the next step |
|---|---|---|---|---|---|---|
| alexnet_small | scale 0.01 (3.1 M FLOPs) | **scale 1.0** (full channel counts, 4096-wide classifier): cos 0.999965, rel-L2 0.0085 | 419 M | 27,961,434 | 68 s + 650 s | 32x32 input fixed in the model; BF16 accumulation already 0.021 to 0.024 at the 4096-wide layers; a 4096x4096 layer is a 338 MB image |
| gpt2_block | N=32, D=32, hidden 128 (0.99 M FLOPs) | **N=128, D=768, hidden 3072** (GPT-2 Small width, one head): cos 0.999992, rel-L2 0.0040; also N=256, D=256 (cos 0.999995) and N=1024, D=32 (cos 0.999997) | 1,914 M; 485 M; 177 M | 45,533,668; 12,625,874; 9,691,058 | 32 s + 1120 s; 20 s + 343 s; 31 s + 266 s | one attention head, one block type; host time (35,000 to 43,000 packets per CPU second) |
| vit_micro | N=32, D=32 (0.64 M FLOPs) | **N=128, D=256**: cos 0.999982, rel-L2 0.0060 | 156 M | 4,189,834 | 17 s + 120 s | attention is host NumPy at every size (fused kernel only for 32x32); larger sizes not run |

All 5 AlexNetSmall scales (0.125 to 1.0), all 12 + 4 `gpt2_block` points (32 to 1024 tokens, width 32 to 768; the 1024-token point is at width 32 and puts 1024-element softmax rows on the simulator) and
all 12 `vit_micro` points (32 to 128 tokens, width 32 to 256) pass the unchanged strict gate, seed 42. Two
`gpt2_block` stacks of two blocks pass (N=32 D=32 and N=64 D=64), and `gpt2_block` N=128 D=256 passes with GELU
on the simulator (22 nodes on the simulator, 0 on the host).

Nothing failed after the fixes, so no ceiling was reached by a failure; the sizes above are where the sweep
stopped. What got it there:

1. A GEMM layout defect for partial tiles (non-finite output at M=2, N=40, K=1024; scale 0.75 garbage). Fixed.
2. The compiler's vector-spill area at DRAM address 2,000,000 overwrote operand data in any layer image larger
   than about 1.9 MB (the scale-1.0 `conv2d_3` failure). Fixed in the layout, with a compile-time guard.
3. Softmax rows longer than 32 ran on the host. Now on the simulator up to 1024.
4. Model sizes were constants in the registry. Now `--tokens`, `--dim`, `--hidden`, `--blocks`.

The error that remains at large K is BF16 accumulation in the modelled datapath, quantified in section 3.
<!-- SUMMARY-END -->

## 1. What limited size, with evidence

Three of the limits below were defects in this repo's code generation and are fixed on this branch (rows
marked **fixed**). The rest are properties of the toolchain, the simulator model or the model definitions.

| # | Limiter | Where (file:line at this commit) | Effect before | State now |
|---|---|---|---|---|
| 1 | **Partial GEMM tiles read and write outside their operands.** The kernel moves full 32x32 tiles (`tile_m = min(32, M)`, `tile_n = min(32, N)`), so for `N > 32`, `N % 32 != 0` the last N tile loaded weight rows `N .. Np-1` from whatever followed `W'` and its C tile (stride `N`, width 32) wrapped into the next output row; for `M > 32`, `M % 32 != 0` the last M tile read rows past `A` and stored past `C` (over the zero row `Z`) | `atalla-graph/kernels/gemm.py` `_gemm_c_baseline` (fixed SDMA shapes); old layout in `codegen/c_emitter.py` `emit_conv` / `emit_linear` / `emit_matmul` | Harmless while the stray weight rows were zero padding (`(Np - N) * k_stride * 2 <= 4096` bytes of alignment slack). Beyond that the rows came from the C region: non-finite output at M=2, N=40, K=1024; AlexNetSmall scale 0.75 `conv2d_1` (256x144x432) cos 0.013 | **fixed**: `_gemm_image` (`codegen/c_emitter.py:342`) lays operands out on a padded `(Mp, Np)` tile grid with explicit zeros, the kernel is generated for the padded extents and the result is cropped on read-back (`crop_padded_result`). Same instruction, packet and byte counts |
| 2 | **Compiler vector-spill area at a fixed DRAM address.** `main`'s prologue sets x32/x33 to 2,000,000 (`lui_s x32, 15625`) and spilled vectors are stored at `x33 - 64k` | `aihw-ppci-compiler/ppci/arch/atalla/arch.py:217` (`self.scpad_fp_start = 2000000`), `:346` (prologue); the harness value written in `run_graph.py:137` (`sregs.write(33, ...)`) is overwritten | Any per-node image covering bytes 1,999,680 .. 1,999,999 had operand data overwritten. AlexNetSmall scale 1.0 `conv2d_3`: 160 BF16 cells of weight row 286 (0x1E8340 .. 0x1E847F), node rel-L2 0.166 | **fixed in the layout** (`_place`, `VEC_SPILL_LO/HI`, `c_emitter.py:267-276`): GEMM, relu, add, mul, layer-norm, GELU and max-pool buffers never straddle [0x1E0000, 0x1E9000). `check_vector_spill_band` (`c_emitter.py:303`, called from `compile_and_assemble`) refuses any image, per-node or single-program, with data in the band. The compiler constant itself is unchanged (not ours) |
| 3 | **Softmax row longer than one vector.** `use_numpy = row_len > 32` | `graph/tile_planner.py` `_plan_softmax`; `codegen/c_emitter.py` `emit_softmax` | Attention with more than 32 tokens ran its softmax on host PyTorch | **fixed**: `softmax_c_rows_wide` (`kernels/softmax.py`) handles rows of 33 to 1024 on the simulator; beyond 1024 (a row no longer fits one 32-row scratchpad tile) it still falls back, with the reason recorded |
| 4 | Model sizes hard-coded in the registry | `run_graph.py` `load_model` (was `ViTMicro(dim=32, n_tokens=32)`, `GPT2Block(n_tokens=32, dim=32, hidden=128)`) | No way to ask for another size from the CLI or the harness | **fixed**: `--tokens`, `--dim`, `--hidden`, `--blocks`; defaults unchanged |
| 5 | BF16 accumulation of the GEMM partial sum, once per 32-wide K tile | `functional_sim/src/components/gemm.py:92-106` (`compute_tile` rounds each tile product), C tile held in a BF16 scratchpad between K steps (`kernels/gemm.py`) | Error grows with `ceil(K / 32)`; section 3 | **inherent in the modelled datapath**; quantified, thresholds not changed |
| 6 | Signed 12-bit scalar immediates selected for constants up to 4095 | `aihw-ppci-compiler/ppci/arch/atalla/instructions.py:700-756, 1011-1055` (`value < 4096`); decode `functional_sim/src/components/decode.py:41` | `x * 2048` executes as `x * -2048` | guarded since `close/maxpool` (`check_scalar_immediates`, `c_emitter.py:1816`): compile error instead of wrong output. Did not fire in any run here. Remaining literal: `kernels/layernorm.py:39` (`grp * {D} * 2`) would trip the guard at D >= 2048 |
| 7 | Scratchpad geometry: 2 pads, 32 rows x 32 lanes; SDMA row/column counts are 5-bit fields | `run_graph.py:129-130` (`Scratchpad(slots_per_bank=32)`); `functional_sim/src/functional_sim.py:447-448`; `kernels/common.py:11` | Every kernel must tile to 32x32 | GEMM, add, mul, relu, GELU, max-pool and layer norm tile to any size (layer norm needs `D % 32 == 0`, `kernels/layernorm.py:14`); softmax row <= 1024; max-pool window <= 32; fused flash SDPA only for N = D = 32 (`graph/tile_planner.py:368-372`), so `vit_micro` attention at any other size is computed on the host, as in its default 32x32 baseline |
| 8 | SDMA row stride (`full_cols - 1`) is a 20-bit field | `functional_sim/src/functional_sim.py:449`; `kernels/common.py:11` | GEMM `k_stride` or `N` above 1,048,576 would alias | not reached (largest here: 4,096) |
| 9 | Host cost of building and loading the image | `functional_sim/build.py:1232` (`DRAMWriter._bytes`: one dict entry per byte), `:1338` (`render_data_mem`, one text line per 2 bytes); `functional_sim/src/misc/memory.py:21` | AlexNetSmall scale 1.0 `matmul` (4096x4096 weights, 33.5 MB): a 338 MB `.in` file per fully connected layer | unchanged (simulator code). Compile CPU seconds in section 2 are dominated by it |
| 10 | Simulator speed | functional sim is a Python interpreter loop | measured here: 35,000 to 43,000 packets per CPU second | unchanged; section 5 |
| 11 | Single attention head, batch 1, 32x32 input image | `model/gpt2_block.py:76`, `model/vit_micro.py`, `model/alexnet_small.py:29` (`fc_in = sc(256) * 4 * 4`), `run_graph.py` `load_model` (`torch.randn(1, 3, 32, 32)`) | Multi-head attention and larger images are not expressible | unchanged; multi-head needs a head split/merge and batched matmul lowering |
| 12 | Memory map of the consumers downstream | atalla-sim `models/build_model.py:26` (`DRAM_BASE = 0x80000`) with the same compiler constant (`third_party/aihw-ppci-compiler/ppci/arch/atalla/arch.py:217`) | An ELF with more than 2,000,000 - 0x80000 = 1,475,712 bytes of graph data from `DRAM_BASE` would reach the spill area in the same way | not ours; reported here for the atalla-sim / atalla-inference owners. Not run |

## 2. Root causes

### 2.1 GEMM non-finite output at M=2, N=40, K=1024 (and K=3456)

Reproduced before the fix with `tests/kernels/test_gemm_schedule._run_gemm_on_sim`, baseline schedule, seed 42,
random BF16 operands, float64 reference:

| Shape (M x N x K) | Before | After |
|---|---|---|
| 2 x 40 x 1024 | 1 non-finite element (row 1, column 5) | finite, rel-L2 0.0075 |
| 2 x 64 x 1024 | rel-L2 0.0059 | unchanged |
| 1 x 40 x 1024 | rel-L2 0.0060 | unchanged |
| 2 x 40 x 3456 | NaN metrics (recorded on `close/maxpool`) | finite, rel-L2 0.0157 |

Cause: limiter 1. With N = 40 the second N tile is 8 columns wide, but the kernel's weight DMA is always
32 rows of `W'`. Rows 40 to 63 start `40 * k_stride * 2` bytes into the weight region; the region was only
aligned up to the next 4 KiB plus 4 KiB, so for `k_stride = 1024` rows 42 and above were read from the C
region, that is, partial outputs were loaded as weights. The same tile's C store is 32 columns wide on a
40-column stride, so the 24 extra columns land on columns 0 to 23 of the next output row. With zero stray
weights that store rewrites the values it loaded; with partial outputs as weights it feeds results back into
results, which is how one element diverged to a non-finite value. It is a layout defect in this repo's
emitter, not a simulator or compiler bug and not precision.

Fix: `_gemm_image` pads `A` to `(Mp, k_stride)`, `W'` to `(Np, k_stride)` and `C` to `(Mp, Np)` with explicit
zeros, generates the kernel for `(Mp, Np, K)` and crops the read-back. For `M`, `N` each at most 32 or a
multiple of 32 the image is byte-identical to the old one. For the other shapes the kernel already executed
the same tile grid, so instruction, packet and SDMA byte counts do not change (checked: `alexnet_small` scale
0.25, which has a 48-channel layer, 1,934,724 dynamic packets before and after; `gpt2_block` 32x32 49,596,
equal to the committed baseline). Tests: `tests/kernels/test_gemm_layout.py` (three tail shapes on all three
schedules, padding stays exactly zero).

### 2.2 AlexNetSmall scale 0.75: garbage from `conv2d_1`

Not known before this sweep. Scale 0.75 gives 48, 144, 288, 192, 192 channels; `conv2d_1` is a 256x144x432
GEMM with a 16-channel N tail and `k_stride = 448`, so the stray weight rows (16 x 896 bytes) pass the
alignment slack and come from C. Measured before the fix: `conv2d_1` cos 0.013, final cos -0.427, exit 1.
Scale 0.25 (48 channels, `k_stride = 160`) passed only because 16 x 320 bytes is exactly the 5,120 bytes of
slack. Same cause and fix as 2.1.

### 2.3 AlexNetSmall scale 1.0: `conv2d_3` rel-L2 0.166

Reproduced on this branch before the fix: final rel-L2 0.040512 (cos 0.999356), `conv2d_3` (64x256x3456)
cos 0.986248 / rel-L2 0.165641, every node before it within 0.0104. All extents are multiples of 32, so it
is not 2.1.

Cause: limiter 2. A 1 x 320 x 3456 GEMM reproduces it in 18 s: exactly one output column (286) is wrong, by
89. Watching the simulator's memory writes shows no stray store into C; comparing the weight region after
the run with the image shows 160 BF16 cells of `W'` row 286 changed, at 0x1E8340 .. 0x1E847F. That is
1,999,680 .. 1,999,999: the 320 bytes below the constant 2,000,000 that the compiler loads into the vector
spill pointer in `main`'s prologue. `conv2d_3` is the first layer whose image (weights at 0x6E000 ..
0x21E000) covers that address; `matmul` and `matmul_1` at scale 0.5 and 1.0 cover it too and each lost part
of one weight row.

Fix: operands are placed around the band and an image with data in the band is refused at compile time
(`check_vector_spill_band` reads the spill top and frame sizes from the generated assembly, so a compiler
that moves the constant is caught as well). Test: `tests/kernels/test_gemm_layout.py`
(`test_weights_across_spill_band_on_sim`, `test_layout_and_spill_guard`).

The harness in `run_graph._run_emulator` sets x33 above the image before the run, which suggests the intent
was a spill area above the data; the compiler prologue overrides it. A cleaner fix belongs in the compiler
(take the spill top from the linker or from the caller) and is listed for the compiler owners.

## 3. Precision that is inherent: BF16 accumulation over K tiles

After the two layout fixes the remaining error at large K is arithmetic. The kernel keeps each output tile's
partial sum in a BF16 scratchpad and adds one 32-wide K tile per step, so the partial sum is rounded to BF16
`ceil(K / 32)` times. The reference (PyTorch BF16 on CPU) equals the exact product rounded once: it matches
`bf16(exact)` to the digits shown.

`atalla-graph/scripts/bf16_accumulation_probe.py` (host arithmetic only, no simulator) evaluates every GEMM
layer of AlexNetSmall with the reference BF16 inputs. rel-L2 against the exact float64 product of the BF16
operands, seed 42, scale 1.0 (files for 0.5, 0.75 and 1.0 in `docs/baselines-size-2026-11-29/bf16_accumulation/`):

| Layer | M x N x K | K tiles | Kernel model (BF16 partial sum) | Same loop, float32 partial sum | PyTorch BF16 reference | Kernel model vs PyTorch BF16 (what the gate sees) |
|---|---|---|---|---|---|---|
| conv2d | 1024 x 64 x 27 | 1 | 0.002384 | 0.001670 | 0.001670 | 0.002824 |
| conv2d_1 | 256 x 192 x 576 | 18 | 0.005585 | 0.001662 | 0.001662 | 0.005836 |
| conv2d_2 | 64 x 384 x 1728 | 54 | 0.008845 | 0.001641 | 0.001641 | 0.008980 |
| conv2d_3 | 64 x 256 x 3456 | 108 | 0.011953 | 0.001655 | 0.001655 | 0.012064 |
| conv2d_4 | 64 x 256 x 2304 | 72 | 0.010079 | 0.001655 | 0.001655 | 0.010227 |
| matmul (fc1) | 1 x 4096 x 4096 | 128 | 0.013828 | 0.001654 | 0.001654 | 0.013955 |
| matmul_1 (fc2) | 1 x 4096 x 4096 | 128 | 0.013337 | 0.001664 | 0.001664 | 0.013422 |
| matmul_2 (fc3) | 1 x 10 x 4096 | 128 | 0.018099 | 0.001924 | 0.001924 | 0.018644 |

Reading it:

* 0.0017 is the floor for any BF16 output (one rounding). A float32 partial sum reaches that floor at every K.
* The BF16 partial sum costs 0.0024 at one K tile and 0.012 to 0.018 at 108 to 128 K tiles, per layer, with
  exact inputs. This is the datapath the functional simulator models, not a kernel defect; the same loop in
  NumPy reproduces it without the simulator.
* On the simulator with chained inputs (section 4, scale 1.0) the same layers measure 0.0155 (`conv2d_3`),
  0.0175 (`conv2d_4`), 0.0211 (`matmul`) and 0.0242 (`matmul_1`): the two 4096-wide fully connected layers are
  over 0.02 as intermediates. The final output is at 0.0085 because the last layer has ten outputs and its
  bias add and the preceding ReLUs do not carry all of that error, so full scale passes the strict gate with
  the thresholds unchanged, but with less margin per layer than the final number suggests. A layer with K
  well above 4096 should be expected to miss 0.02 on arithmetic alone.
* `conv2d_3` at scale 1.0 measured 0.1656 before the fix against 0.0121 predicted here: the difference was
  the overwritten weight row (section 2.3), not precision.
* What would lower it without touching thresholds: accumulate K tiles in groups (two-level sum), or keep the
  partial sum wider than BF16 in the array. Both are design changes outside this branch; not done.


<!-- SWEEPS-BEGIN -->
## 4. Sweeps (after the fixes)

Per point: one `bench/run_benchmark.py` run, seed 42, chained inputs, strict gate enforced, default (legacy)
packetizer, default GEMM schedule. "Worst node" is the node with the largest rel-L2 against the PyTorch BF16
reference with chained inputs; the gate is on the final output only. CPU seconds are user + system time of the
run (compile = AtallaC to `.in` text including the DRAM image; sim = functional-simulator run). The run folders
are under `out/size/` (not committed); the rows are in `docs/baselines-size-2026-11-29/`.

Before the fixes, same command on the same branch point (6b9a8fe), for comparison:

| AlexNetSmall scale | Verdict | cos | rel-L2 | First failing node |
|---|---|---|---|---|
| 0.25 | PASS | 0.999990 | 0.0054 | none |
| 0.5 | PASS | 0.999993 | 0.0038 | none (`matmul` at 0.0235 as an intermediate) |
| 0.75 | **FAIL** | -0.426930 | 7.4e6 | `conv2d_1` (cos 0.013; section 2.2) |
| 1.0 | **FAIL** | 0.999356 | 0.0405 | `conv2d_3` (rel-L2 0.1656; section 2.3) |

**gpt2_block** (single run per point, seed 42; E / N / P = nodes on the simulator / on host NumPy / layout passthrough)

| Tokens N | Width D | MLP hidden | Verdict | cos | rel-L2 | rel-max | Worst node (rel-L2) | FLOPs | Dyn packets | Bytes loaded / written | E / N / P | Compile / sim CPU s | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | 128 | PASS | 0.999996 | 0.0029 | 0.0045 | mul (0.0074) | 990,157 | 49,596 | 162,688 / 61,440 | 21 / 1 / 7 | 14 / 1 | 35 |
| 32 | 64 | 256 | PASS | 0.999995 | 0.0030 | 0.0095 | matmul (0.0076) | 3,582,762 | 128,187 | 464,128 / 165,888 | 21 / 1 / 7 | 14 / 3 | 40 |
| 32 | 128 | 512 | PASS | 0.999996 | 0.0029 | 0.0036 | mul (0.0083) | 13,606,948 | 395,529 | 1,513,984 / 522,240 | 21 / 1 / 7 | 15 / 10 | 72 |
| 32 | 256 | 1024 | PASS | 0.999994 | 0.0035 | 0.0079 | matmul_7 (0.0102) | 53,011,224 | 1,370,853 | 5,401,600 / 1,824,768 | 21 / 1 / 7 | 16 / 36 | 169 |
| 64 | 32 | 128 | PASS | 0.999996 | 0.0027 | 0.0039 | mul (0.0077) | 2,273,130 | 116,948 | 370,816 / 143,360 | 21 / 1 / 7 | 14 / 3 | 38 |
| 64 | 64 | 256 | PASS | 0.999996 | 0.0028 | 0.0083 | matmul (0.0075) | 7,727,172 | 280,250 | 998,528 / 360,448 | 21 / 1 / 7 | 15 / 7 | 58 |
| 64 | 128 | 512 | PASS | 0.999996 | 0.0030 | 0.0071 | mul (0.0084) | 28,313,208 | 827,174 | 3,147,904 / 1,089,536 | 21 / 1 / 7 | 15 / 22 | 62 |
| 64 | 256 | 1024 | PASS | 0.999995 | 0.0033 | 0.0079 | add_8 (0.0102) | 108,197,088 | 2,802,302 | 11,022,464 / 3,727,360 | 21 / 1 / 7 | 17 / 74 | 311 |
| 64 | 768 | 3072 | PASS | 0.999991 | 0.0042 | 0.0070 | matmul_7 (0.0152) | 943,890,050 | 22,453,216 | 90,198,144 / 30,007,296 | 21 / 1 / 7 | 27 / 554 | 681 |
| 128 | 32 | 128 | PASS | 0.999997 | 0.0026 | 0.0038 | mul (0.0078) | 5,715,411 | 298,094 | 922,880 / 368,640 | 21 / 1 / 7 | 15 / 8 | 58 |
| 128 | 64 | 256 | PASS | 0.999996 | 0.0027 | 0.0082 | matmul (0.0077) | 17,698,823 | 649,178 | 2,277,632 / 835,584 | 21 / 1 / 7 | 16 / 18 | 104 |
| 128 | 128 | 512 | PASS | 0.999996 | 0.0029 | 0.0068 | mul (0.0085) | 61,021,551 | 1,791,986 | 6,775,040 / 2,359,296 | 21 / 1 / 7 | 16 / 48 | 203 |
| 128 | 256 | 1024 | PASS | 0.999995 | 0.0032 | 0.0074 | add_8 (0.0102) | 225,090,494 | 5,840,162 | 22,921,472 / 7,766,016 | 21 / 1 / 7 | 19 / 165 | 461 |
| 128 | 768 | 3072 | PASS | 0.999992 | 0.0040 | 0.0069 | matmul_7 (0.0152) | 1,913,681,408 | 45,533,668 | 182,862,080 / 60,850,176 | 21 / 1 / 7 | 32 / 1,120 | 1,750 |
| 256 | 256 | 1024 | PASS | 0.999995 | 0.0031 | 0.0074 | add_8 (0.0101) | 484,969,214 | 12,625,874 | 49,349,120 / 16,777,216 | 21 / 1 / 7 | 20 / 343 | 579 |
| 1024 | 32 | 128 | PASS | 0.999997 | 0.0025 | 0.0067 | mul (0.0074) | 176,747,676 | 9,691,058 | 27,682,816 / 12,124,160 | 21 / 1 / 7 | 31 / 266 | 496 |

**vit_micro** (single run per point, seed 42; E / N / P = nodes on the simulator / on host NumPy / layout passthrough)

| Tokens N | Width D | MLP hidden | Verdict | cos | rel-L2 | rel-max | Worst node (rel-L2) | FLOPs | Dyn packets | Bytes loaded / written | E / N / P | Compile / sim CPU s | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | 64 | PASS | 0.999995 | 0.0031 | 0.0033 | matmul_6 (0.0065) | 644,889 | 37,699 | 121,408 / 45,056 | 19 / 2 / 7 | 13 / 1 | 34 |
| 32 | 64 | 128 | PASS | 0.999988 | 0.0049 | 0.0065 | add_9 (0.0083) | 2,498,204 | 99,436 | 354,560 / 126,976 | 19 / 2 / 7 | 13 / 2 | 40 |
| 32 | 128 | 256 | PASS | 0.999986 | 0.0053 | 0.0093 | matmul_6 (0.0083) | 9,834,066 | 305,530 | 1,156,096 / 401,408 | 19 / 2 / 7 | 14 / 8 | 68 |
| 32 | 256 | 512 | PASS | 0.999982 | 0.0060 | 0.0088 | add_9 (0.0099) | 39,022,718 | 1,048,198 | 4,100,096 / 1,392,640 | 19 / 2 / 7 | 14 / 28 | 136 |
| 64 | 32 | 64 | PASS | 0.999995 | 0.0031 | 0.0066 | matmul_6 (0.0064) | 1,289,235 | 74,412 | 242,816 / 90,112 | 19 / 2 / 7 | 13 / 2 | 40 |
| 64 | 64 | 128 | PASS | 0.999988 | 0.0049 | 0.0099 | add_9 (0.0080) | 4,995,865 | 197,886 | 709,120 / 253,952 | 19 / 2 / 7 | 14 / 5 | 51 |
| 64 | 128 | 256 | PASS | 0.999986 | 0.0052 | 0.0061 | matmul_6 (0.0083) | 19,667,589 | 610,074 | 2,312,192 / 802,816 | 19 / 2 / 7 | 14 / 16 | 88 |
| 64 | 256 | 512 | PASS | 0.999981 | 0.0061 | 0.0089 | add_9 (0.0100) | 78,044,893 | 2,095,410 | 8,200,192 / 2,785,280 | 19 / 2 / 7 | 15 / 56 | 242 |
| 128 | 32 | 64 | PASS | 0.999995 | 0.0032 | 0.0063 | add_9 (0.0066) | 2,577,927 | 147,838 | 485,632 / 180,224 | 19 / 2 / 7 | 15 / 4 | 32 |
| 128 | 64 | 128 | PASS | 0.999989 | 0.0046 | 0.0065 | add_9 (0.0078) | 9,991,187 | 394,786 | 1,418,240 / 507,904 | 19 / 2 / 7 | 14 / 11 | 82 |
| 128 | 128 | 256 | PASS | 0.999986 | 0.0053 | 0.0087 | matmul_6 (0.0085) | 39,334,635 | 1,219,162 | 4,624,384 / 1,605,632 | 19 / 2 / 7 | 14 / 32 | 151 |
| 128 | 256 | 512 | PASS | 0.999982 | 0.0060 | 0.0085 | add_9 (0.0098) | 156,089,243 | 4,189,834 | 16,400,384 / 5,570,560 | 19 / 2 / 7 | 17 / 120 | 386 |

**alexnet_small** (1 x 3 x 32 x 32 input)

| Scale | Verdict | cos | rel-L2 | rel-max | Worst node (rel-L2) | First node over 0.02 | FLOPs | Static / dyn packets | Bytes loaded / written | E / N / P | Compile / sim CPU s | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.125 | PASS | 0.999980 | 0.0063 | 0.0116 | matmul (0.0093) | none | 10,048,727 | 3,631 / 581,054 | 1,912,808 / 301,396 | 21 / 0 / 4 | - / - | 65 |
| 0.25 | PASS | 0.999991 | 0.0052 | 0.0049 | matmul_1 (0.0125) | none | 30,237,278 | 3,631 / 1,934,724 | 7,029,928 / 995,988 | 21 / 0 / 4 | - / - | 166 |
| 0.5 | PASS | 0.999993 | 0.0038 | 0.0043 | matmul_1 (0.0169) | none | 106,158,785 | 3,631 / 7,138,638 | 26,728,488 / 3,425,556 | 21 / 0 / 4 | 29 / 166 | 674 |
| 0.75 | PASS | 0.999981 | 0.0068 | 0.0052 | matmul_1 (0.0204) | matmul_1 | 243,497,342 | 3,631 / 15,990,996 | 60,326,184 / 7,669,652 | 21 / 0 / 4 | 45 / 381 | 928 |
| 1.0 | PASS | 0.999965 | 0.0085 | 0.0101 | matmul_1 (0.0242) | matmul | 419,265,553 | 3,631 / 27,961,434 | 105,801,256 / 13,060,628 | 21 / 0 / 4 | 68 / 650 | 1,616 |

**other configurations**

| Model | Size | Flags | Verdict | cos | rel-L2 | FLOPs | Static / dyn packets | E / N / P | Compile / sim CPU s |
|---|---|---|---|---|---|---|---|---|---|
| gpt2_block | N=32 D=32 H=128 x2 | --blocks 2 | PASS | 0.999992 | 0.0041 | 1,980,314 | 7,560 / 99,192 | 42 / 2 / 14 | 30 / 3 |
| gpt2_block | N=128 D=256 H=1024 | --tokens 128 --dim 256 ATALLA_GELU_KERNEL=tanh | PASS | 0.999994 | 0.0034 | 228,150,668 | 4,176 / 6,589,437 | 22 / 0 / 7 | 19 / 169 |
| gpt2_block | N=64 D=64 H=256 x2 | --tokens 64 --dim 64 --blocks 2 | PASS | 0.999991 | 0.0041 | 15,454,344 | 7,742 / 560,500 | 42 / 2 / 14 | 31 / 15 |
<!-- SWEEPS-END -->

<!-- LEGAL-BEGIN -->
## 5. Largest configurations with RTL-legal packets, and what a cycle simulation would cost

`ATALLA_PACKETIZER=compiler` schedules the same assembly with the compiler's packetizer (packets pass
`ci/packet_legality.py`). Same seed, same command otherwise:

| Config | Packetizer | Verdict | cos | rel-L2 | Static packets | Dynamic packets | Retired instructions | Static / dynamic fill | Sim CPU s |
|---|---|---|---|---|---|---|---|---|---|
| gpt2_block N=128 D=256 | legacy (default) | PASS | 0.999995 | 0.0032 | 3,871 | 5,840,162 | 7,142,446 | 29.5% / 30.6% | 165 |
| gpt2_block N=128 D=256 | compiler | PASS | 0.999995 | 0.0032 | 6,766 (1.75x) | 20,729,780 (3.55x) | 7,143,107 | 17.0% / 8.6% | 228 |
| vit_micro N=128 D=256 | legacy (default) | PASS | 0.999982 | 0.0060 | 3,405 | 4,189,834 | 5,127,332 | 29.4% / 30.6% | 120 |
| vit_micro N=128 D=256 | compiler | PASS | 0.999982 | 0.0060 | 5,810 (1.71x) | 14,749,974 (3.52x) | 5,127,863 | 17.3% / 8.7% | 167 |
| alexnet_small scale 1.0 | legacy (default) | PASS | 0.999965 | 0.0085 | 3,631 | 27,961,434 | 32,542,673 | 29.4% / 29.1% | 650 |
| alexnet_small scale 1.0 | compiler | PASS | 0.999965 | 0.0085 | 6,169 (1.70x) | 82,919,890 (2.97x) | 32,542,694 | 17.4% / 9.8% | 923 |
<!-- LEGAL-ROWS -->

The cosine is identical to all printed digits in each pair and retired instructions differ by at most 0.01%: the two packetizers
run the same instructions in a different packing.

**Cycle-simulation estimate (not run).** Two measured inputs:

* atalla-sim a7f2209 throughput on this machine: the 128x32x32 baseline GEMM program
  (`cycle_runs/sim_a7f2209_merged/programs/baseline_128x32x32/O0/prog.in.gz`) took 38,411 cycles in 19.7 s
  wall and 6.7 s CPU on 2026-11-29 under the load described at the top, that is about 5,700 cycles per CPU
  second and 1,950 per wall second. `docs/crossref/README.md` records 30,578,230 cycles in 19,430 s (1,574
  per wall second) for a whole-model run, also on a loaded machine.
* Cycles per packet for this repo's GEMM code on atalla-sim: 38,411 cycles for 7,313 packets, 5.25 (same
  program, `-O0`, compiler packetizer, default machine).

Multiplying compiler-packetizer dynamic packets by 5.25 and dividing by the throughput:

| Config | Compiler-packetizer dynamic packets | Estimated cycles | Estimated atalla-sim time |
|---|---|---|---|
| gpt2_block N=128 D=256 | 20,729,780 (measured) | about 109 M | about 5.3 CPU hours; 15 to 19 hours wall at the loaded rates above |
| vit_micro N=128 D=256 | 14,749,974 (measured) | about 77 M | about 3.8 CPU hours; 11 to 14 hours wall at the loaded rates above |
| alexnet_small scale 1.0 | 82,919,890 (measured) | about 435 M | about 21 CPU hours; 2.6 to 3.2 days wall |
| gpt2_block N=128 D=768 | about 159 M (not measured: legacy 45,533,668 x 3.5, the ratio of the transformer rows above) | about 837 M | about 41 CPU hours; 5.0 to 6.2 days wall |
<!-- CYCLE-ROWS -->

These are order-of-magnitude figures: the 5.25 ratio comes from one single-GEMM program, other kernels
(softmax, layer norm, element-wise) have different stall profiles, and atalla-sim needs its own image format
(the `.in` files here do not run on it as emitted; `docs/crossref/README.md`). The practical reading is that a
cycle-accurate run of the largest configurations is an overnight-to-multi-day job per model on this simulator,
against 2 to 25 CPU minutes on the functional simulator.
<!-- LEGAL-END -->

## 6. What stops the next step

| Model | Largest strict-passing size here | Next step | What stops it |
|---|---|---|---|
| alexnet_small | scale 1.0 (64-192-384-256-256 channels, 4096-wide classifier), 419 M FLOPs | wider than 1.0, or an input larger than 32x32 | Input size and classifier geometry are fixed in the model definition (limiter 11). Per-layer BF16 accumulation is already 0.021 to 0.024 at the 4096-wide layers (section 3). Host cost: a 4096x4096 layer is a 338 MB image and about 240 CPU seconds; an 8192-wide one would be four times that. Not run |
| gpt2_block | N = 128, D = 768, hidden 3072 (GPT-2 Small width, one head, one block), 1,914 M FLOPs; also N = 256, D = 256 and N = 1024, D = 32 | GPT-2 Small geometry in full (12 heads, 12 blocks, up to 1024 tokens) | One head only (limiter 11). Width and tokens are no longer the limit: the wide-row softmax covers up to 1024 tokens. Host time grows with packets at 35,000 to 43,000 packets per CPU second |
| vit_micro | N = 128, D = 256 | attention on the simulator at these sizes | The fused attention kernel exists for N = D = 32 only, so `atalla_sdpa` is host NumPy at every size (2 host nodes, as in the 32x32 baseline). `gpt2_block` runs the same attention arithmetic on the simulator as separate matmul / mul / add / softmax nodes |

## 7. Reproduce

```bash
PY=~/.venvs/atalla/bin/python                      # docs/ENVIRONMENT.md
export PYTHONPATH=$PWD/aihw-ppci-compiler
# one point
$PY bench/run_benchmark.py --model alexnet_small --scale 1.0 --seed 42 --tag size-scale1.0 --quiet
$PY bench/run_benchmark.py --model gpt2_block --seed 42 --tag size-n128-d256 --quiet \
    --extra-args="--tokens 128 --dim 256"
# the named largest configurations (and their compiler-packetizer variants)
bench/run_size_baselines.sh 42
# tables
$PY bench/collect_size_sweep.py docs/baselines-size-2026-11-29
# precision table of section 3 (no simulator needed)
(cd atalla-graph && $PY scripts/bf16_accumulation_probe.py --scale 1.0 --seed 42)
# regression tests for the three fixes
$PY -m pytest tests/kernels/test_gemm_layout.py tests/kernels/test_softmax_wide.py -q
```

## 8. Checks on this branch (measured 2026-11-30 00:05 to 00:14, code at 72e4dd1)

| Suite | Command | Result |
|---|---|---|
| Kernel tests | `$PY -m pytest tests/kernels -q` | 33 passed (28 before, plus `test_gemm_layout.py` and `test_softmax_wide.py`) |
| Graph tests | `$PY -m pytest atalla-graph/tests -q` | 110 passed, 7 subtests (108 before, plus two planner tests) |
| CI set | `$PY -m pytest atalla-graph/tests/test_frontend_nosim.py bench/test_run_benchmark.py -q` | 19 passed |
| Simulator unit tests | `cd functional_sim && PYTHONPATH=../aihw-ppci-compiler $PY -m pytest tests/unit -q` | 77 passed |
| Baseline row unchanged | `bench/run_benchmark.py --model alexnet_small --scale 0.01 --seed 42` | 3,629 static / 98,980 dynamic packets, 117,593 retired, 97,652 / 9,276 bytes, cos 0.999999: equal to `docs/baselines-2026-11-29` |

Not run: `bench/ui/test_server.py` (needs gitignored run artifacts and rewrites a tracked workbook), the
compiler's own suite, and the full 33-run baseline set.

## 9. Not done

* No multi-head attention, no batch above 1, no input image above 32x32, no trained weights (random seeded
  weights and input, as in every other baseline).
* The single-program schedule mode (`--mode schedule --verify-schedule`) was not run at these sizes. Its GEMM
  staging already pads to the tile grid; `check_vector_spill_band` now refuses a schedule image that reaches
  the spill band instead of running it, which caps a single program at about 1.9 MB of DRAM until the
  schedule allocator skips the band.
* Nothing here ran on atalla-sim or RTL at the new sizes; section 5 is an estimate.
* The compiler constant behind limiter 2 and the immediate-range condition behind limiter 6 are unchanged
  upstream.
* One seed (42). No repeat runs, so no run-to-run spread is reported; the simulator is deterministic for a
  given image, the weights depend on the seed.

## 10. Independent rerun (2026-11-30, fresh worktree at 095fd28)

A second pass reran the following from a clean checkout of 095fd28 at a different path (same pins, seed 42
unless noted, strict gate enforced, host load average 8 to 35). Every count and accuracy figure matched the
tables above to the digits shown; only host times differ.

* Suites: kernel 33 passed, graph 110 passed + 7 subtests, CI set 19 passed, simulator unit 77 passed.
* Same numbers as sections 4 and 5: `alexnet_small` 0.01 and 1.0 (legacy and compiler packetizer); `gpt2_block`
  32x32, 128x256 (legacy, compiler packetizer, GELU on the simulator), 256x256, 1024x32, 128x768, 64x64 x2;
  `vit_micro` 32x32, 128x256 (legacy and compiler packetizer). CPU seconds here, compile + sim: `alexnet_small`
  1.0 64 + 572 (compiler packetizer 59 + 780), `gpt2_block` 128x768 26 + 935.
* Before the fixes, on 6b9a8fe: scale 0.75 FAIL (cos -0.426930, `conv2d_1` cos 0.012975); scale 1.0 FAIL
  (rel-L2 0.040512, `conv2d_3` 0.165641); GEMM 2x40x1024 one non-finite element at (1, 5); GEMM 1x320x3456
  only column 286 wrong (rel-L2 0.455, off by 99 with operands drawn from a fresh seed-42 generator; the 89
  in section 2.3 was taken on an uncommitted intermediate tree and could not be regenerated).
* Sizes and seeds outside the sweep, all PASS: `alexnet_small` 0.6 and 0.75 with seed 7 (rel-L2 0.0104,
  0.0071); `gpt2_block` N=100 D=96 seed 7 (0.0031) and N=40 D=32 x2 seed 3 (0.0039); `vit_micro` N=50 D=64
  seed 7 (0.0046). Isolated GEMMs with seed 7, all within 0.013 rel-L2 against float64: 33x65x97, 70x33x1024,
  100x100x1500, 40x330x3200, 2x280x3456, 300x32x3456, and 1x320x3456 on the double_buffer and
  weight_stationary schedules. Wide softmax rows of 33, 63, 65, 97, 200, 512, 1000 and 1023 elements
  (masked, all-negative, constant and large-offset inputs): rel-L2 at most 0.0041.
* The 4096x4096 `.in` file is 337,928,471 bytes (338 MB); earlier text here said 319 MB.
* atalla-sim a7f2209 on the same stored program: 38,411 cycles in 5.9 s wall / 5.7 s CPU at load 8 (about
  6,700 cycles per CPU second). The section 5 estimates use 5,700; with this rate they are about 15% lower in
  CPU hours, and wall time depends on load.
* Not rerun: the other grid points of section 4, `gpt2_block` 64x768, and the 0.125 to 0.5 AlexNetSmall rows
  (their committed runs predate the final code commit; see the Tree column in
  `docs/baselines-size-2026-11-29/README.md`).
