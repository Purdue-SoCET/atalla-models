# Inference-stack baselines (atalla-inference ELF on functional sim + atalla-sim)

Generated 2026-11-29T21:18:25+00:00 by `bench/inference/build_inference_readme.py` from `*/summary.json` in this directory. What the columns mean, how the runs were produced and how they relate to RTL and to the legacy per-node numbers: `docs/inference_stack_benchmarks.md`.

## Stack under test

| Repo | SHA (all runs) | git describe | Clean tree | Equals atalla-inference gitlink |
|---|---|---|---|---|
| atalla-inference | `0707ac4dcf` | 0707ac4 | yes | n/a |
| atalla-kernels | `760e3893d6` | 760e389 | yes | yes |
| aihw-ppci-compiler | `4830deaacb` | 4830deaa | yes | yes |
| atalla-functional-sim | `d3bff9db33` | d3bff9d | yes | yes |
| atalla-sim | `42245aa46b` | v1.3.0-6-g42245aa | yes | yes |
| atalla-training-datasets | `c660570402` | c6605704 | yes | yes |
| atalla-models (this harness) | `a4bfa93a13` | a4bfa93 | yes | n/a |

atalla-sim configuration (same for all runs): version 1.3.0, 79 opcodes, table 391c503f15; `build_atalla_platform` defaults plus `{'strict': True}`; icache 8,192 B (128 x 64 B lines, direct-mapped, cold start); dcache 4,096 B 4-way; DRAM model: fixed latency, 6 cycles, 8 B bursts, AXI bus: NO; meissa array 32x32, 16 lanes, 4 scratchpads; native extension: not built (pure Python models). Compiler: -O2 through atalla-inference compile_kernels.py: ppci api atalla_c_to_ir -> optimize(level) -> ir_to_object(packetize=True); callee-save x9,x11,x18-x27; CFG CleanPass omitted for conv_2d_nchw_fchw.c, pooling_nchw_max.c, layout.c, graph_tiles.c.

## Headline table

| Model / tag | Scale | Layers within atol/rtol of PyTorch | Final cosine | Max abs err (any layer) | fsim == atalla-sim, bit-exact, all layers | **Cycles** (atalla-sim) | Stall cycles | Dyn packets (fsim, incl. NOP packets) | Non-NOP packets (fsim = atalla-sim issued) | Retired instrs | Static packets (ELF) | FLOPs (fsim counted) | SDMA bytes (fsim) | ELF sha256 | Same bytes as RTL repo ELF | Run id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basic / default | 0.01 | 9/9 | 1.000000 | 0 | yes | 36,940 | 13,315 | 16,393 | 5,205 | 5,666 | 1,062 | 213,914 | 57,344 | `07c162815f9873a7` | no | basic__default__20261129-1634 |
| alexnet_small / scale0.01 | 0.01 | 22/22 | 0.999999 | 0.007812 | yes | 4,772,253 | 1,945,996 | 1,749,271 | 1,452,612 | 1,668,408 | 2,700 | 6,637,712 | 238,592 | `1d56f6d49edecb88` | tb/elf/alexnet_small/alexnet_small.elf | alexnet_small__scale0.01__20261129-1634 |
| alexnet_small_checkpoint / shapes-low-tri_wide | 0.03125 | 14/22 | 0.999991 | 0.09375 | yes | 7,639,820 | 3,348,561 | 2,902,293 | 2,304,087 | 2,660,038 | 2,700 | 10,754,968 | 554,624 | `d536687ff7814588` | tb/elf/alexnet_small/shapes_triangle.elf | alexnet_small_checkpoint__shapes-low-tri_wide__20261129-1634 |

## Where the cycles go (atalla-sim PerfMonitor; shares of total cycles, sum to 100%)

| Model / tag | Cycles | Packet issued | icache miss (frontend:icache) | Refill after flush (frontend:refill) | Register-hazard stall | ...waiting on (top 3) | Other stalls | Halt drain |
|---|---|---|---|---|---|---|---|---|
| basic / default | 36,940 | 14.1% | 13.9% | 35.2% | 33.4% | sdma 23.3%, scalar_alu 4.1%, scalar_load 2.4% | 2.7% | 0.8% |
| alexnet_small / scale0.01 | 4,772,253 | 30.4% | 15.2% | 13.6% | 38.0% | scalar_alu 24.2%, scalar_load 6.0%, branch 2.1% | 2.8% | 0.0% |
| alexnet_small_checkpoint / shapes-low-tri_wide | 7,639,820 | 30.2% | 11.8% | 14.2% | 39.6% | scalar_alu 24.3%, scalar_load 6.5%, scalar_muldiv 2.7% | 4.2% | 0.0% |

## Unit utilisation (busy cycles / total cycles; units overlap, columns do not sum to 100%)

| Model / tag | Systolic array | GSAU | Vector lanes | VLSU0 / VLSU1 ... | Scalar EX units | Scalar LSU | dcache | SDMA per scratchpad | DRAM channel | Array MAC utilisation | icache line fills | Flushes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basic / default | 8.3% | 10.1% | 2.6% | 8.4% / 4.9% | ex2 1.7% / ex4 0.7% | 5.1% | 5.3% | 18.2% / 9.5% | 30.1% | 0.2599% | 464 | 709 |
| alexnet_small / scale0.01 | 1.2% | 1.4% | 2.6% | 0.7% / 0.6% / 0.3% / 0.4% | ex2 1.5% / ex4 5.3% | 10.9% | 10.4% | 0.4% / 0.1% / 0.4% / 0.5% | 12.6% | 0.0362% | 67,667 | 143,607 |
| alexnet_small_checkpoint / shapes-low-tri_wide | 1.3% | 1.5% | 2.3% | 0.8% / 0.5% / 0.2% / 0.7% | ex2 1.3% / ex4 6.4% | 12.0% | 11.5% | 0.8% / 0.1% / 0.3% / 0.9% | 10.6% | 0.0394% | 86,917 | 189,692 |

## Instruction mix (ops issued on atalla-sim, by executing unit)

| Model / tag | Ops | Scalar ALU/BF16/convert | Scalar load/store | Branch | Vector lanes | Vector reg load/store | Systolic (gemm + lw.vi) | SDMA | Slot fill of issued packets |
|---|---|---|---|---|---|---|---|---|---|
| basic / default | 5,666 | 2,396 (42.3%) | 403 (7.1%) | 1,267 (22.4%) | 482 (8.5%) | 898 (15.8%) | 192 (3.4%) | 28 (0.5%) | 27.2% |
| alexnet_small / scale0.01 | 1,668,408 | 1,143,430 (68.5%) | 154,164 (9.2%) | 283,199 (17.0%) | 64,919 (3.9%) | 16,969 (1.0%) | 3,456 (0.2%) | 2,271 (0.1%) | 28.7% |
| alexnet_small_checkpoint / shapes-low-tri_wide | 2,660,038 | 1,855,165 (69.7%) | 278,939 (10.5%) | 384,567 (14.5%) | 94,414 (3.5%) | 34,100 (1.3%) | 6,016 (0.2%) | 6,837 (0.3%) | 28.9% |

## Cycles by function (atalla-sim Profiler rolled up by ELF function symbol; top 8)

**basic / default**: `matmul_kernel` 18,007 (48.7%); `add_kernel` 12,693 (34.4%); `relu_kernel` 5,234 (14.2%); `run_graph` 683 (1.8%); `(halt drain)` 306 (0.8%); `(boot stub)` 14 (0.0%); `mul_kernel` 3 (0.0%)

**alexnet_small / scale0.01**: `atalla_stage_row` 2,503,292 (52.5%); `atalla_extract_row` 722,065 (15.1%); `conv_kernel` 545,182 (11.4%); `maxpool_kernel` 454,423 (9.5%); `atalla_write_value` 232,260 (4.9%); `atalla_compute_tile` 217,524 (4.6%); `matmul_kernel` 41,147 (0.9%); `relu_kernel` 30,647 (0.6%)

**alexnet_small_checkpoint / shapes-low-tri_wide**: `atalla_stage_row` 3,261,097 (42.7%); `maxpool_kernel` 1,322,599 (17.3%); `conv_kernel` 1,003,510 (13.1%); `atalla_extract_row` 774,600 (10.1%); `atalla_write_value` 700,548 (9.2%); `atalla_compute_tile` 262,514 (3.4%); `matmul_kernel` 164,361 (2.2%); `relu_kernel` 92,742 (1.2%)

## Per-layer attribution

One row per kernel call of `run_graph`. Cycles are charged to the call in flight (see `docs/inference_stack_benchmarks.md` for the rule and its boundary effects). Accuracy is the atalla-sim result against the BF16 PyTorch graph, tolerance atol/rtol as in atalla-inference `verify_model.py`.

### basic / default (36,940 cycles)

| # | Node | Kernel | Out shape | Cycles | Share | Issue | icache miss | Refill | Hazard stall | Array busy | Pkts issued (atalla-sim) | Dyn pkts (fsim) | Retired (fsim) | FLOPs (fsim) | SDMA bytes loaded (fsim) | Cosine | Max abs | Within tol | fsim == atalla-sim | Top functions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | matmul | matmul_kernel | 1x32 | 6,200 | 16.8% | 10.5% | 15.4% | 41.7% | 29.9% | 16.5% | 648 | 3,035 | 699 | 66,777 | 6,144 | 1.000000 | 0 | yes | yes | `matmul_kernel` 99.8%, `run_graph` 0.2% |
| 1 | add | add_kernel | 1x32 | 3,320 | 9.0% | 18.0% | 17.0% | 26.7% | 36.1% | 0.0% | 596 | 1,251 | 642 | 2,287 | 4,096 | 1.000000 | 0 | yes | yes | `add_kernel` 99.9%, `run_graph` 0.1% |
| 2 | relu | relu_kernel | 1x32 | 2,607 | 7.1% | 14.0% | 19.0% | 30.7% | 33.3% | 0.0% | 364 | 1,063 | 411 | 2,203 | 2,048 | 1.000000 | 0 | yes | yes | `relu_kernel` 99.8%, `run_graph` 0.1% |
| 3 | matmul_1 | matmul_kernel | 1x32 | 5,897 | 16.0% | 11.0% | 9.6% | 43.8% | 32.3% | 17.4% | 648 | 3,035 | 699 | 66,777 | 6,144 | 1.000000 | 0 | yes | yes | `matmul_kernel` 99.7%, `run_graph` 0.3% |
| 4 | add_1 | add_kernel | 1x32 | 3,059 | 8.3% | 19.5% | 8.4% | 29.2% | 40.5% | 0.0% | 596 | 1,251 | 642 | 2,287 | 4,096 | 1.000000 | 0 | yes | yes | `add_kernel` 99.9%, `run_graph` 0.1% |
| 5 | relu_1 | relu_kernel | 1x32 | 2,585 | 7.0% | 14.1% | 17.7% | 31.3% | 33.8% | 0.0% | 364 | 1,063 | 411 | 2,203 | 2,048 | 1.000000 | 0 | yes | yes | `relu_kernel` 99.9%, `run_graph` 0.1% |
| 6 | add_2 | add_kernel | 1x32 | 3,176 | 8.6% | 20.1% | 10.6% | 28.7% | 38.2% | 0.0% | 639 | 1,303 | 691 | 2,278 | 4,096 | 1.000000 | 0 | yes | yes | `add_kernel` 99.9%, `run_graph` 0.1% |
| 7 | matmul_2 | matmul_kernel | 1x32 | 5,926 | 16.0% | 10.9% | 10.3% | 43.5% | 32.0% | 17.3% | 648 | 3,035 | 699 | 66,777 | 6,144 | 1.000000 | 0 | yes | yes | `matmul_kernel` 99.8%, `run_graph` 0.2% |
| 8 | add_3 | add_kernel | 1x32 | 3,057 | 8.3% | 19.5% | 8.4% | 29.1% | 40.6% | 0.0% | 596 | 1,251 | 642 | 2,287 | 4,096 | 1.000000 | 0 | yes | yes | `add_kernel` 99.9%, `run_graph` 0.1% |
| - | (run_graph / main / boot glue) |  |  | 807 | 2.2% |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| - | (halt drain) |  |  | 306 | 0.8% |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

### alexnet_small / scale0.01 (4,772,253 cycles)

| # | Node | Kernel | Out shape | Cycles | Share | Issue | icache miss | Refill | Hazard stall | Array busy | Pkts issued (atalla-sim) | Dyn pkts (fsim) | Retired (fsim) | FLOPs (fsim) | SDMA bytes loaded (fsim) | Cosine | Max abs | Within tol | fsim == atalla-sim | Top functions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | conv2d | conv_kernel | 1x1x32x32 | 2,956,268 | 61.9% | 31.4% | 14.5% | 13.2% | 39.1% | 1.1% | 927,895 | 1,093,090 | 1,062,393 | 4,139,983 | 67,584 | 0.999996 | 0.007812 | yes | yes | `atalla_stage_row` 62.9%, `atalla_extract_row` 16.9% |
| 1 | relu | relu_kernel | 1x1x32x32 | 2,709 | 0.1% | 15.1% | 16.1% | 30.3% | 35.4% | 0.0% | 408 | 1,119 | 461 | 2,231 | 2,048 | 0.999996 | 0.007812 | yes | yes | `relu_kernel` 99.8%, `run_graph` 0.1% |
| 2 | pool | maxpool_kernel | 1x1x16x16 | 383,629 | 8.0% | 27.4% | 18.2% | 11.2% | 35.0% | 0.0% | 105,133 | 127,993 | 122,590 | 99,398 | 0 | 0.999996 | 0.007812 | yes | yes | `maxpool_kernel` 86.0%, `atalla_write_value` 13.8% |
| 3 | conv2d_1 | conv_kernel | 1x1x16x16 | 623,546 | 13.1% | 30.7% | 17.4% | 13.7% | 36.0% | 1.3% | 191,551 | 224,948 | 220,681 | 994,487 | 16,896 | 0.999993 | 0.003906 | yes | yes | `atalla_stage_row` 55.7%, `atalla_extract_row` 20.0% |
| 4 | relu_1 | relu_kernel | 1x1x16x16 | 2,697 | 0.1% | 15.1% | 16.0% | 30.5% | 35.3% | 0.0% | 408 | 1,119 | 461 | 2,231 | 2,048 | 0.999994 | 0.003906 | yes | yes | `relu_kernel` 99.8%, `run_graph` 0.1% |
| 5 | pool_1 | maxpool_kernel | 1x1x8x8 | 95,629 | 2.0% | 27.1% | 18.8% | 11.0% | 34.8% | 0.0% | 25,896 | 31,636 | 30,281 | 24,744 | 0 | 0.999995 | 0.003906 | yes | yes | `maxpool_kernel` 86.0%, `atalla_write_value` 13.9% |
| 6 | conv2d_2 | conv_kernel | 1x3x8x8 | 185,125 | 3.9% | 30.6% | 15.0% | 13.7% | 37.2% | 1.1% | 56,607 | 68,322 | 65,397 | 263,403 | 4,224 | 0.999987 | 0.003906 | yes | yes | `atalla_stage_row` 46.4%, `conv_kernel` 21.3% |
| 7 | relu_2 | relu_kernel | 1x3x8x8 | 6,694 | 0.1% | 14.7% | 6.8% | 35.9% | 39.2% | 0.0% | 984 | 3,069 | 1,111 | 6,555 | 6,144 | 0.999987 | 0.003906 | yes | yes | `relu_kernel` 99.7%, `run_graph` 0.2% |
| 8 | conv2d_3 | conv_kernel | 1x2x8x8 | 196,421 | 4.1% | 31.0% | 14.3% | 13.2% | 38.9% | 1.0% | 60,839 | 72,616 | 69,829 | 264,563 | 4,224 | 0.999994 | 0.001953 | yes | yes | `atalla_stage_row` 56.8%, `atalla_extract_row` 16.4% |
| 9 | relu_3 | relu_kernel | 1x2x8x8 | 4,704 | 0.1% | 14.8% | 9.9% | 34.3% | 37.8% | 0.0% | 696 | 2,094 | 786 | 4,393 | 4,096 | 0.999837 | 0.001343 | yes | yes | `relu_kernel` 99.6%, `run_graph` 0.3% |
| 10 | conv2d_4 | conv_kernel | 1x2x8x8 | 183,460 | 3.8% | 30.8% | 15.3% | 13.4% | 37.7% | 1.1% | 56,483 | 67,390 | 64,989 | 260,207 | 4,224 | 0.999999 | 0.0009766 | yes | yes | `atalla_stage_row` 53.7%, `atalla_extract_row` 17.6% |
| 11 | relu_4 | relu_kernel | 1x2x8x8 | 4,713 | 0.1% | 14.8% | 9.7% | 34.2% | 38.1% | 0.0% | 696 | 2,094 | 786 | 4,393 | 4,096 | 0.999999 | 0.0009766 | yes | yes | `relu_kernel` 99.6%, `run_graph` 0.3% |
| 12 | pool_2 | maxpool_kernel | 1x2x4x4 | 48,724 | 1.0% | 26.8% | 19.2% | 11.0% | 34.9% | 0.0% | 13,048 | 15,944 | 15,259 | 12,437 | 0 | 0.999999 | 0.0009766 | yes | yes | `maxpool_kernel` 86.3%, `atalla_write_value` 13.6% |
| 13 | flatten | flatten_kernel | 1x32 | 10,009 | 0.2% | 30.0% | 5.3% | 9.7% | 47.2% | 0.0% | 3,000 | 3,822 | 3,609 | 4,558 | 0 | 0.999999 | 0.0009766 | yes | yes | `flatten_kernel` 72.7%, `atalla_write_value` 27.2% |
| 14 | matmul | matmul_kernel | 1x40 | 11,162 | 0.2% | 10.7% | 8.6% | 46.3% | 31.7% | 18.3% | 1,195 | 5,957 | 1,284 | 133,506 | 12,288 | 0.999996 | 0.0009766 | yes | yes | `matmul_kernel` 100.0%, `run_graph` 0.0% |
| 15 | add | add_kernel | 1x40 | 6,009 | 0.1% | 18.2% | 9.7% | 28.4% | 41.3% | 0.0% | 1,092 | 2,387 | 1,174 | 4,524 | 8,192 | 0.999998 | 0.0009766 | yes | yes | `add_kernel` 99.9%, `run_graph` 0.0% |
| 16 | relu_5 | relu_kernel | 1x40 | 4,592 | 0.1% | 14.2% | 10.8% | 34.6% | 37.2% | 0.0% | 652 | 2,038 | 736 | 4,365 | 4,096 | 0.999996 | 0.0009766 | yes | yes | `relu_kernel` 99.9%, `run_graph` 0.1% |
| 17 | matmul_1 | matmul_kernel | 1x40 | 19,641 | 0.4% | 11.4% | 4.0% | 52.5% | 29.1% | 20.9% | 2,231 | 11,739 | 2,388 | 266,928 | 20,480 | 0.999994 | 0.0004883 | yes | yes | `matmul_kernel` 100.0%, `run_graph` 0.0% |
| 18 | add_1 | add_kernel | 1x40 | 6,007 | 0.1% | 18.2% | 9.7% | 28.4% | 41.3% | 0.0% | 1,092 | 2,387 | 1,174 | 4,524 | 8,192 | 0.999997 | 0.0009766 | yes | yes | `add_kernel` 99.9%, `run_graph` 0.0% |
| 19 | relu_6 | relu_kernel | 1x40 | 4,512 | 0.1% | 14.5% | 8.7% | 35.5% | 38.1% | 0.0% | 652 | 2,038 | 736 | 4,365 | 4,096 | 0.999998 | 0.0009766 | yes | yes | `relu_kernel` 99.8%, `run_graph` 0.2% |
| 20 | matmul_2 | matmul_kernel | 1x10 | 10,333 | 0.2% | 11.3% | 7.5% | 49.8% | 28.2% | 19.8% | 1,166 | 5,926 | 1,251 | 133,488 | 10,240 | 0.999994 | 0.0004883 | yes | yes | `matmul_kernel` 100.0%, `run_graph` 0.0% |
| 21 | add_2 | add_kernel | 1x10 | 3,300 | 0.1% | 18.1% | 17.6% | 26.2% | 35.9% | 0.0% | 596 | 1,251 | 642 | 2,287 | 4,096 | 0.999999 | 0.0004883 | yes | yes | `add_kernel` 99.9%, `run_graph` 0.1% |
| - | (run_graph / main / boot glue) |  |  | 2,057 | 0.0% |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| - | (halt drain) |  |  | 312 | 0.0% |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

### alexnet_small_checkpoint / shapes-low-tri_wide (7,639,820 cycles)

| # | Node | Kernel | Out shape | Cycles | Share | Issue | icache miss | Refill | Hazard stall | Array busy | Pkts issued (atalla-sim) | Dyn pkts (fsim) | Retired (fsim) | FLOPs (fsim) | SDMA bytes loaded (fsim) | Cosine | Max abs | Within tol | fsim == atalla-sim | Top functions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | conv2d | conv_kernel | 1x2x32x32 | 3,184,098 | 41.7% | 31.4% | 13.3% | 13.2% | 39.6% | 1.0% | 999,575 | 1,191,394 | 1,146,361 | 4,260,815 | 67,584 | 0.999998 | 0.007812 | yes | yes | `atalla_stage_row` 58.4%, `atalla_extract_row` 16.1% |
| 1 | relu | relu_kernel | 1x2x32x32 | 4,751 | 0.1% | 14.6% | 9.2% | 33.9% | 39.0% | 0.0% | 696 | 2,094 | 786 | 4,393 | 4,096 | 0.999998 | 0.007812 | yes | yes | `relu_kernel` 99.9%, `run_graph` 0.1% |
| 2 | pool | maxpool_kernel | 1x2x16x16 | 762,796 | 10.0% | 27.4% | 18.2% | 11.2% | 35.0% | 0.0% | 208,665 | 254,377 | 243,564 | 198,065 | 0 | 0.999997 | 0.007812 | yes | yes | `maxpool_kernel` 86.0%, `atalla_write_value` 13.9% |
| 3 | conv2d_1 | conv_kernel | 1x6x16x16 | 967,212 | 12.7% | 31.0% | 11.0% | 13.5% | 39.8% | 0.8% | 300,195 | 370,624 | 346,801 | 1,164,571 | 16,896 | 0.999995 | 0.007812 | yes | yes | `atalla_stage_row` 41.6%, `conv_kernel` 25.5% |
| 4 | relu_1 | relu_kernel | 1x6x16x16 | 12,682 | 0.2% | 14.6% | 3.4% | 37.6% | 40.9% | 0.0% | 1,848 | 5,994 | 2,086 | 13,041 | 12,288 | 0.999992 | 0.003906 | yes | yes | `relu_kernel` 100.0%, `run_graph` 0.0% |
| 5 | pool_1 | maxpool_kernel | 1x6x8x8 | 577,611 | 7.6% | 27.4% | 18.0% | 11.2% | 35.2% | 0.0% | 157,984 | 192,384 | 184,219 | 149,303 | 0 | 0.999992 | 0.003906 | yes | yes | `maxpool_kernel` 86.1%, `atalla_write_value` 13.8% |
| 6 | conv2d_2 | conv_kernel | 1x12x8x8 | 463,701 | 6.1% | 32.1% | 6.2% | 13.4% | 43.5% | 0.9% | 148,639 | 185,082 | 172,537 | 580,175 | 8,320 | 0.999992 | 0.007812 | yes | yes | `atalla_stage_row` 48.4%, `conv_kernel` 24.4% |
| 7 | relu_2 | relu_kernel | 1x12x8x8 | 24,705 | 0.3% | 14.5% | 1.8% | 38.5% | 41.7% | 0.0% | 3,576 | 11,844 | 4,036 | 26,013 | 24,576 | 0.999992 | 0.007812 | yes | yes | `relu_kernel` 99.9%, `run_graph` 0.1% |
| 8 | conv2d_3 | conv_kernel | 1x8x8x8 | 649,529 | 8.5% | 33.4% | 4.5% | 13.5% | 45.6% | 1.3% | 216,719 | 262,636 | 252,001 | 1,030,151 | 16,512 | 0.999986 | 0.03125 | yes | yes | `atalla_stage_row` 69.2%, `conv_kernel` 13.0% |
| 9 | relu_3 | relu_kernel | 1x8x8x8 | 16,725 | 0.2% | 14.5% | 2.6% | 38.0% | 41.4% | 0.0% | 2,424 | 7,944 | 2,736 | 17,365 | 16,384 | 0.999985 | 0.03125 | yes | yes | `relu_kernel` 99.9%, `run_graph` 0.1% |
| 10 | conv2d_4 | conv_kernel | 1x8x8x8 | 514,966 | 6.7% | 32.9% | 5.6% | 13.5% | 44.5% | 1.2% | 169,363 | 206,384 | 196,933 | 785,703 | 12,416 | 0.999957 | 0.03125 | NO | yes | `atalla_stage_row` 63.0%, `conv_kernel` 16.1% |
| 11 | relu_4 | relu_kernel | 1x8x8x8 | 16,733 | 0.2% | 14.5% | 2.7% | 38.0% | 41.4% | 0.0% | 2,424 | 7,944 | 2,736 | 17,365 | 16,384 | 0.999948 | 0.01782 | NO | yes | `relu_kernel` 99.9%, `run_graph` 0.1% |
| 12 | pool_2 | maxpool_kernel | 1x8x4x4 | 196,199 | 2.6% | 27.3% | 17.9% | 11.2% | 35.6% | 0.0% | 53,483 | 65,043 | 62,282 | 50,197 | 0 | 0.999941 | 0.01782 | NO | yes | `maxpool_kernel` 86.4%, `atalla_write_value` 13.5% |
| 13 | flatten | flatten_kernel | 1x128 | 38,142 | 0.5% | 30.9% | 1.4% | 9.9% | 49.8% | 0.0% | 11,772 | 15,018 | 14,169 | 18,106 | 0 | 0.999941 | 0.01782 | NO | yes | `flatten_kernel` 71.5%, `atalla_write_value` 28.5% |
| 14 | matmul | matmul_kernel | 1x128 | 72,770 | 1.0% | 11.7% | 1.3% | 56.6% | 27.3% | 22.5% | 8,505 | 46,493 | 9,078 | 1,067,496 | 73,728 | 0.999954 | 0.01953 | yes | yes | `matmul_kernel` 100.0%, `run_graph` 0.0% |
| 15 | add | add_kernel | 1x128 | 11,398 | 0.1% | 18.3% | 5.2% | 29.7% | 44.3% | 0.0% | 2,084 | 4,659 | 2,238 | 8,998 | 16,384 | 0.999961 | 0.02344 | NO | yes | `add_kernel` 100.0%, `run_graph` 0.0% |
| 16 | relu_5 | relu_kernel | 1x128 | 8,605 | 0.1% | 14.3% | 5.7% | 36.8% | 39.8% | 0.0% | 1,228 | 3,988 | 1,386 | 8,689 | 8,192 | 0.999954 | 0.02344 | NO | yes | `relu_kernel` 99.9%, `run_graph` 0.0% |
| 17 | matmul_1 | matmul_kernel | 1x128 | 72,650 | 1.0% | 11.7% | 1.1% | 56.7% | 27.4% | 22.6% | 8,505 | 46,493 | 9,078 | 1,067,496 | 73,728 | 0.999976 | 0.03906 | NO | yes | `matmul_kernel` 100.0%, `run_graph` 0.0% |
| 18 | add_1 | add_kernel | 1x128 | 11,440 | 0.1% | 18.2% | 5.1% | 29.6% | 44.6% | 0.0% | 2,084 | 4,659 | 2,238 | 8,998 | 16,384 | 0.999976 | 0.03906 | NO | yes | `add_kernel` 100.0%, `run_graph` 0.0% |
| 19 | relu_6 | relu_kernel | 1x128 | 8,493 | 0.1% | 14.5% | 4.5% | 37.5% | 40.1% | 0.0% | 1,228 | 3,988 | 1,386 | 8,689 | 8,192 | 0.999973 | 0.03906 | yes | yes | `relu_kernel` 100.0%, `run_graph` 0.0% |
| 20 | matmul_2 | matmul_kernel | 1x4 | 18,929 | 0.2% | 11.6% | 4.1% | 54.4% | 26.7% | 21.6% | 2,202 | 11,708 | 2,355 | 266,910 | 18,432 | 0.999987 | 0.09375 | yes | yes | `matmul_kernel` 100.0%, `run_graph` 0.0% |
| 21 | add_2 | add_kernel | 1x4 | 3,304 | 0.0% | 18.0% | 17.6% | 26.2% | 35.9% | 0.0% | 596 | 1,251 | 642 | 2,287 | 4,096 | 0.999991 | 0.09375 | yes | yes | `add_kernel` 99.9%, `run_graph` 0.1% |
| - | (run_graph / main / boot glue) |  |  | 2,070 | 0.0% |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| - | (halt drain) |  |  | 311 | 0.0% |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

`inference.json` (cycle-accurate): class `triangle`, confidence 0.9900, logits [-2.875, -1.3125, -2.015625, 3.8125], packets n/a, cycles 7,639,820.

`inference.json` (functional): class `triangle`, confidence 0.9900, logits [-2.875, -1.3125, -2.015625, 3.8125], packets 2,902,293, cycles n/a.

## Legacy per-node atalla-models vs atalla-inference ELF: alexnet_small @ scale 0.01

Legacy: `alexnet_small__scale0.01-chained__20261104-1458` (atalla-models `2eddc4ff8a`, compiler `351b5fabf7`, functional sim `f159f0db15`; one standalone program per FX node, host Python between nodes). ELF: `alexnet_small__scale0.01__20261129-1634` (compiler `4830deaacb`, functional sim `d3bff9db33`, one linked program). Same model class, seed 42, same node names. Why the columns differ is explained in `docs/inference_stack_benchmarks.md`, section 7.

| Metric (functional sim unless noted) | Legacy per-node (atalla-models) | atalla-inference ELF | ELF / legacy |
|---|---|---|---|
| Final cosine vs PyTorch | 0.999999 | 0.999999 |  |
| Max abs error, final output | 0.000488281 | 0.000488281 | 1.00x |
| Static packets | 3,720 | 2,700 | 0.73x |
| Static slot fill | 0.29422 | 0.221574 | 0.75x |
| Dynamic packets | 101,215 | 1,749,271 | 17.28x |
| Dynamic packets excluding all-NOP packets | not recorded | 1,452,612 |  |
| Retired instructions | 119,805 | 1,668,408 | 13.93x |
| Dynamic slot fill | 0.295917 | 0.238443 | 0.81x |
| SDMA bytes loaded | 97,652 | 187,264 | 1.92x |
| SDMA bytes written | 9,276 | 51,328 | 5.53x |
| FLOPs | 3,124,918 | 6,637,712 | 2.12x |
| FLOPs matmul | 3,031,040 | 3,538,944 | 1.17x |
| FLOPs vector | 55,616 | 2,022,112 | 36.36x |
| FLOPs scalar | 38,262 | 1,076,656 | 28.14x |
| Arithmetic intensity (FLOP/B) | 29.2245 | 27.8203 | 0.95x |
| Retired: branch_control | 10,481 | 283,199 | 27.02x |
| Retired: sdma | 301 | 2,271 | 7.54x |
| Retired: scalar_mem | 40,882 | 154,164 | 3.77x |
| Retired: scalar_alu | 38,951 | 1,086,635 | 27.90x |
| Retired: vector_mem | 22,479 | 16,969 | 0.75x |
| Retired: vector_alu | 1,738 | 63,191 | 36.36x |
| Retired: gemm_systolic | 3,208 | 3,456 | 1.08x |
| Retired: move_convert | 1,765 | 58,523 | 33.16x |
| Layers run on the simulator | 21 | 22 |  |
| Passthrough nodes (host PyTorch) | 4 | 0 |  |
| Cycles | n/a | 4,772,253 |  |

Per layer (matched by FX node name):

| Node | Op | Legacy dyn pkts | ELF dyn pkts | ELF non-NOP pkts | non-NOP / legacy | Legacy retired | ELF retired | ELF / legacy | Legacy bytes loaded | ELF bytes loaded | Legacy FLOPs (analytic) | ELF FLOPs (counted) | ELF cycles (atalla-sim) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| conv2d | conv | 62,927 | 1,093,090 | 927,895 | 14.75x | 74,592 | 1,062,393 | 14.24x | 61,120 | 67,584 | 2,153,704 | 4,139,983 | 2,956,268 |
| relu | relu | 1,192 | 1,119 | 408 | 0.34x | 1,403 | 461 | 0.33x | 2,048 | 2,048 | 3,582 | 2,231 | 2,709 |
| pool | maxpool | 811 | 127,993 | 105,133 | 129.63x | 1,006 | 122,590 | 121.86x | 2,048 | 0 | 1,441 | 99,398 | 383,629 |
| conv2d_1 | conv | 15,791 | 224,948 | 191,551 | 12.13x | 18,720 | 220,681 | 11.79x | 5,776 | 16,896 | 538,456 | 994,487 | 623,546 |
| relu_1 | relu | 352 | 1,119 | 408 | 1.16x | 419 | 461 | 1.10x | 512 | 2,048 | 942 | 2,231 | 2,697 |
| pool_1 | maxpool | 443 | 31,636 | 25,896 | 58.46x | 550 | 30,281 | 55.06x | 512 | 0 | 753 | 24,744 | 95,629 |
| conv2d_2 | conv | 3,960 | 68,322 | 56,607 | 14.29x | 4,701 | 65,397 | 13.91x | 1,772 | 4,224 | 134,633 | 263,403 | 185,125 |
| relu_2 | relu | 282 | 3,069 | 984 | 3.49x | 337 | 1,111 | 3.30x | 384 | 6,144 | 722 | 6,555 | 6,694 |
| conv2d_3 | conv | 3,984 | 72,616 | 60,839 | 15.27x | 4,727 | 69,829 | 14.77x | 4,056 | 4,224 | 134,639 | 264,563 | 196,421 |
| relu_3 | relu | 212 | 2,094 | 696 | 3.28x | 255 | 786 | 3.08x | 256 | 4,096 | 502 | 4,393 | 4,704 |
| conv2d_4 | conv | 3,984 | 67,390 | 56,483 | 14.18x | 4,727 | 64,989 | 13.75x | 2,832 | 4,224 | 134,639 | 260,207 | 183,460 |
| relu_4 | relu | 212 | 2,094 | 696 | 3.28x | 255 | 786 | 3.08x | 256 | 4,096 | 502 | 4,393 | 4,713 |
| pool_2 | maxpool | 472 | 15,944 | 13,048 | 27.64x | 581 | 15,259 | 26.26x | 256 | 0 | 760 | 12,437 | 48,724 |
| matmul | matmul | 1,391 | 5,957 | 1,195 | 0.86x | 1,578 | 1,284 | 0.81x | 4,480 | 12,288 | 4,630 | 133,506 | 11,162 |
| add | add | 125 | 2,387 | 1,092 | 8.74x | 163 | 1,174 | 7.20x | 256 | 8,192 | 183 | 4,524 | 6,009 |
| relu_5 | relu | 142 | 2,038 | 652 | 4.59x | 173 | 736 | 4.25x | 128 | 4,096 | 282 | 4,365 | 4,592 |
| matmul_1 | matmul | 2,663 | 11,739 | 2,231 | 0.84x | 3,020 | 2,388 | 0.79x | 8,960 | 20,480 | 9,216 | 266,928 | 19,641 |
| add_1 | add | 125 | 2,387 | 1,092 | 8.74x | 163 | 1,174 | 7.20x | 256 | 8,192 | 183 | 4,524 | 6,007 |
| relu_6 | relu | 142 | 2,038 | 652 | 4.59x | 173 | 736 | 4.25x | 128 | 4,096 | 282 | 4,365 | 4,512 |
| matmul_2 | matmul | 1,906 | 5,926 | 1,166 | 0.61x | 2,137 | 1,251 | 0.59x | 1,576 | 10,240 | 4,761 | 133,488 | 10,333 |
| add_2 | add | 99 | 1,251 | 596 | 6.02x | 125 | 642 | 5.14x | 40 | 4,096 | 106 | 2,287 | 3,300 |
| flatten | flatten | passthrough (host) | 3,822 | 3,000 |  | n/a | 3,609 |  | n/a | 0 | n/a | 4,558 | 10,009 |

## Runs

- `basic__default__20261129-1634`: `/Users/robertzhang/.pyenv/versions/3.11.6/bin/python bench/inference/run_inference_benchmark.py --stack-root /Users/robertzhang/Documents/GitHub/aihw/sem-close/ingest-work/stack --model basic --out-root docs/baselines-inference-2026-11-29 --work-root /Users/robertzhang/Documents/GitHub/aihw/sem-close/ingest-work/work --python /Users/robertzhang/.pyenv/versions/3.11.6/bin/python` (rc=0, 29.271 s wall; atalla-sim 18.4 s, functional 0.902 s)
- `alexnet_small__scale0.01__20261129-1634`: `/Users/robertzhang/.pyenv/versions/3.11.6/bin/python bench/inference/run_inference_benchmark.py --stack-root /Users/robertzhang/Documents/GitHub/aihw/sem-close/ingest-work/stack --model alexnet_small --scale 0.01 --out-root docs/baselines-inference-2026-11-29 --work-root /Users/robertzhang/Documents/GitHub/aihw/sem-close/ingest-work/work --python /Users/robertzhang/.pyenv/versions/3.11.6/bin/python` (rc=0, 2515.728 s wall; atalla-sim 2403.529 s, functional 95.045 s)
- `alexnet_small_checkpoint__shapes-low-tri_wide__20261129-1634`: `/Users/robertzhang/.pyenv/versions/3.11.6/bin/python bench/inference/run_inference_benchmark.py --stack-root /Users/robertzhang/Documents/GitHub/aihw/sem-close/ingest-work/stack --weights weights/shapes-low.pt --image tests/tri_wide.jpg --tag shapes-low-tri_wide --out-root docs/baselines-inference-2026-11-29 --work-root /Users/robertzhang/Documents/GitHub/aihw/sem-close/ingest-work/work --python /Users/robertzhang/.pyenv/versions/3.11.6/bin/python` (rc=0, 16940.451 s wall; atalla-sim 3362.403 s, functional 41.815 s)
