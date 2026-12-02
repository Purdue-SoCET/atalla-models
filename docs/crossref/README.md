# Cross-reference bundle: simulator numbers to compare with RTL

Measured 2026-11-29 for the question "do we have numbers to cross reference against the sim?". Everything here was run locally; nothing was run on RTL.

## Toolchain

| | commit | note |
|---|---|---|
| atalla-sim | master a7f2209 (1.4.0) | cycle simulator; numpy fallback (no `make native` on Apple Silicon), no Ramulator |
| compiler `aihw-ppci-compiler` | 4830deaa (`atalla-arch`, atalla-sim's pin) | tip a9f5d529 gives byte-identical images for all 12 kernels (`kernels_compiler_a9f5d529/index.json`) |
| functional sim | d3bff9d (`main`, atalla-sim's pin) | reference for values and packet counts |
| atalla-models pins (PR #6 worktree) | compiler 351b5fab, functional sim f159f0d | only used to emit the PR #6 schedules |

Two atalla-sim machines are reported. Both use a cold icache, fixed 6-cycle DRAM and 8-byte bursts.

- **default** (`atalla-0x01`): 16 KB icache, per-row scratchpad ordering. atalla-sim labels both as proposed, not in the RTL.
- **rtl_like** (`cycle_sim/rtl_like.toml`): 8 KB icache, per-pad scratchpad ordering. These are the two settings atalla-sim documents as the RTL's (`docs/known-differences.md`).

## What is comparable to RTL, and what is not

**Comparable, expected to match exactly for the same image**

- Final DRAM contents of each kernel (`kernels/<k>/dram_final.txt.gz`, sha256 in the table). atalla-sim and the functional sim agree on every register and DRAM halfword for all 12 kernels, and all 12 match the compiler harness's NumPy reference.
- Retired instruction count per kernel (the "instructions" column). atalla-sim's issued ops equal the functional sim's executed instructions in all 12.
- The image itself: `kernels/<k>/<k>.in.gz` is the program plus seeded DRAM. Check the image sha256 before comparing anything, because cycle counts belong to one image.

**Comparable as a model prediction, not expected to match exactly**

- atalla-sim cycles, **rtl_like** column. This is the closest configuration atalla-sim offers. It has not been validated against RTL apart from the transpose unit, which atalla-sim says was matched against a Questa trace. Known gaps that move cycles: DRAM is a fixed 6-cycle latency, atalla-sim has four scratchpads and 16 lanes, and it models intended behaviour where the RTL has bugs (atalla-sim `docs/known-differences.md`).
- For these 12 kernels default and rtl_like give the same cycles, so the icache size and scratchpad ordering do not matter at this program size.

**Not comparable to RTL**

- Any packet count from atalla-models made with the legacy packetizer: every harness baseline before `docs/baselines-2026-11-29-legal/`, PR #5 `runs/`, PR #6 `graph_schedule.in`. Those images are packetized by the functional sim's `schedule_program`, and atalla-sim rejects them for breaking the hardware's packet rules (see PR #6 below). Since 2026-11-29 the default packetizer is the compiler's and the emitted images are RTL-legal (`docs/packet_legality.md`); their packet counts are still instruction-level counts, not cycles.
- Functional-sim "packets executed" including all-nop packets (the first number in the packets column). Compare the non-nop count instead.
- The GEMM schedule study cycles (`docs/gemm_schedule_cycle_study.md` section 7). They are `-O0` kernels; use the deltas between schedules, not the absolute cycles.
- atalla-sim's `alexnet_small` ELF as an RTL workload, until someone confirms the pad count: its convolution kernels use scratchpads 2 and 3, and the functional sim d3bff9d refuses that ELF (`Unsupported scratchpad sid for vreg.ld: 2`).

**Open questions for the RTL team**

1. Which compiler commit and flags build the kernels you run? The numbers here are `atalla_cc --machine atalla -O 2 -p -S` on 4830deaa (identical on a9f5d529).
2. What DRAM latency does the testbench use? atalla-sim's 6 cycles is a parameter (`--dram-latency`).
3. Icache 8 KB or 16 KB, and which scratchpad ordering, in the RTL you ran?
4. Branch offset convention in your build (packet units, agreed 2026-11-22, or `imm * 5`)? These images use whatever compiler 4830deaa emits; this was not checked.

## Kernels (the compiler's `test_validation_kernels`)

One image per kernel, compiled once and run on both machines and on the functional sim. Per kernel: `kernels/<k>/<k>.s`, `<k>.in.gz`, `dram_final.txt.gz` (non-zero 32-bit words, `ADDR: WORD`), `result.json` (full hashes, cycle breakdown). Sources are in the compiler repo at `test_validation_kernels/<k>.c`; inputs come from `run_kernel_validation.py`.

| kernel | source sha256 | image sha256 | functional-sim packets (all / non-nop) | instructions | atalla-sim cycles, default | rtl_like | NumPy reference | final DRAM sha256 |
|---|---|---|---:|---:|---:|---:|---|---|
| add | `9e3626d60bb4` | `7159b5cccef3` | 130 / 58 | 63 | 619 | 619 | PASS | `62ea9e362401` |
| relu | `83812e19fac3` | `4402561cccab` | 152 / 54 | 59 | 643 | 643 | PASS | `29c2b3e1239b` |
| softmax | `51c95991cdcc` | `fcd8130940fc` | 105 / 34 | 38 | 647 | 647 | PASS | `427311ff9dce` |
| layernorm | `35a440c13fc1` | `fdd81415a74d` | 250 / 121 | 136 | 1,377 | 1,377 | PASS | `735cb13cc291` |
| maxpool | `ebdc731e3e2a` | `22c6fc773122` | 190 / 85 | 93 | 722 | 722 | PASS | `ea317e330824` |
| maxpool_2x2 | `3655aa5e7ec1` | `45c658638df4` | 473 / 192 | 220 | 1,356 | 1,356 | PASS | `c1f77c26a005` |
| conv_baseline | `c278424dbf29` | `bb3026f9463d` | 390 / 94 | 107 | 1,178 | 1,178 | PASS | `1b443c0f2c06` |
| conv_pipelined | `c6596328e6a9` | `2a1ac266221d` | 342 / 88 | 97 | 1,670 | 1,670 | PASS | `1b443c0f2c06` |
| conv_pipelined_unrolled | `64d6f4e7e50c` | `a5c717f7aa20` | 328 / 78 | 86 | 1,790 | 1,790 | PASS | `1b443c0f2c06` |
| gemm_tiled_baseline | `9211521f916e` | `28a433ddcd5b` | 3,267 / 767 | 828 | 5,299 | 5,299 | PASS | `21aba01adc89` |
| gemm_tiled_pipelined | `8bacc3d9a7c1` | `e43f258b66be` | 3,291 / 783 | 848 | 5,410 | 5,410 | PASS | `21aba01adc89` |
| gemm_tiled_pipelined_unrolled | `185dfd452919` | `31b97f706ed2` | 2,939 / 631 | 680 | 5,467 | 5,467 | PASS | `21aba01adc89` |
| gelu | | | | | not obtained | | | |

Hashes are the first 12 hex digits; full values are in `kernels/index.json`.

- No packet-rule violations and no `--check` dependency findings in any of the 12.
- The three conv variants end with the same DRAM, as do the three GEMM variants.
- The pipelined conv and GEMM variants take more cycles than their baselines here (1,670 and 1,790 vs 1,178; 5,410 and 5,467 vs 5,299) while issuing fewer or similar packets.
- **gelu** is not in `test_validation_kernels` on `atalla-arch`. The source on branch `atalla-arch-gelu-kernels` (bf254f31, copied to `extra_sources/gelu.c`) does not compile with 4830deaa: the parser rejects the `0.44715f` literal, and with the `f` suffixes removed instruction selection fails. It has no NumPy reference in the harness. Ask the RTL team which compiler built the gelu they ran.

Rebuild: `ATALLA_SIM_ROOT=<atalla-sim> <atalla-sim>/.venv/bin/python docs/crossref/build_kernels.py` (about 90 s).

## Whole models

Two different programs exist for each model. They compute the same graph (seed 42; atalla-sim's `basic` output equals PR #6's PyTorch reference bit for bit) but are not the same code, so their cycles are not interchangeable.

### atalla-sim's own builder (`atalla-sim models verify`, one linked ELF)

| model | cycles, default | cycles, rtl_like | packets issued | instructions | functional-sim packets (all / non-nop) | vs BF16 PyTorch | ELF sha256 |
|---|---:|---:|---:|---:|---:|---|---|
| basic | 36,515 | 37,378 | 5,225 | 5,665 | 16,413 / 5,225 | 9 of 9 nodes exact | `33e49e5fc7ae` |
| alexnet_small @0.01 | 4,436,782 | 4,520,805 | 1,455,686 | 1,671,494 | not runnable (pad 2) | 22 of 22 within atol 0.01 / rtol 0.03 | `2a479faa6d7a` |

- atalla-sim's docs quote about 41k and 5.2M cycles; this build measured 36,515 and 4,436,782. Its builds are not reproducible, so compare frozen ELFs (`output.elf.gz`), not rebuilds.
- `basic`, where the cycles go (default): refill after taken branches 35.7%, waiting on scratchpad DMA 23.6%, issuing 14.3%, icache fills 12.4%. DRAM channel busy 29.3%. Systolic array MAC utilisation 0.26%.
- `alexnet_small`, where the cycles go (default): issuing packets 32.8%, waiting on scalar ALU results 27.0%, refill after taken branches 14.3%, icache fills 7.5%, waiting on scalar loads 6.5%. It is scalar-bound: the systolic array is busy 1.2% of cycles (MAC utilisation 0.04%), the DRAM channel 7.0%, and 80% of DRAM bytes are instruction fetch (1,995,264 of 2,488,640). The hottest packets are in `atalla_stage_row`, the im2col row staging. The 8 KB icache costs 84,023 cycles (+1.9%): icache fill wait rises from 334,884 to 434,641 cycles.
- Final logits (`out_add_2.npy`) from atalla-sim's ELF equal the PR #6 functional-sim result bit for bit, and differ from BF16 PyTorch by at most 0.00048828125.
- Artifacts: `models/atalla_sim_builder/<model>/` (`graph_schedule.c`, `output.elf.gz`, `numerical_report.json`, `perf.default.json`, `perf.rtl_like.json`, final output tensor `out_*.npy`).

### atalla-models single program (PR #6, `run_graph.py --mode schedule`)

| step | basic | alexnet_small @0.01 |
|---|---|---|
| Emit + functional sim f159f0d (pinned pair) | PASS, 10 of 10 nodes exact; 173,770 packets, 209,021 instructions | emitted and ran; verify FAIL on `relu_3` only (rel_l2 0.0200424 vs limit 0.02); 2,976,251 packets, 3,506,587 instructions |
| `graph_schedule.in` as emitted, on atalla-sim | **hangs** at cycle 57,344: a packet holds `lui.s, addi.s, lui.s`, which breaks "EX1 takes one instruction a packet" | not run (same packetizer) |
| Recompiled with atalla-sim's compiler, `-O0 -p`, weight loops as generated | runs, 1,359,971 cycles, **wrong values** (matmul cosine 0.21): weight columns reversed | not run |
| Same, weight loops rewritten last-to-first | **1,359,020 cycles (default), 1,360,892 (rtl_like); 10 of 10 nodes exact** | assembler rejects `muli.s x9, x9, 2048` (maxpool `ch * 2048`; immediate does not fit 12 signed bits) |
| Same, plus `ch * 2048` rewritten as `ch << 11` | not needed | **30,578,230 cycles (default machine)**; halted with rc 0 after 19,430 s of wall time on a loaded machine (the run finished after the rest of this bundle was written; added 2026-11-29 on `close/fa26-wrapup`). 20 of 21 nodes within the strict limits, `relu_3` at rel_l2 0.0200424 as on the functional sim; final logits bit-identical to the functional-sim result of the same schedule. The earlier 23M extrapolation from basic's ratio was 25% low |
| Recompiled at atalla-sim's `-O 2 -p` | no halt after 5,000,000 cycles | not run |

What this shows:

- **PR #6's image is not runnable on atalla-sim as emitted.** It needs the compiler's packetizer (`atalla_cc -p`) instead of the functional sim's `schedule_program`, the `lw.vi` order change, and for AlexNet a fix to the maxpool kernel's out-of-range immediate. The functional sim accepts the immediate unwrapped; a 12-bit encoding cannot hold it. In this schedule it occurs once, in a loop that only runs `ch = 0`, so the functional-sim result is unaffected here.
- **The same `basic` model costs 37x more cycles as a PR #6 single program than as atalla-sim's ELF** (1,359,020 vs 36,515). The profile says why: the glue between kernels copies tensors one element at a time. `schedule_copy_bf16` issues a one-element `scpad.ld` and `scpad.st` per element (4,544 each), and the index arithmetic compiles to `divi.s` / `modi.s` per element. The divider (EX2) is busy 54% of the run; the systolic array is busy for 96 cycles in total.
- **For `alexnet_small` @0.01 the gap is 6.9x** (30,578,230 cycles against 4,436,782 for atalla-sim's ELF, different programs for the same graph, PR #6 at `-O0`). Where the cycles go: waiting on scalar multiply/divide results 32.6%, EX2 (divider) stalls 18.2%, scalar-load hazards 16.2%, refill after taken branches 15.3%, issuing packets 9.6%.
- The instruction counts show the same gap: 204,858 instructions issued for the PR #6 program against 5,665 for atalla-sim's ELF (36x). The two programs also do different array work: atalla-sim pads each GEMM to a 32-row tile (96 `gemm` ops), PR #6 runs the single row (3 `gemm` ops).
- Both pipelines see the same numerical behaviour on AlexNet: `relu_3` has cosine 0.999837 and max abs error 0.00134 in atalla-sim's own verify as well. It passes atalla-sim's atol/rtol test and fails PR #6's rel_l2 limit by 0.00004.

Artifacts: `models/atalla_models_pr6/<model>/` (`graph_schedule.c`, `dram.bin.gz`, `schedule.json`, `schedule_outputs.npz` with PyTorch references, functional-sim `graph_schedule_perf.out`, and one folder per atalla-sim attempt with `summary.json`, `perf.json`, `run.log`).

Rerun: `ATALLA_SIM_ROOT=<atalla-sim> <atalla-sim>/.venv/bin/python cycle_sim/run_schedule.py <schedule dir> <out dir> --opt O0 --lwvi-last-first [--fix-imm12] [--config cycle_sim/rtl_like.toml]`.

## Single-GEMM schedule programs

Six programs (32x32x128 and 128x32x32 under baseline / double_buffer / weight_stationary), `-O0`, in `cycle_runs/sim_a7f2209/programs/`; results and caveats in `docs/gemm_schedule_cycle_study.md` section 7. Headline on the rtl_like machine: weight_stationary 29,968 vs 41,517 cycles on 128x32x32 (−27.8%); double_buffer 36,993 vs 41,514 on 32x32x128 (−10.9%). Outputs match NumPy directly, with no column flip.
