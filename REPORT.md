# Four-scratchpad (four_sp) GEMM schedule: report

Worktree `poster-exp/four-scratchpad`, branch `exp/four-scratchpad`, commit `a882b99` (on top of `d7ebe0d`). Compiler `351b5fab` (pin, not modified). Seed 42 everywhere. Every number is read from a file in this worktree.

**The functional sim has no timing model.** It finishes every DMA instantly. Packet counts, byte counts and the "prefetch window" count retired work, not cycles. This experiment cannot show a speedup. It shows three things:
- the 4-pad schedule is correct;
- it moves the same bytes as `double_buffer`;
- each DMA gets much more independent work to overlap with.

Whether that hides latency needs atalla-sim or RTL.

## 1. The schedule
The schedule is `_gemm_c_four_sp` in `atalla-graph/kernels/gemm.py` (line 350), selected with `ATALLA_GEMM_SCHEDULE=four_sp`.
- **Pads:** SP0 holds the C tile for the whole K sweep, SP1 holds W, SP2 holds A. SP3 is unused because the compiler uses sid 3 for vector spills.
- **Prefetch:** the next W tile (in global (mi, ni, ki) order) is DMA'd right after `push_weights`, before the 32 `gemm` rows of the current step. The A tile is DMA'd before `push_weights`.
- **Otherwise unchanged:** loop order, arithmetic and DRAM traffic are the same as `double_buffer`.

## 2. Facts about 4-pad support
| Layer | Fact | Source |
|---|---|---|
| ISA, `vreg.ld`/`vreg.st` | `sid` is a 2-bit field at bits 36-37 of the 40-bit VMem token (`bit_range(36, 38)`), so sid 0-3 can be encoded | `aihw-ppci-compiler/ppci/arch/atalla/tokens.py:85` |
| ISA, `scpad.ld`/`scpad.st` | The SDMA token has no sid field (`opcode, rs1_rd1, rs2, rs3`). The pad is bits [31:30] of the rs3 register value; [29:25] is rows and [24:20] is cols | `tokens.py:86-92`; the sim decodes it as `metadata >> 30 & 0x3` |
| Intrinsic `vector_load`/`vector_store` | `sid` must be a compile-time constant (`ensure_constant(arg4, "sid")`). Instruction selection accepts `range(0, 4)` | `ppci/lang/atalla_c/semantics.py:1046-1053`; `ppci/arch/atalla/vector_instructions.py:654` and `:698` |
| Intrinsic `scpad_load`/`scpad_store` | Three integer operands with no constant check. The pad comes from the control word, so sid 0-3 can be expressed | `semantics.py:1028-1044`; `pattern_scpadld` / `pattern_scpadst` |
| Compiler spills | Spills use `VregLd(..., 31, 3)`, i.e. sid 3 | `vector_instructions.py:340` |
| Stock functional_sim `f159f0d` | Only SP0 and SP1 exist. `vreg.ld`/`vreg.st` with sid 2 raise "Unsupported scratchpad sid". sid 3 works only inside the spill band and raises anywhere else. `scpad.ld`/`scpad.st` with sid 2 or 3 fall through an `if sid == 0 / elif sid == 1` chain that has no `else`, so they are silently dropped | stock `src/functional_sim.py` lines 367-375, 397, 425-433, 455, 481/517, 564/583 |
| Stock sim running four_sp (measured) | 64x64x64 exits with rc 1 and `ValueError: Unsupported scratchpad sid for vreg.ld: 2` | `runs/oldsim_check/stock_f159f0d/{rc,stderr}.txt` |
| atalla-sim (`72362a1`) | "one 2 MB scratchpad split into four 0.5 MB pads". Each pad has its own banks, frontend and DRAM backend, and is paired 1:1 with one of four VLSUs (`NUM_SCPADS = 4`). All pads share one DRAM channel. `SPAD_NUM_PADS = 4` | `atalla-sim/docs/architecture/scratchpad-pads.md`; `src/atalla/sysarr_tpu_system.py:415` |
| RTL caveat | According to atalla-sim's notes, `v_wb_arbiter.sv` arbitrates only VLSU write-backs 0 and 1, so a `vreg.ld` with sid 2 or 3 never writes its register. atalla-sim writes back all four. Also, `SCPAD_SIZE_BYTES` is 1 MB per pad in RTL; the intended size is 0.5 MB | `atalla-sim/docs/scheduler-rtl-bugs.md` item 4 and the table near line 515 |

## 3. functional_sim change
The commits are on the local branch `four-scratchpad` inside the submodule, on top of the pin `f159f0d`, and are not pushed:
- `31e0697` adds scratchpads SP2/SP3 with the same geometry as SP0/SP1.
- `e28a737` adds trace-only fields (the dram address and packet index).

`git diff f159f0d e28a737` touches 2 files, +80/-15.

| File (line numbers as of e28a737) | Lines | Change |
|---|---|---|
| `src/components/scpad_ls.py` | 277-280, 334-337 | New `else` branch counting `bytes_loaded_sp{2,3}` and `bytes_stored_sp{2,3}`. The keys appear only on first use |
| `src/functional_sim.py` | 224 | `run(..., SP2=None, SP3=None)` as keyword-only parameters |
| | 272-282 | Creates SP2/SP3 with SP0's geometry, plus per-pad tile-id dicts |
| | 392-397, 450-455 | `vreg.ld`/`vreg.st`: sid 2 goes to SP2. sid 3 goes to SP3 unless the address is in the spill band, which is still checked first and is unchanged. The "outside spill band" raises are removed |
| | 574-590, 643-657 | `scpad.ld`/`scpad.st`: new sid 2/3 branch with the same `sdma_load`/`sdma_store` call. It does not reset the `lw.vi` column counter |
| | ~89-109, 321-323 | Hotpath trace only (when `FUNCTIONAL_SIM_HOTPATH_TRACE=1`): adds `pkt` and `dram` to trace events |

### SP0/SP1 behaviour is unchanged (bit-identical)
1. **Strict basic baseline rerun.** I reran it on the modified sim `e28a737` (`runs/basic__4sp-simcheck-strict-chained__20261117-0135`) and compared it with the committed `docs/baselines/basic__strict-chained__20261104-1458`, which ran on stock `f159f0d`.
   - Every `summary.json` field is equal except provenance, ids, timestamps and wall time.
   - `layers.csv` is byte-identical (10 layers).
   - strict_pass True; cosine 1.0; bytes loaded/written 7488/640; dyn packets 2941; sched packets 1593; retired 3423.
2. **The 8 committed schedule baselines.** I compared the matrix's baseline and double_buffer runs with `docs/baselines/<model>__sched-{baseline,double_buffer}__*`, which ran on stock `f159f0d`.
   - Fields compared: cosine, rel_l2, bytes loaded/written, SDMA, dyn/sched packets, retired, flops.
   - Result: no difference in any of the 8 pairs, and the per-layer data is identical in all 8 (`runs/compare_four_sp.json`).

## 4. Measured matrix
The runs are `runs/<model>__4sp-<sched>__*`, produced by `bench/run_four_sp_matrix.sh` (log in `runs/matrix.log`).
- All 12 runs have rc 0 and a summary.json.
- alexnet_small uses `--scale 0.01`.
- SDMA is `dyn_retired_sdma`, i.e. retired scpad.ld plus scpad.st.
- SP2 L is the sum of `bytes_loaded_sp2` over `out/*_perf.out`. It is already included in "bytes L".

| model | sched | cosine | bytes L | bytes W | SP2 L | SDMA | dyn pkts | sched pkts | retired |
|---|---|---|---|---|---|---|---|---|---|
| basic | baseline | 1.0 | 7488 | 640 | 0 | 34 | 2941 | 1593 | 3423 |
| basic | double_buffer | 1.0 | 7296 | 640 | 0 | 31 | 2722 | 1587 | 3192 |
| basic | four_sp | 1.0 | 7296 | 640 | 192 | 31 | 2740 | 1695 | 3210 |
| gpt2_attn | baseline | 0.999998627282549 | 78208 | 30720 | 0 | 307 | 25630 | 2785 | 32873 |
| gpt2_attn | double_buffer | 0.999998627282549 | 77824 | 30720 | 0 | 301 | 25192 | 2773 | 32411 |
| gpt2_attn | four_sp | 0.999998627282549 | 77824 | 30720 | 12288 | 301 | 25228 | 2989 | 32447 |
| gpt2_block | baseline | 0.9999956954992844 | 162688 | 61440 | 0 | 557 | 50553 | 3918 | 64589 |
| gpt2_block | double_buffer | 0.9999956954992844 | 155648 | 55296 | 0 | 537 | 49375 | 3902 | 63355 |
| gpt2_block | four_sp | 0.9999956954992844 | 155648 | 55296 | 28672 | 537 | 49477 | 4190 | 63457 |
| alexnet_small | baseline | 0.9999991719650552 | 97652 | 9276 | 0 | 301 | 101215 | 3720 | 119805 |
| alexnet_small | double_buffer | 0.9999991719650552 | 97120 | 9128 | 0 | 289 | 98421 | 3926 | 117227 |
| alexnet_small | four_sp | 0.9999991719650552 | 97120 | 9128 | 67328 | 289 | 98802 | 4214 | 117608 |

- **Accuracy.** four_sp's final cosine equals baseline's and double_buffer's for all 4 models. Per-layer (cos_sim, max_abs_error) is equal in every layer: 10/10, 15/15, 22/22 and 21/21.
- **Standalone GEMM.** `C_sha_u32` in `runs/prefetch_window.json` is equal across all 3 schedules at each of the 4 shapes, so C is bit-identical.
- **Tests.** pytest on `tests/kernels/test_gemm_schedule.py`: 4 passed.
- **Bytes.** four_sp moves exactly double_buffer's bytes and SDMA count; A traffic simply goes through SP2. Against baseline the savings are:
  - basic: 192 B loaded
  - gpt2_attn: 384 B loaded
  - gpt2_block: 7040 B loaded and 6144 B written
  - alexnet_small: 532 B loaded and 148 B written
- **Packets.** Compared with double_buffer, four_sp has:
  - more dynamic packets: +18, +36, +102, +381;
  - more static packets: +108, +216, +288, +288.

  It still has fewer dynamic packets than baseline in all 4 models. These are functional counts, not time.

## 5. What `runs/prefetch_window.json` measures
`bench/prefetch_window.py` runs the standalone GEMM kernel through the test's `_run_gemm_on_sim` with `FUNCTIONAL_SIM_HOTPATH_TRACE=1`.
- For each retired `scpad.ld`, it finds the first later `vreg.ld` from the same pad (the DMA's first consumer).
- It records the dynamic packets, `gemm.vv` and `lw.vi` retired in between.
- DMAs are grouped by tile role (A, W, C or zero row, read from the DRAM address against `regions.json`) and by pad. The kernel's first DMA is excluded.

The result is how much independent work an asynchronous DMA engine could overlap with each transfer.

Mean packets from a DMA to its first use (min in parentheses):

| shape | role | baseline | double_buffer | four_sp |
|---|---|---|---|---|
| 64x64x64 | W | 13 (13) @sp1 | 25.5 (25) @sp1 | 1024.7 (1001) @sp1, 32 gemm.vv between |
| 64x64x64 | A | 29 (29) @sp0 | 8 (8) @sp1 | 479.9 (450) @sp2 |
| 32x32x128 | W / A | 13 / 29 | 25.2 / 8 | 1001 / 472.5 |
| 32x128x32 | W / A | 13 / 29 | 26 / 8 | 1052 / 480 |
| 40x20x100 | W / A | 157 / 29 | 176.2 / 8 | 1044.5 (min 228) / 627.9 |

Whole 64x64x64 kernel, packets / bytes loaded:
- baseline: 12686 / 49664
- double_buffer: 11895 / 40960
- four_sp: 11964 / 40960

This measures opportunity only. Whether the window hides latency depends on DMA setup latency, DRAM bandwidth (one channel shared by all four pads in atalla-sim) and pad port contention. The functional sim models none of these.

## 6. What the functional sim can and cannot show
- **Can show:**
  - correctness (bit-identical C, equal per-layer accuracy);
  - exact DRAM bytes per pad;
  - SDMA op counts;
  - retired instruction and packet counts;
  - how much work retires between each DMA and its first use.
- **Cannot show:**
  - any timing: cycles, DMA latency, bandwidth, contention or stalls;
  - the prefetch benefit of four_sp, which is a timing effect.

The next step is to run these kernels on atalla-sim's 4-pad platform. Because of the RTL write-back caveat in section 2, the schedule as written targets atalla-sim or a fixed RTL.

## 7. Provenance
- **Sim commits:** the basic and gpt2_attn matrix runs used functional_sim `31e0697`; gpt2_block and alexnet_small used `e28a737`. The only difference is trace-only code.
- **Dirty flags:** gpt2_attn four_sp recorded the submodule as dirty. Some runs recorded the parent repo as dirty, from test and bench files that were not yet committed.
- **Stock-sim check:** used `poster-exp/base/functional_sim` (`f159f0d`) via `ATALLA_SIM_PATH`.
- **Not committed:** the run `out/` directories, excluded via `runs/.gitignore`.


## Caveats
- REPORT.md was not written: the Write tool refused it with "Subagents should return findings as text, not write report files". The full report text is in results_markdown below.
- The functional sim has no timing model: packet and byte counts and the prefetch window are retired work, not cycles. No speedup is shown.
- The ~1000-packet window counts packets of the standalone GEMM test kernel, not the harness model runs.
- The matrix runs used two sim commits: 31e0697 for basic and gpt2_attn, e28a737 for gpt2_block and alexnet_small. The only difference is trace-only code. The gpt2_attn four_sp run recorded the submodule as dirty.
- four_sp has more static packets (+108 to +288) and slightly more dynamic packets (+18 to +381) than double_buffer.
- Per atalla-sim's docs, the RTL write-back arbiter handles only VLSU 0 and 1, so a vreg.ld with sid 2 or 3 would not complete on RTL as documented. atalla-sim models all four pads.
- Run out/ directories (about 100 MB) are excluded from the commit via runs/.gitignore, the same as docs/baselines. The submodule commits exist only locally.

## Reproduce
```
export PATH="$HOME/.venvs/atalla/bin:$PATH"; cd /Users/robertzhang/Documents/GitHub/aihw/poster-exp/four-scratchpad; bash bench/run_four_sp_matrix.sh; python bench/prefetch_window.py; python bench/compare_four_sp.py runs/compare_four_sp.json; python bench/run_benchmark.py --model basic --tag 4sp-simcheck-strict-chained --seed 42 --extra-args="--strict-end" --out-root $PWD/runs --python $HOME/.venvs/atalla/bin/python; ATALLA_SIM_PATH=/Users/robertzhang/Documents/GitHub/aihw/poster-exp/base/functional_sim python tests/kernels/test_gemm_schedule.py --sim-child 64 64 64 four_sp runs/oldsim_check/A.npy runs/oldsim_check/W.npy runs/oldsim_check/stock_f159f0d; python -m pytest -q tests/kernels/test_gemm_schedule.py  (run one at a time)
```
