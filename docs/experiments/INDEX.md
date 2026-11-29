# Experiment index (fall 2026)

Written 2026-11-29. One row per experiment that was run on Robert's laptop in November and, until now, lived only in untracked files or local branches. Every number below is copied from the named report; nothing was re-run to write this index.

**All branches in this table are local only until pushed.** Push commands are at the bottom.

Two conditions apply to every row unless it says otherwise:

- Seed 42. Compiler `351b5fab`, functional_sim `f159f0d` (the pins on main).
- The functional simulator has no timing model. Packet, instruction, SDMA and byte counts are counts of retired work, not cycles and not speedups. Only the atalla-sim row reports cycles, and those are not RTL-validated.

## Experiments

| Experiment | Branch @ head | What was measured | Headline numbers (conditions) | Report |
|---|---|---|---|---|
| Cycle-accurate GEMM schedules | `exp/cycle-sim` @ `4f74797` (code/runs `a14102e`); re-landed as PR #5 `bench/gemm-schedule-cycle-study` @ `d10b8c8` | Cycles for 3 GEMM schedules at 2 shapes on atalla-sim 1.2.0 (master `51c7468`), cold and warm icache | 128x32x32: baseline 39,635, weight_stationary 28,763 cycles (-27.4%). 32x32x128: baseline 39,625, double_buffer 36,696 (-7.4%). Same ranking with warm icache. (Kernels compiled at -O0; fixed 6-cycle DRAM, no Ramulator; MAC utilisation 0.3-0.45%; `frontend:refill` about 44% of cycles.) Also found: -O2 miscompiles the kernel (output all zeros, 5,600 cycles). | `REPORT.md` on `exp/cycle-sim`; `docs/gemm_schedule_cycle_study.md` on PR #5 |
| Weight-stationary and auto GEMM schedules | `exp/weight-stationary` @ `0391b5a` (code `c4e59d0`, runs `d9035f2`); code is in PR #5 as `58cbeab` | 4 models x 4 schedules on the functional sim (16 runs); analytic traffic model; bit-identity tests | alexnet_small at `--scale 0.01`: dynamic packets 101,215 -> 60,596 (-40.1%) weight_stationary, 60,503 (-40.2%) auto; retired instructions -37.6%; bytes loaded -5.2% / -5.3%; static packets +4.5% / +4.9%. gpt2_block: double_buffer/auto bytes loaded -4.3%, written -10.0%. Final cosine identical across schedules in every model. Traffic model matches measured bytes and SDMA on all 100 GEMM layer-runs. `test_gemm_schedule.py`: 4 passed. | `REPORT.md` on `exp/weight-stationary` |
| Four-scratchpad (`four_sp`) GEMM schedule | `exp/four-scratchpad` @ `5f83fd4` (code/runs `a882b99`). **In no PR.** Needs functional_sim `e28a737` (local branch `four-scratchpad` in that worktree's submodule, on no remote) | 4 models x 3 schedules (12 runs) on a functional sim extended with SP2/SP3; packets retired between each DMA and its first use | Bytes and SDMA equal to double_buffer in all 4 models; final cosine equal to baseline in all 4. Mean packets from a W-tile DMA to its first use, standalone 64x64x64 GEMM: baseline 13, double_buffer 25.5, four_sp 1,024.7. Cost vs double_buffer: +18 to +381 dynamic packets, +108 to +288 static packets. (Opportunity only: no timing was measured. Stock sim `f159f0d` rejects sid 2. Per atalla-sim notes, RTL write-back arbiter handles only VLSU 0 and 1.) | `REPORT.md` on `exp/four-scratchpad` |
| Merge readiness (robert, inference-dev, linalg) | `exp/merge-readiness` @ `d4dae00` (logs `52b39a4`) | Test suites and 2 harness runs on the robert->main merge and on an inference-dev dry-run merge; conflict counts for atalla-linalg-kernels | robert->main (`e8b4ff5`): 16 graph + 24 kernel tests passed; basic and gpt2_block match committed baselines on every compared field. inference-dev dry run (`d16ee57`): 8 conflicting files, 68 graph tests passed / 3 failed (same 3 fail on pure inference-dev), 24 kernel tests passed, harness matches baselines. linalg onto robert merge: 21 files / 52 hunks conflict (dry run only, not built or tested). | `REPORT.md` on `exp/merge-readiness` |
| Upstream re-baseline | `exp/upstream-rebaseline-wip` @ `f04c3f3` (WIP commit; was uncommitted) | 14 harness runs on newer pins: compiler `f6696bec`, functional_sim `d3bff9d`, with a gemm.py weight-order patch for the lw.vi flip | Coverage, final cosine and DRAM bytes identical to the 2026-11-04 baselines for every run. Static packets +0.3 to +1.0%, dynamic packets +2 to +16% (basic largest). (The dynamic increase includes a count-up loop workaround: the first count-down `while (wi >= 0)` version never terminated on these pins; cause not isolated.) Pins are not the current upstream tip (`a9f5d529`). Known failing test in this WIP state (measured 2026-11-29): `pytest tests/kernels/test_gemm_schedule.py` gives 1 failed, 2 passed; `test_both_variants_compile_and_double_buffer_structure` still asserts the abandoned count-down form `wi = wi - 2;` while gemm.py emits the count-up `wc = wc + 2;`. | `REPORT.md` on `exp/upstream-rebaseline-wip` |
| PR #6 merge check | `close/pr6-artifacts` @ `f2adee6` (PR #6 head `780b6da` + 3 run dirs) | 3 harness runs on the inference-dev-into-main merge, 2026-11-22 | basic strict: strict_pass, cosine 1.0, 2,941 dyn / 1,593 sched packets, 7,488 / 640 bytes. gpt2_block: cosine 0.9999957, 50,553 dyn packets, 162,688 / 61,440 bytes. alexnet_small: cosine 0.9999992, 101,215 dyn packets, 97,652 / 9,276 bytes. All rc 0; these equal the committed baseline values quoted in the other reports. | No report; `docs/baselines/*mergecheck*/summary.json` on `close/pr6-artifacts` |
| Baseline reproducibility | `close/preserve` (this branch) | Re-run of 2 committed baselines on 2026-11-17 | basic strict-chained and gpt2_block sched-baseline: every compared field MATCH, per-layer diffs empty. | `docs/experiments/loose/repro/compare.txt` |
| double_buffer GEMM schedule (already on main) | `main` @ `a4bfa93` (commit `22f5b22`) | See the report | See the report | `docs/experiments/gemm_double_buffer_2026-11.md` |

## What is in `loose/`

Two directories sat next to the worktrees and were in no repository:

- `loose/repro/`: the reproducibility check above (`compare.py`, `compare.txt`, and the two runs' json/csv/log files).
- `loose/ws-scratch/`: driver script, per-run logs and standalone-GEMM `perf.json` files from the weight-stationary experiment.

## Not preserved

- Run `out/` directories (compiled programs and simulator dumps) are git-ignored in every worktree and were left that way. Sizes on disk: four-scratchpad about 105 MB, weight-stationary about 133 MB, upstream-rebaseline about 120 MB, merge-readiness about 31 MB, merge-inference-dev about 26 MB, cycle-sim about 5 MB of ignored `*.in` program images.
- From `repro/` and `ws-scratch/`: the `out/` directories and the `.npy`, `.in`, `.s`, `.c` and `*.out` kernel files.
- No single file over 5 MB was found among the untracked files, so nothing was skipped for size.
- PR #5's worktree (`land-cycle-sim`) had no untracked files, so no `close/pr5-artifacts` branch was made.

## Push commands (not run)

From `/Users/robertzhang/Documents/GitHub/aihw/atalla-models`:

```
git push -u origin exp/cycle-sim exp/weight-stationary exp/four-scratchpad exp/merge-readiness exp/upstream-rebaseline-wip close/pr6-artifacts close/preserve
```

The four-scratchpad branch pins a functional_sim commit that is on no remote. Push it first, or the branch cannot be checked out by anyone else:

```
git -C /Users/robertzhang/Documents/GitHub/aihw/poster-exp/four-scratchpad/functional_sim push -u origin four-scratchpad
```
