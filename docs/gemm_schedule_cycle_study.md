# GEMM schedule study: baseline vs double_buffer vs weight_stationary

Measured 2026-11-16/17 (Robert Zhang). Pins: compiler `atalla-arch` 351b5fab, functional sim `main` f159f0d, cycle simulator ITaP `SoCETOrganization/atalla-sim` master 51c7468 (atalla-sim 1.2.0).

Schedules live in `atalla-graph/kernels/gemm.py` and are selected with `ATALLA_GEMM_SCHEDULE=baseline|double_buffer|weight_stationary|auto`. `gemm_traffic()` is the analytic traffic model; it matches measured bytes loaded/written and SDMA counts exactly on all 100 GEMM layer-runs below.

- **weight_stationary** loops `ni > ki > mi`: a weight tile is loaded with `lw.vi` once and reused across all M row tiles.
- **double_buffer** overlaps the next tile's DMA with the current tile's compute.
- **auto** picks per layer from `gemm_traffic()`.

## 1. Cycle counts (atalla-sim, one 32x32 output tile per program)

Cold icache (`cycle_runs/programs/summary.md`):

| shape (MxNxK) | schedule | cycles | Δ vs baseline | packets | lw.vi | SDMA ld/st | DRAM B scpad / icache / dcache |
|---|---|---:|---:|---:|---:|---|---|
| 32x32x128 | baseline | 39,625 | | 7,418 | 128 | 16/4 | 33,024 / 25,664 / 640 |
| 32x32x128 | double_buffer | 36,696 | **−7.4%** | 6,980 | 128 | 9/1 | 20,480 / 27,008 / 512 |
| 32x32x128 | weight_stationary | 38,546 | −2.7% | 7,068 | 128 | 12/4 | 32,768 / 27,072 / 512 |
| 128x32x32 | baseline | 39,635 | | 7,496 | 128 | 16/4 | 33,024 / 25,664 / 640 |
| 128x32x32 | double_buffer | 39,280 | −0.9% | 7,205 | 128 | 12/4 | 32,768 / 26,880 / 512 |
| 128x32x32 | weight_stationary | 28,763 | **−27.4%** | 5,421 | 32 | 9/4 | 26,624 / 11,328 / 512 |

Warm icache (`cycle_runs/programs_warm_icache/summary.md`): 32x32x128 = 39,053 / 36,136 / 38,004 and 128x32x32 = 39,053 / 38,722 / 28,220 (baseline / double_buffer / weight_stationary). Same ranking.

**Reading the numbers**

- Each schedule wins where its reuse applies: weight_stationary when weights are reused across row tiles (large M), double_buffer when there are several K steps to overlap (large K).
- weight_stationary on 128x32x32 wins mostly by issuing fewer instructions (32 vs 128 `lw.vi`, 5,421 vs 7,496 packets), not by moving less DRAM data.
- Absolute cycles are dominated by overhead because kernels are compiled without `-O` (see caveats): `frontend:refill` is about 44% of cycles, and MAC utilisation is 0.3–0.45%. Treat the deltas, not the absolute cycles, as the result.

## 2. Whole-model functional-sim comparison (seed 42, chained validate)

16 harness runs, all rc 0, in `runs/` (regenerate the table with `runs/compare.py` → `runs/compare.txt`). Functional sim has no timing: packets and instructions are counts, not cycles.

| Model | Schedule | cosine | bytes loaded | SDMA | gemm+lw.vi | dyn pkts | retired instrs |
|---|---|---:|---:|---:|---:|---:|---:|
| alexnet_small @0.01 | baseline | 0.9999992 | 97,652 | 301 | 3,208 | 101,215 | 119,805 |
| alexnet_small @0.01 | double_buffer | 0.9999992 | −0.5% | −4.0% | 0 | −2.8% | −2.2% |
| alexnet_small @0.01 | weight_stationary | 0.9999992 | −5.2% | −29.2% | −40.9% | **−40.1%** | **−37.6%** |
| alexnet_small @0.01 | auto | 0.9999992 | −5.3% | −31.2% | −40.9% | **−40.2%** | **−37.6%** |
| gpt2_block | baseline | 0.9999957 | 162,688 | 557 | 896 | 50,553 | 64,589 |
| gpt2_block | double_buffer | 0.9999957 | −4.3% (writes −10%) | −3.6% | 0 | −2.3% | −1.9% |
| gpt2_block | weight_stationary | 0.9999957 | −0.6% | −2.5% | 0 | −2.1% | −1.8% |
| gpt2_block | auto | 0.9999957 | −4.3% (writes −10%) | −3.6% | 0 | −2.3% | −1.9% |

`basic` and `gpt2_attn` move by 1–7%; full rows, the retired-instruction mix and per-GEMM-layer numbers are in `runs/compare.txt`.

- AlexNetSmall's convolutions (im2col GEMMs with many row tiles) are where weight reuse pays off: `conv2d` drops from 62,927 to 32,750 dynamic packets.
- GPT-2's 32x32 GEMMs have a single row tile, so there is little weight reuse; double_buffer helps more there. `auto` picks the better schedule for every model.
- Cosine is identical across schedules for every model: the schedules change data movement and instruction count, not arithmetic.

## 3. Correctness checks

- Scratchpad DRAM bytes from atalla-sim equal the functional sim's `bytes_moved` and `gemm_traffic()` in all 6 cycle runs.
- Outputs are bit-identical across schedules for each shape.
- **atalla-sim output is column-reversed** relative to the functional sim and NumPy (raw cosine ≈ −0.04 / −0.002). atalla-sim's `lw.vi` shifts columns in at column 0 while `gemm.py` pushes weight rows first to last. After flipping columns the atalla-sim output equals the functional-sim output bit for bit in all 6 runs (cosine vs NumPy 0.9999985 for 128x32x32, 0.9999949 for 32x32x128; re-verified 2026-11-22 from the saved `.npy` files). This does not affect cycles. functional_sim PR #3 flips `lw.vi` to last-to-first, which should resolve it once `gemm.py` reverses its weight loop and the pin is bumped.
- `tests/kernels/test_gemm_schedule.py`: 4 passed (functional sim f159f0d).

## 4. Problems found (for the compiler and atalla-sim owners)

1. **`-O2` miscompile** (compiler 0df04a93, same codegen in 351b5fab): loop counters in x9–x20 are kept live across `jal load_weight_tile`, and the callee clobbers x9–x15 without saving them, so every loop exits after one trip. Measured 5,600 cycles, output all zeros. Repro: `cycle_runs/o2_miscompile/`.
2. **atalla-sim `--golden` can't run these programs**: its bundled functional sim 4f3eb29 rejects `vreg.st` to scratchpad sid 3 (used by `-O0` vector spills) and raises "Unknown mnemonic" on the `-O2` image. Needs a functional-sim submodule bump in atalla-sim. The golden here comes from the atalla-models functional sim on the same A/W.
3. **Missing DMA dependency**: `--check` reports 12–20 places per run where a `vreg.ld` reads a pad row before its `scpad.ld` has finished; the compiler emits no dependency. Outputs were still correct with 6-cycle DRAM but could go stale at realistic latency.
4. `make native` in atalla-sim doesn't build on Apple Silicon (x86 intrinsics). Optional; the numpy fallback gives the same results.

## 5. Caveats

- Kernels are compiled without `-O` (the atalla-models flags) because of problem 1. atalla-sim's own default is `-O 2 -p -S`; `cycle_sim/run_atalla_sim.py` is `atalla-sim run` with that one change. The packetizer also differs: atalla-sim uses the compiler's (`-p`), atalla-models uses functional_sim's `schedule_program`.
- Ramulator was not built, so DRAM is a fixed 6-cycle latency. Numbers are from the atalla-0x01 performance model, not RTL- or silicon-validated.
- One output tile per program; whole-model cycle counts are not available yet.
- The team agreed on 2026-11-22 that branch/jump immediates are in packet units (imm × 20 bytes, not imm × 5). Both the compiler and RTL will change; these programs were built before that change. Expect branch encodings to differ, but cycle counts are unaffected unless that changes where branch targets fall.

## 6. Reproduce

Requires an atalla-sim checkout with its venv (set `ATALLA_SIM_PY`, default `../../atalla-sim-itap/.venv/bin/python` relative to `cycle_sim/`) and the atalla-models venv (`docs/ENVIRONMENT.md`). Each simulation takes about 7 s and 58 MB.

```bash
P=~/.venvs/atalla/bin/python
$P cycle_sim/gen_gemm.py --out cycle_runs/programs
ATALLA_SIM_PY=/path/to/atalla-sim/.venv/bin/python ./cycle_sim/run_all.sh cycle_runs/programs
# functional-sim golden, per run dir <d> = <sched>_<M>x<N>x<K>:
$P tests/kernels/test_gemm_schedule.py --sim-child M N K SCHED <d>/A.npy <d>/W.npy <d>/fsim
$P cycle_sim/analyze.py cycle_runs/programs
# sanity check of the simulator install (expects 1341 cycles):
gunzip -c tests/equivalence/programs/gemm_tiled.in.gz > /tmp/g.in && atalla-sim run /tmp/g.in --report   # inside the atalla-sim checkout
```

Whole-model runs: `bench/run_benchmark.py --model <m> --seed 42 --tag sched-<schedule> --env ATALLA_GEMM_SCHEDULE=<schedule>`, then `runs/compare.py`.

Committed artifacts are trimmed: per-run `fsim/*.out` register/memory dumps are not committed (they are regenerated by the golden step).

## 7. Rerun on atalla-sim master (2026-11-29)

Sections 1–6 are the 2026-11-16/17 measurement on atalla-sim 51c7468 (1.2.0). This section reruns the same six programs on the current simulator. Nothing above was re-measured; where the two disagree, this section is the current one.

**Toolchain.** atalla-sim master a7f2209 (1.4.0), which pins compiler `atalla-arch` 4830deaa and functional sim `main` d3bff9d (compiler tip is a9f5d529, 6 commits ahead; not used). Python numpy fallback (`make native` does not build on Apple Silicon); Ramulator not built.

**Kernel change.** `ATALLA_GEMM_LWVI_ORDER=last` (new, `atalla-graph/kernels/gemm.py`): weight rows are pushed last-to-first because `lw.vi` now shifts in at column 0 in both simulators. The default stays `first`, which the pinned functional sim f159f0d needs. Same seed-42 inputs as section 1 (`a.npy`, `wt.npy` byte-identical).

**Machine configs** (one compiled image per program, reused across configs):

| config | icache | scratchpad order | DRAM | note |
|---|---|---|---|---|
| `default` | 16 KB, cold | per-row | fixed 6-cycle, 8 B bursts | atalla-sim `atalla-0x01`; atalla-sim says 16 KB and per-row are "proposed, not in the RTL" |
| `rtl_like` | 8 KB, cold | per-pad | fixed 6-cycle, 8 B bursts | `cycle_sim/rtl_like.toml`: the two knobs atalla-sim documents as the RTL's |
| `warm` | 16 KB, preloaded | per-row | fixed 6-cycle | |

**Cycles, `-O0`** (atalla-models flags plus `-p`; `cycle_runs/sim_a7f2209/programs/summary.md`):

| shape (MxNxK) | schedule | default | Δ | rtl_like | Δ | warm | Δ | packets | lw.vi | SDMA ld/st |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 32x32x128 | baseline | 41,216 | | 41,514 | | 40,350 | | 7,881 | 128 | 16/4 |
| 32x32x128 | double_buffer | 36,545 | −11.3% | 36,993 | −10.9% | 35,599 | −11.8% | 7,212 | 128 | 9/1 |
| 32x32x128 | weight_stationary | 38,363 | −6.9% | 38,923 | −6.2% | 37,366 | −7.4% | 7,298 | 128 | 12/4 |
| 128x32x32 | baseline | 41,216 | | 41,517 | | 40,350 | | 7,953 | 128 | 16/4 |
| 128x32x32 | double_buffer | 39,149 | −5.0% | 39,533 | −4.8% | 38,222 | −5.3% | 7,425 | 128 | 12/4 |
| 128x32x32 | weight_stationary | 29,968 | −27.3% | 29,968 | −27.8% | 28,975 | −28.2% | 5,462 | 32 | 9/4 |

- Ranking is unchanged from section 1: weight_stationary wins on 128x32x32 (−27.3% here, −27.4% before), double_buffer on 32x32x128 (−11.3% here, −7.4% before).
- Absolute cycles moved by −0.5% to +4.2% against section 1 (baseline 39,625/39,635 → 41,216). Simulator version, compiler and the weight loop all changed at once; the cause was not separated.
- `frontend:refill` is still the largest bucket (37% of baseline cycles): these are unoptimised kernels.

**Output checks (no column flip).**

- All 24 `-O0` runs: cosine against `ref.npy` (NumPy `A @ W`) 0.9999986 (128x32x32) and 0.9999949 (32x32x128), max abs error 0.0118 / 0.0478, compared directly. Outputs are bit-identical across schedules and configs for each shape.
- `--golden` (functional sim d3bff9d on the identical image) now runs, which it could not in section 4 item 2: every register write matches in order in all 6 programs. Final DRAM differs in 96–160 halfwords at 0x1e8340 and up, outside every input and output; atalla-sim holds zero there and the functional sim holds data. These programs contain `vreg.st` to scratchpad 3 (vector spills at `-O0`), which is the likely source; not confirmed.
- Scratchpad DRAM bytes equal `gemm_traffic()` in all 6 programs.
- `--check` reports no dependency findings in any run (section 4 item 3 reported 12–20 per run on the older pair).
- `tests/kernels/test_gemm_schedule.py`: 4 passed on the pinned pair (351b5fab / f159f0d, default order) and 4 passed with `ATALLA_GEMM_LWVI_ORDER=last` on 4830deaa / d3bff9d. With the default order on d3bff9d, `test_schedules_agree_on_sim` fails, as expected.

**`-O2` (atalla-sim's own compile flags) is still not usable for these kernels.** On compiler 4830deaa, default config:

| shape | schedule | cycles | output vs NumPy |
|---|---|---:|---|
| 32x32x128 | baseline | 20,272 | wrong (cosine 0.243) |
| 32x32x128 | double_buffer | 18,269 | correct (0.9999949) |
| 32x32x128 | weight_stationary | 20,022 | wrong (all zero) |
| 128x32x32 | baseline | 20,272 | wrong (cosine −0.016) |
| 128x32x32 | double_buffer | 20,501 | correct (0.9999986) |
| 128x32x32 | weight_stationary | 16,500 | wrong (all zero) |

Only double_buffer survives `-O2`; it runs in about half the `-O0` cycles (18,269 vs 36,545; 20,501 vs 39,149). No `-O2` schedule comparison is possible until baseline and weight_stationary compile correctly. The miscompile was not re-diagnosed on this compiler (section 4 item 1 describes it on 351b5fab).

**Reproduce.**

```bash
SIM=/path/to/atalla-sim            # master a7f2209 with its .venv and submodules
ATALLA_GEMM_LWVI_ORDER=last ~/.venvs/atalla/bin/python cycle_sim/gen_gemm.py --out cycle_runs/sim_a7f2209/programs
ATALLA_SIM_ROOT=$SIM cycle_sim/run_matrix.sh cycle_runs/sim_a7f2209/programs     # 30 runs, 3-7 s each
~/.venvs/atalla/bin/python cycle_sim/analyze_matrix.py cycle_runs/sim_a7f2209/programs
```

Whole-model cycles and the RTL cross-reference bundle are in `docs/crossref/README.md`.

## 8. Rerun with the merged kernel (2026-11-29, branch close/fa26-wrapup)

Section 7 was measured on `close/cycles` (5420095) with a count-up form of the last-to-first weight loop
(`wc = wc + 1; wi = tile_sz - 1 - wc`). The integration branch keeps one last-to-first loop, the count-down
idiom from the pin bump (`int wi = tile_sz; while (wi > 0) { wi = wi - 1; ... }`), and makes it the default
(`ATALLA_GEMM_LWVI_ORDER=last`; `first` regenerates the legacy loops for a functional sim older than 30d9f2c).
The section 7 count-up variant no longer exists in the tree, so its absolute cycle counts cannot be regenerated
from this branch; the six programs were rerun with the merged kernel instead. Same simulator (atalla-sim
a7f2209, compiler 4830deaa, functional sim d3bff9d), same seed-42 inputs, same three machine configs.

**Cycles, `-O0`** (`cycle_runs/sim_a7f2209_merged/programs/summary.md`):

| shape (MxNxK) | schedule | default | Δ | rtl_like | Δ | warm | Δ | packets | lw.vi | SDMA ld/st |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 128x32x32 | baseline | 38,411 | | 38,675 | | 37,557 | | 7,313 | 128 | 16/4 |
| 128x32x32 | double_buffer | 37,840 | -1.5% | 38,167 | -1.3% | 36,897 | -1.8% | 7,105 | 128 | 12/4 |
| 128x32x32 | weight_stationary | 29,646 | -22.8% | 29,646 | -23.4% | 28,646 | -23.7% | 5,382 | 32 | 9/4 |
| 32x32x128 | baseline | 38,411 | | 38,705 | | 37,557 | | 7,241 | 128 | 16/4 |
| 32x32x128 | double_buffer | 35,231 | -8.3% | 35,642 | -7.9% | 34,274 | -8.7% | 6,892 | 128 | 9/1 |
| 32x32x128 | weight_stationary | 37,050 | -3.5% | 37,556 | -3.0% | 36,050 | -4.0% | 6,978 | 128 | 12/4 |

- All 24 `-O0` outputs match NumPy `A @ W` with no column flip (cosine 0.9999986 for 128x32x32, 0.9999949 for
  32x32x128), and the `--golden` runs report every register write matching the functional sim.
- The ranking is the same as sections 1 and 7: weight_stationary wins on 128x32x32, double_buffer on
  32x32x128. The baseline is 6.8% cheaper than in section 7 (38,411 vs 41,216) because the count-down weight
  loop has one fewer scalar op per row, so the relative saving of weight_stationary on 128x32x32 is
  22.8% here against 27.3% in section 7. Quote the numbers of this section for the code on this branch.
- `-O2` is unchanged in kind: only double_buffer computes correctly (20,343 and 18,112 cycles); baseline and
  weight_stationary give wrong output.

```bash
~/.venvs/atalla/bin/python cycle_sim/gen_gemm.py --out cycle_runs/sim_a7f2209_merged/programs
ATALLA_SIM_ROOT=<atalla-sim a7f2209 checkout> cycle_sim/run_matrix.sh cycle_runs/sim_a7f2209_merged/programs
python cycle_sim/analyze_matrix.py cycle_runs/sim_a7f2209_merged/programs
```

## 9. Packet legality check and the stall-row experiment (2026-11-29, branch close/legal-packets)

**Were these cycle programs legal packets?** Yes, in every section of this document. atalla-sim compiles
`gemm.c` with its own compiler and `-p` (the compiler packetizer); the legacy `schedule_program` packetizer
that the functional-sim baselines used until today was never in this path. Switching the atalla-models default
to the compiler packetizer (`docs/packet_legality.md`) therefore does not change these programs. Checked by
regenerating and rerunning all six on this branch, atalla-sim a7f2209 (compiler 4830deaa, functional sim
d3bff9d), same seed-42 inputs: `gemm.c`, the inputs and the packetized `prog.s` are byte-identical to
`cycle_runs/sim_a7f2209_merged/`, and all 18 `-O0` cycle counts of section 8 reproduce exactly. `-O2` was
rerun too: 20,426 / 20,343 / 16,457 (128x32x32) and 20,426 / 18,112 / 19,868 (32x32x128) cycles for
baseline / double_buffer / weight_stationary, with only double_buffer computing the right values, as before (`-O2` builds are not reproducible to
the cycle: `cycle_runs/sim_a7f2209_merged` has 16,500 where this build has 16,457).

**Stall rows.** The compiler packetizer writes an all-NOP packet for every cycle it waits on a producer's
latency (165 to 173 of the 430 to 438 static packets in these programs). The RTL does not need them: decode 2
holds a packet until its sources are ready. With those packets removed from the packetized assembly before
atalla-sim assembles it (`ATALLA_CYCLE_STRIP_STALL_ROWS=1`, `cycle_sim/run_atalla_sim.py`), every remaining
packet unchanged:

| shape (MxNxK) | schedule | stall rows kept: default | rtl_like | warm | stall rows removed: default | Δ vs kept | Δ vs baseline | rtl_like | warm | packets fetched kept -> removed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 128x32x32 | baseline | 38,411 | 38,675 | 37,557 | 33,890 | -11.8% |  | 33,890 | 33,589 | 22,618 -> 7,388 |
| 128x32x32 | double_buffer | 37,840 | 38,167 | 36,897 | 33,201 | -12.3% | -2.0% | 33,201 | 32,929 | 22,377 -> 7,183 |
| 128x32x32 | weight_stationary | 29,646 | 29,646 | 28,646 | 25,777 | -13.1% | -23.9% | 25,777 | 25,446 | 18,055 -> 5,421 |
| 32x32x128 | baseline | 38,411 | 38,705 | 37,557 | 33,890 | -11.8% |  | 33,890 | 33,589 | 22,510 -> 7,292 |
| 32x32x128 | double_buffer | 35,231 | 35,642 | 34,274 | 30,595 | -13.2% | -9.7% | 30,595 | 30,306 | 22,083 -> 6,963 |
| 32x32x128 | weight_stationary | 37,050 | 37,556 | 36,050 | 32,404 | -12.5% | -4.4% | 32,404 | 32,073 | 22,195 -> 7,047 |

- Cycles drop by 11.8% to 13.2% (default machine), 12.4% to 14.2% (rtl_like), 10.6% to 11.6% (warm icache).
- Outputs are bit-identical to the unstripped runs (cosine against NumPy 0.9999986 / 0.9999949), `--golden`
  reports every register write matching the functional simulator in order (the same 96 to 160 DRAM halfwords
  at 0x1e8340 and up differ as in section 7), and `--check` finds no dependency problem, in all six.
- The schedule ranking does not change, and the relative savings are within about 1.5 points of section 8:
  weight_stationary -23.9% on 128x32x32 (was -22.8%), double_buffer -9.7% on 32x32x128 (was -8.3%).
- With stall rows gone, `default` and `rtl_like` give the same cycle count for every program.
- In the profile the empty packets are `frontend:refill` (15,267 of 38,411 cycles, baseline schedule). After
  removal the waits appear on the real dependencies (`stall:hazard:gemm` 5,246, `stall:hazard:vreg_load`
  3,848 cycles).

Not run: the stripped images on RTL. Artifacts: `cycle_runs/legal_packets_2026-11-29/` (`stall_rows_kept/`
summary of the rerun, `stall_rows_stripped/programs/` full run folders).

```bash
~/.venvs/atalla/bin/python cycle_sim/gen_gemm.py --out DIR/programs
ATALLA_SIM_ROOT=/path/to/atalla-sim cycle_sim/run_matrix.sh DIR/programs                                   # stall rows kept
ATALLA_CYCLE_STRIP_STALL_ROWS=1 ATALLA_SIM_ROOT=/path/to/atalla-sim cycle_sim/run_matrix.sh DIR2/programs  # removed
```
