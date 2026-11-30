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

## 10. Per-shape schedule matrix and the `auto` rule (2026-11-29/30, branch close/gemm-shapes)

Section 9 (packet legality and stall rows, branch close/legal-packets) and this section were written in
parallel and both were numbered 9; this one was renumbered to 10 when the branches were merged
(`docs/INTEGRATION_2026-11-30.md`).

Sections 1, 7 and 8 measured two shapes. This section measures every GEMM shape the graph compiler emits
for the benchmark models, plus a sweep, and uses the result to recalibrate `gemm.auto_schedule()`.

### 10.1 Method

- **Simulator**: atalla-sim a7f2209 (its compiler submodule 4830deaa builds the images), functional sim d3bff9d
  for `--golden`. Kernel source: this branch's `atalla-graph/kernels/gemm.py`, `ATALLA_GEMM_LWVI_ORDER=last`.
- **Shapes**: 46, listed in `cycle_sim/shapes_2026-11-29.txt`: 21 from the census of the 7 graph-compiler
  models (`cycle_sim/gemm_census.py`; `alexnet_small` at scale 0.01 and 0.125), 7 from the atalla-inference
  ELF models, 18 sweep shapes (grids over M/K tiles, partial tiles, squares up to 128).
- **Programs**: one standalone program per shape and schedule (`baseline`, `double_buffer`,
  `weight_stationary`), seed-42 random inputs, plus a fourth program compiled with `schedule="auto"`.
  184 programs in total.
- **Machine configs** (same `prog.in` per program for all of them): `default` (atalla-0x01: 16 KB icache,
  4 KB 4-way dcache, fixed 6-cycle DRAM), `rtl_like` (`cycle_sim/rtl_like.toml`, 8 KB icache), `warm`
  (`--warm-icache`), and `golden` (`--golden`, the three fixed schedules only). `-O0` is the measured build;
  an `-O2` build was run on `default` only.
- **Correctness**: every `-O0` output is compared with NumPy `A @ W` (no column flip). All 690 `-O0` runs
  (184 x default/rtl_like/warm + 138 golden) produce correct output.
- **Not measured**: no whole-model cycle run. Section 10.5 is an estimate built from the standalone programs.

```bash
P=~/.venvs/atalla/bin/python; W=<scratch dir>
$P cycle_sim/gemm_census.py --out $W/census/out                       # shape -> model/layer table
$P cycle_sim/gen_gemm.py --out $W/progs --shapes-file cycle_sim/shapes_2026-11-29.txt
$P cycle_sim/gen_gemm.py --out $W/progs --shapes-file cycle_sim/shapes_2026-11-29.txt --schedules auto
ls $W/progs | grep _ | ATALLA_SIM_ROOT=<atalla-sim a7f2209> xargs -P 4 -n 1 cycle_sim/run_matrix.sh $W/progs
$P cycle_sim/fsim_packetizers.py -j 2 $W/progs                        # options before the directory
$P cycle_sim/analyze_matrix.py $W/progs
$P cycle_sim/analyze_shapes.py $W/progs --census $W/census/out/census.json
```

The matrix took about 6 CPU-hours of simulation (largest program 839,111 cycles). The summary tables are
committed in `cycle_runs/sim_a7f2209_shapes/` (`shapes.md/json`, `summary.md/json`, `models.md/json`,
`auto_fit.json`, `census.md/json`, `packetizer_audit.txt`); the per-run directories are not.

### 10.2 Cycles per shape (`-O0`, `default` config)

`best` is the fastest of the three schedules; schedules within 1% of it are listed as ties. `auto before` is
the DMA-byte rule, `auto now` the rule of section 10.4; `regret` is the cycles of the picked schedule over the
fastest. `auto run` is the separately simulated `auto` program.

| shape MxNxK | tiles | class | baseline | double_buffer | weight_stationary | best (saving vs baseline) | auto before (regret) | auto now (regret) | auto run | best rtl_like | best warm |
|---|---|---|---:|---:|---:|---|---|---|---:|---|---|
| 1x4x128 | 1x1x4 | elf | 18,167 | 17,454 (-3.9%) | 17,833 (-1.8%) | double_buffer (-3.9%) | db (+0.0%) | db (+0.0%) | 17,454 | baseline | double_buffer |
| 1x10x40 | 1x1x2 | census | 9,364 | 9,190 (-1.9%) | 9,337 (-0.3%) | double_buffer (-1.9%) | db (+0.0%) | db (+0.0%) | 9,190 | baseline | double_buffer |
| 1x10x512 | 1x1x16 | census | 63,502 | 59,464 (-6.4%) | 61,347 (-3.4%) | double_buffer (-6.4%) | db (+0.0%) | db (+0.0%) | 59,464 | baseline | double_buffer |
| 1x32x32 | 1x1x1 | census | 4,712 | 4,548 (-3.5%) | 4,598 (-2.4%) | double_buffer (-3.5%) | db (+0.0%) | db (+0.0%) | 4,548 | double_buffer | double_buffer |
| 1x40x32 | 1x2x1 | census | 7,938 | 7,540 (-5.0%) | 7,625 (-3.9%) | double_buffer (-5.0%) | db (+0.0%) | db (+0.0%) | 7,540 | double_buffer | double_buffer |
| 1x40x40 | 1x2x2 | census | 14,292 | 12,998 (-9.1%) | 13,363 (-6.5%) | double_buffer (-9.1%) | db (+0.0%) | db (+0.0%) | 12,998 | double_buffer | double_buffer |
| 1x128x128 | 1x4x4 | elf | 52,506 | 46,252 (-11.9%) | 48,107 (-8.4%) | double_buffer (-11.9%) | db (+0.0%) | db (+0.0%) | 46,252 | double_buffer | double_buffer |
| 1x512x512 | 1x16x16 | census | 815,526 | 703,912 (-13.7%) | 738,563 (-9.4%) | double_buffer (-13.7%) | db (+0.0%) | db (+0.0%) | 703,912 | double_buffer | double_buffer |
| 2x32x32 | 1x1x1 | sweep | 4,897 | 4,730 (-3.4%) | 4,780 (-2.4%) | double_buffer (-3.4%) | db (+0.0%) | db (+0.0%) | 4,730 | double_buffer | double_buffer |
| 2x32x128 | 1x1x4 | sweep | 14,963 | 13,426 (-10.3%) | 13,930 (-6.9%) | double_buffer (-10.3%) | db (+0.0%) | db (+0.0%) | 13,426 | double_buffer | double_buffer |
| 2x64x64 | 1x2x2 | sweep | 15,008 | 13,703 (-8.7%) | 14,088 (-6.1%) | double_buffer (-8.7%) | db (+0.0%) | db (+0.0%) | 13,703 | double_buffer | double_buffer |
| 32x32x32 | 1x1x1 | census | 10,684 | 10,600 (-0.8%) | 10,584 (-0.9%) | weight_stationary (-0.9%); tie: baseline, double_buffer | db (+0.1%) | db (+0.1%) | 10,600 | weight_stationary | weight_stationary |
| 32x32x64 | 1x1x2 | census | 19,929 | 18,819 (-5.6%) | 19,406 (-2.6%) | double_buffer (-5.6%) | db (+0.0%) | db (+0.0%) | 18,819 | double_buffer | double_buffer |
| 32x32x128 | 1x1x4 | census | 38,411 | 35,231 (-8.3%) | 37,050 (-3.5%) | double_buffer (-8.3%) | db (+0.0%) | db (+0.0%) | 35,231 | double_buffer | double_buffer |
| 32x32x256 | 1x1x8 | sweep | 75,375 | 68,055 (-9.7%) | 72,338 (-4.0%) | double_buffer (-9.7%) | db (+0.0%) | db (+0.0%) | 68,055 | double_buffer | double_buffer |
| 32x64x32 | 1x2x1 | census | 19,929 | 19,680 (-1.2%) | 19,581 (-1.8%) | weight_stationary (-1.8%); tie: double_buffer | db (+0.5%) | db (+0.5%) | 19,680 | weight_stationary | weight_stationary |
| 32x128x32 | 1x4x1 | census | 38,411 | 37,840 (-1.5%) | 37,575 (-2.2%) | weight_stationary (-2.2%); tie: double_buffer | db (+0.7%) | db (+0.7%) | 37,840 | weight_stationary | weight_stationary |
| 33x33x33 | 2x2x2 | sweep | 75,375 | 70,677 (-6.2%) | 62,641 (-16.9%) | weight_stationary (-16.9%) | db (+12.8%) | ws (+0.0%) | 62,641 | weight_stationary | weight_stationary |
| 40x20x100 | 2x1x4 | sweep | 75,762 | 71,951 (-5.0%) | 62,641 (-17.3%) | weight_stationary (-17.3%) | db (+14.9%) | ws (+0.0%) | 62,641 | weight_stationary | weight_stationary |
| 48x40x72 | 2x2x3 | sweep | 112,339 | 103,501 (-7.9%) | 92,993 (-17.2%) | weight_stationary (-17.2%) | db (+11.3%) | ws (+0.0%) | 92,993 | weight_stationary | weight_stationary |
| 64x2x18 | 2x1x1 | census | 21,095 | 21,256 (+0.8%) | 17,297 (-18.0%) | weight_stationary (-18.0%) | ws (+0.0%) | ws (+0.0%) | 17,297 | weight_stationary | weight_stationary |
| 64x2x27 | 2x1x1 | census | 21,219 | 21,392 (+0.8%) | 17,433 (-17.8%) | weight_stationary (-17.8%) | ws (+0.0%) | ws (+0.0%) | 17,433 | weight_stationary | weight_stationary |
| 64x3x9 | 2x1x1 | census | 20,877 | 21,028 (+0.7%) | 17,124 (-18.0%) | weight_stationary (-18.0%) | ws (+0.0%) | ws (+0.0%) | 17,124 | weight_stationary | weight_stationary |
| 64x8x72 | 2x1x3 | elf | 59,362 | 57,650 (-2.9%) | 48,227 (-18.8%) | weight_stationary (-18.8%) | db (+19.5%) | ws (+0.0%) | 48,227 | weight_stationary | weight_stationary |
| 64x8x108 | 2x1x4 | elf | 78,640 | 75,974 (-3.4%) | 63,668 (-19.0%) | weight_stationary (-19.0%) | db (+19.3%) | ws (+0.0%) | 63,668 | weight_stationary | weight_stationary |
| 64x12x54 | 2x1x2 | elf | 39,596 | 38,725 (-2.2%) | 32,620 (-17.6%) | weight_stationary (-17.6%) | db (+18.7%) | ws (+0.0%) | 32,620 | weight_stationary | weight_stationary |
| 64x32x32 | 2x1x1 | sweep | 19,929 | 19,680 (-1.2%) | 16,938 (-15.0%) | weight_stationary (-15.0%) | ws (+0.0%) | ws (+0.0%) | 16,938 | weight_stationary | weight_stationary |
| 64x32x64 | 2x1x2 | sweep | 38,411 | 36,105 (-6.0%) | 32,114 (-16.4%) | weight_stationary (-16.4%) | db (+12.4%) | ws (+0.0%) | 32,114 | weight_stationary | weight_stationary |
| 64x32x128 | 2x1x4 | sweep | 75,375 | 68,929 (-8.6%) | 62,466 (-17.1%) | weight_stationary (-17.1%) | db (+10.3%) | ws (+0.0%) | 62,466 | weight_stationary | weight_stationary |
| 64x32x288 | 2x1x9 | census | 167,785 | 150,989 (-10.0%) | 138,346 (-17.6%) | weight_stationary (-17.6%) | db (+9.1%) | ws (+0.0%) | 138,346 | weight_stationary | weight_stationary |
| 64x32x432 | 2x1x14 | census | 260,195 | 233,049 (-10.4%) | 214,226 (-17.7%) | weight_stationary (-17.7%) | db (+8.8%) | ws (+0.0%) | 214,226 | weight_stationary | weight_stationary |
| 64x48x216 | 2x2x7 | census | 260,195 | 234,797 (-9.8%) | 214,401 (-17.6%) | weight_stationary (-17.6%) | db (+9.5%) | ws (+0.0%) | 214,401 | weight_stationary | weight_stationary |
| 64x64x64 | 2x2x2 | sweep | 75,375 | 70,677 (-6.2%) | 62,641 (-16.9%) | weight_stationary (-16.9%) | db (+12.8%) | ws (+0.0%) | 62,641 | weight_stationary | weight_stationary |
| 64x128x64 | 2x4x2 | sweep | 149,303 | 139,821 (-6.3%) | 123,695 (-17.1%) | weight_stationary (-17.1%) | db (+13.0%) | ws (+0.0%) | 123,695 | weight_stationary | weight_stationary |
| 96x96x96 | 3x3x3 | sweep | 250,954 | 230,961 (-8.0%) | 195,882 (-21.9%) | weight_stationary (-21.9%) | db (+17.9%) | ws (+0.0%) | 195,882 | weight_stationary | weight_stationary |
| 128x32x32 | 4x1x1 | sweep | 38,411 | 37,840 (-1.5%) | 29,646 (-22.8%) | weight_stationary (-22.8%) | ws (+0.0%) | ws (+0.0%) | 29,646 | weight_stationary | weight_stationary |
| 128x32x64 | 4x1x2 | sweep | 75,375 | 70,677 (-6.2%) | 57,530 (-23.7%) | weight_stationary (-23.7%) | db (+22.9%) | ws (+0.0%) | 57,530 | weight_stationary | weight_stationary |
| 128x32x128 | 4x1x4 | sweep | 149,303 | 136,325 (-8.7%) | 113,298 (-24.1%) | weight_stationary (-24.1%) | db (+20.3%) | ws (+0.0%) | 113,298 | weight_stationary | weight_stationary |
| 128x128x128 | 4x4x4 | sweep | 592,871 | 540,701 (-8.8%) | 448,431 (-24.4%) | weight_stationary (-24.4%) | db (+20.6%) | ws (+0.0%) | 448,431 | weight_stationary | weight_stationary |
| 256x1x9 | 8x1x1 | census | 79,936 | 79,953 (+0.0%) | 51,872 (-35.1%) | weight_stationary (-35.1%) | ws (+0.0%) | ws (+0.0%) | 51,872 | weight_stationary | weight_stationary |
| 256x6x18 | 8x1x1 | elf | 78,860 | 78,879 (+0.0%) | 52,462 (-33.5%) | weight_stationary (-33.5%) | ws (+0.0%) | ws (+0.0%) | 52,462 | weight_stationary | weight_stationary |
| 256x24x72 | 8x1x3 | census | 221,343 | 209,927 (-5.2%) | 159,298 (-28.0%) | weight_stationary (-28.0%) | db (+31.8%) | ws (+0.0%) | 159,298 | weight_stationary | weight_stationary |
| 256x32x32 | 8x1x1 | sweep | 75,375 | 74,160 (-1.6%) | 55,062 (-26.9%) | weight_stationary (-26.9%) | ws (+0.0%) | ws (+0.0%) | 55,062 | weight_stationary | weight_stationary |
| 1024x1x27 | 32x1x1 | census | 319,566 | 318,945 (-0.2%) | 194,628 (-39.1%) | weight_stationary (-39.1%) | ws (+0.0%) | ws (+0.0%) | 194,628 | weight_stationary | weight_stationary |
| 1024x2x27 | 32x1x1 | elf | 318,099 | 317,462 (-0.2%) | 194,583 (-38.8%) | weight_stationary (-38.8%) | ws (+0.0%) | ws (+0.0%) | 194,583 | weight_stationary | weight_stationary |
| 1024x8x27 | 32x1x1 | census | 310,296 | 309,678 (-0.2%) | 195,411 (-37.0%) | weight_stationary (-37.0%) | ws (+0.0%) | ws (+0.0%) | 195,411 | weight_stationary | weight_stationary |

- With one M tile (`Mt = 1`), `double_buffer` is fastest or within 1% of the fastest on all 17 shapes; the
  saving over baseline grows with K tiles (3.5% at 1x32x32, 11.9% at 1x128x128).
- With more than one M tile, `weight_stationary` is fastest on all 29 shapes, by 15% to 39% over baseline. The
  saving grows with M tiles: 15 to 19% at `Mt = 2`, 22% at `Mt = 3`, 23 to 24% at `Mt = 4`, 27 to 35% at `Mt = 8`, 37 to 39% at `Mt = 32`.
- `rtl_like` and `warm` give the same winner on every multi-M shape. On `rtl_like`, three single-row shapes
  with a partial N tile (1x4x128, 1x10x40, 1x10x512) run 2.0 to 2.6% faster on baseline than on
  `double_buffer`; the baseline program is smaller and `rtl_like` has half the icache.
- The 138 `auto` runs (46 shapes x 3 configs) have the same cycle count as the schedule `auto` resolves to,
  and the generated C is byte-identical to that schedule's.

### 10.3 Where each shape comes from

Per-node detail (role, FLOPs, share of the model's dynamic packets) is in
`cycle_runs/sim_a7f2209_shapes/census.md`.

| shape MxNxK | tiles | class | model / layer |
|---|---|---|---|
| 1x4x128 | 1x1x4 | elf | shapes checkpoint fc3 |
| 1x10x40 | 1x1x2 | census | alexnet_small@0.01 fc3 |
| 1x10x512 | 1x1x16 | census | alexnet_small@0.125 fc3 |
| 1x32x32 | 1x1x1 | census | basic, layernorm_smoke linear; ELF basic matmul |
| 1x40x32 | 1x2x1 | census | alexnet_small@0.01 fc1 |
| 1x40x40 | 1x2x2 | census | alexnet_small@0.01 fc2 |
| 1x128x128 | 1x4x4 | elf | shapes checkpoint fc1, fc2 |
| 1x512x512 | 1x16x16 | census | alexnet_small@0.125 fc1, fc2 |
| 2x32x32 | 1x1x1 | sweep | tiny M |
| 2x32x128 | 1x1x4 | sweep | tiny M, wide |
| 2x64x64 | 1x2x2 | sweep | tiny M, 2x2 N/K tiles |
| 32x32x32 | 1x1x1 | census | vit_micro / gpt2_attn / gpt2_block projections, QK^T, PV |
| 32x32x64 | 1x1x2 | census | vit_micro ff2 |
| 32x32x128 | 1x1x4 | census | gpt2_mlp / gpt2_block c_proj |
| 32x32x256 | 1x1x8 | sweep | wide Kt=8 |
| 32x64x32 | 1x2x1 | census | vit_micro ff1 |
| 32x128x32 | 1x4x1 | census | gpt2_mlp / gpt2_block c_fc |
| 33x33x33 | 2x2x2 | sweep | one element past a tile in every dimension |
| 40x20x100 | 2x1x4 | sweep | partial M, N, K (tests/kernels shape) |
| 48x40x72 | 2x2x3 | sweep | partial M, N, K |
| 64x2x18 | 2x1x1 | census | alexnet_small@0.01 conv5 |
| 64x2x27 | 2x1x1 | census | alexnet_small@0.01 conv4 |
| 64x3x9 | 2x1x1 | census | alexnet_small@0.01 conv3 |
| 64x8x72 | 2x1x3 | elf | shapes checkpoint conv5 |
| 64x8x108 | 2x1x4 | elf | shapes checkpoint conv4 |
| 64x12x54 | 2x1x2 | elf | shapes checkpoint conv3 |
| 64x32x32 | 2x1x1 | sweep | grid Mt=2 Kt=1 |
| 64x32x64 | 2x1x2 | sweep | grid Mt=2 Kt=2 |
| 64x32x128 | 2x1x4 | sweep | grid Mt=2 Kt=4 |
| 64x32x288 | 2x1x9 | census | alexnet_small@0.125 conv5 |
| 64x32x432 | 2x1x14 | census | alexnet_small@0.125 conv4 |
| 64x48x216 | 2x2x7 | census | alexnet_small@0.125 conv3 |
| 64x64x64 | 2x2x2 | sweep | square 64 |
| 64x128x64 | 2x4x2 | sweep | N=128 with Mt=2 Kt=2 |
| 96x96x96 | 3x3x3 | sweep | square 96 |
| 128x32x32 | 4x1x1 | sweep | grid Mt=4 Kt=1 (tall) |
| 128x32x64 | 4x1x2 | sweep | grid Mt=4 Kt=2 |
| 128x32x128 | 4x1x4 | sweep | grid Mt=4 Kt=4 |
| 128x128x128 | 4x4x4 | sweep | square 128 |
| 256x1x9 | 8x1x1 | census | alexnet_small@0.01 conv2 |
| 256x6x18 | 8x1x1 | elf | shapes checkpoint conv2 |
| 256x24x72 | 8x1x3 | census | alexnet_small@0.125 conv2 |
| 256x32x32 | 8x1x1 | sweep | tall Mt=8 Kt=1 |
| 1024x1x27 | 32x1x1 | census | alexnet_small@0.01 conv1 (also ELF alexnet_small@0.01) |
| 1024x2x27 | 32x1x1 | elf | shapes checkpoint conv1 |
| 1024x8x27 | 32x1x1 | census | alexnet_small@0.125 conv1 |

### 10.4 The `auto` rule before and after

Until this branch `auto_schedule()` picked `weight_stationary` only when it moved no more DMA bytes than
`double_buffer`. That picks `double_buffer` for every multi-M shape with more than one K tile. Measured, the
rule was wrong on 18 of the 46 shapes (`default`), costing 8.8% to 31.8% over the fastest schedule there.

| rule | config | shapes more than 1% off the fastest | worst regret |
|---|---|---:|---:|
| DMA bytes (before) | default | 18 | 31.8% |
| DMA bytes (before) | rtl_like | 21 | 40.7% |
| DMA bytes (before) | warm | 18 | 32.0% |
| cycle estimate (now) | default | 0 | 0.7% |
| cycle estimate (now) | rtl_like | 3 | 2.6% |
| cycle estimate (now) | warm | 0 | 0.9% |

The three remaining `rtl_like` cases are the single-row shapes of section 10.2 where baseline wins; `auto`
never picks baseline.

The new rule estimates `cycles(double_buffer) - cycles(weight_stationary)` as

    pushes_saved * (2575 + 46.4 * (32 - tile_n)) - c_trips_added * (128 + 16.25 * tile_m)
    pushes_saved = (Mt-1)*Nt*Kt      c_trips_added = Mt*Nt*(Kt-1)

and picks `weight_stationary` when that is positive. The four constants are a least-squares fit over the 46
shapes on `default` (`auto_fit.json`; the `warm` fit is the same to within 1%, the `rtl_like` fit gives
2,781 per push). Because a weight-tile push costs about four full C-tile round trips, the rule reduces to
**`weight_stationary` iff `Mt > 1`** for every shape. The fit is a decision aid, not a cycle predictor: its
largest residual is 1,446 cycles, up to 15% of the measured difference, and it gets the sign wrong on three
`Mt = 1` shapes where the two schedules are within 1% of each other.

`tests/kernels/test_gemm_schedule.py` checks the rule against the committed table
(`test_auto_picks_measured_fastest`, `test_auto_cycle_model_sign_matches_measurement`). Refit with
`analyze_shapes.py` if the kernel, the compiler flags or the simulator change.

### 10.5 Per-model effect: an estimate, not a measurement

No model was run on atalla-sim. Each GEMM node of the census is charged the cycles of the standalone program
of its shape (`-O0`, `default`), and the nodes are summed per model. Non-GEMM nodes are excluded, so the
percentages are changes in GEMM cycles only; the third column says how much of the model's functional-sim
dynamic packets the GEMM nodes are. Each standalone program also carries its own start-up and halt drain,
which a model run would not repeat per node in the same way.

| model | GEMM nodes | GEMM share of dyn pkts | baseline | double_buffer | weight_stationary | auto before | auto now | best per shape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| basic | 3 | 75.2% | 14,136 | 13,644 (-3.5%) | 13,794 (-2.4%) | 13,644 (-3.5%) | 13,644 (-3.5%) | 13,644 (-3.5%) |
| layernorm_smoke | 1 | 66.7% | 4,712 | 4,548 (-3.5%) | 4,598 (-2.4%) | 4,548 (-3.5%) | 4,548 (-3.5%) | 4,548 (-3.5%) |
| alexnet_small@0.01 | 8 | 95.5% | 494,287 | 492,302 (-0.4%) | 328,679 (-33.5%) | 328,082 (-33.6%) | 328,082 (-33.6%) | 328,082 (-33.6%) |
| alexnet_small@0.125 | 8 | 91.8% | 2,914,368 | 2,605,728 (-10.6%) | 2,460,155 (-15.6%) | 2,491,461 (-14.5%) | 2,388,970 (-18.0%) | 2,388,970 (-18.0%) |
| vit_micro | 7 | 38.4% | 93,278 | 91,499 (-1.9%) | 91,907 (-1.5%) | 91,499 (-1.9%) | 91,499 (-1.9%) | 91,320 (-2.1%) |
| gpt2_mlp | 2 | 51.0% | 76,822 | 73,071 (-4.9%) | 74,625 (-2.9%) | 73,071 (-4.9%) | 73,071 (-4.9%) | 72,806 (-5.2%) |
| gpt2_attn | 6 | 38.8% | 64,104 | 63,600 (-0.8%) | 63,504 (-0.9%) | 63,600 (-0.8%) | 63,600 (-0.8%) | 63,504 (-0.9%) |
| gpt2_block | 8 | 44.8% | 140,926 | 136,671 (-3.0%) | 138,129 (-2.0%) | 136,671 (-3.0%) | 136,671 (-3.0%) | 136,310 (-3.3%) |

The rule change moves one model: `alexnet_small@0.125`, from an estimated 14.5% to 18.0% fewer GEMM cycles
than baseline. The other models have only `Mt = 1` shapes or multi-M shapes with one K tile, where the old and
new rule agree.

### 10.6 Other findings

- **`-O2`** (atalla-sim's flags, `default`): `double_buffer` computes correctly on 30 of 46 shapes; baseline
  and `weight_stationary` give wrong output on all 46. Same kind of result as sections 7 and 8, now across
  shapes; the per-shape list is in `shapes.md`.
- **`--golden`**: in 132 of 138 programs every register write matches the functional sim in order. In the
  other 6 (all three schedules of 40x20x100 and of 64x64x64) the first divergence is a `gemm.vv` result that
  differs in one lane's low bits (for example 1.3113e-06 against 1.3411e-06). The program output is the same
  as in the `default` run and matches NumPy within tolerance. Cause not investigated. All 138 also show the
  final-DRAM difference at 0x1e8340 and up that section 7 describes.
- **Packetizers** (`fsim_packetizers.py`, 138 programs): the legacy and compiler packetizers give
  bit-identical output on the functional sim for every program. The compiler packetizer's images have no
  illegal packet rows; every legacy image has some (14 or 15 of about 270 rows for 1x32x32). The `-O0`
  images atalla-sim ran all pass the legality audit.

### 10.7 Additional measurements and checks

**One model measured on the functional sim with the new rule** (counts, not cycles). `alexnet_small --scale
0.125` is the one model whose `auto` choices change. `bench/run_benchmark.py`, validate mode, chained inputs,
seed 42, legacy packetizer, compiler a9f5d529, functional sim d3bff9d, tree = 0cf6108's `gemm.py`; all four
runs pass the strict gate with final cosine 0.9999802 (`cycle_runs/sim_a7f2209_shapes/model_runs_functional.json`):

| schedule | dynamic packets | vs baseline | retired instructions |
|---|---:|---:|---:|
| baseline | 581,054 | | 681,163 |
| double_buffer | 518,062 | -10.8% | 615,441 |
| weight_stationary | 478,842 | -17.6% | 568,574 |
| auto (cycle rule) | 464,922 | -20.0% | 554,654 |

The byte rule was not run at this scale. Its choices (weight_stationary for conv1, double_buffer elsewhere) add
up to 492,518 dynamic packets (-15.2%) when the per-layer packets of the two runs above are combined; that
figure is derived, not measured. With the new rule `auto` reproduces the committed `sched-auto` baselines
exactly at the baseline configs: alexnet_small @0.01 60,056 dynamic packets and gpt2_block 48,708
(`docs/baselines-2026-11-29/DELTA.md` section 2).

**Checks over the 828 atalla-sim runs** (`summary.json`):

- Every run exited 0. All 690 `-O0` outputs match NumPy (lowest cosine 0.99998, on 1x10x512) and are
  bit-identical across schedules and machine configs for each shape. `--check` reports no dependency finding
  in any of them.
- `-O2`: the 16 shapes on which `double_buffer` is wrong are exactly the 16 with `N < 32` (the weight fetch
  that zero-pads a partial N tile); it is correct on all 30 shapes with `N >= 32`.
- Scratchpad DRAM bytes equal `gemm_traffic()` in 540 of the 690 `-O0` runs. The other 150 are shapes whose
  tile rows are not a multiple of the 8-byte DRAM burst, where atalla-sim counts whole bursts (1x10x40
  double_buffer: 1,584 against 1,576, one 20-byte C row loaded and stored as 24). On the functional sim the
  bytes equal the model in all 276 packetizer runs.
- Cycles follow tile counts, not exact dimensions, once a dimension exceeds one tile: 33x33x33 and 64x64x64
  cost the same 75,375 / 70,677 / 62,641 cycles, because the kernel always processes whole 32-row tiles.
- Packetizers, in numbers: legacy images have 14 to 18 violating rows of 268 to 310 (all "ALU.S slots > 1");
  compiler-packetizer images 0 of 439 to 518 rows. On the functional sim the compiler packetizer executes
  2.4 to 4.1 times as many dynamic packets as the legacy one for the same retired instructions (the count
  includes all-NOP rows).

**Generator fix found by this run.** `gen_gemm.py` wrote the padded A image as `a.npy` and the unpadded
operand as `A.npy`. On a case-insensitive filesystem (macOS default) these are one file, so every program
with K not a multiple of 32 read A at the wrong row stride: row 0 was right and the rest wrong (256x1x9:
cosine -0.06 on atalla-sim, while the functional-sim child, which reads `A.npy`, was correct). The images
are now `a_pad.npy` / `wt_pad.npy` (bd4bf11) and the matrix above was run after the fix. Sections 1, 7 and 8
used K = 32 and 128 and were not affected.

**Cost.** 5.9 hours of summed simulator wall time, 4 processes in parallel: about 80 minutes for the 138
fixed-schedule programs (5 runs each); the 46 `auto` programs (3 runs each) started as slots freed and
finished 9 minutes later. atalla-sim ran at
4,000 to 9,000 cycles per second per process (numpy fallback).

**Not done.** No whole-model cycle run and no RTL run. No `-O2` schedule comparison (only `double_buffer`
compiles correctly, and only for `N >= 32`). Ramulator and the AXI bus were not used (fixed 6-cycle DRAM). The
ELF-only shapes were simulated as `gemm.py` programs of the same logical shape; the ELF models themselves run
atalla-kernels' conv and matmul kernels, to which `ATALLA_GEMM_SCHEDULE` does not apply. `vit_micro`'s fused
attention (`atalla_sdpa`) is not a `gemm.py` program and is not in the matrix. Schedule mode
(`--mode schedule`) pads M and N to whole tiles before calling `gemm_c`; its shapes were not listed separately.
