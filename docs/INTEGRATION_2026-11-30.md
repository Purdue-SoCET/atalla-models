# Integration of the three end-of-semester branches, 2026-11-30

Branch `close/fa26-final` (local, not pushed) = `close/fa26-wrapup` 6b9a8fe plus three `--no-ff` merges.
Compiler `atalla-arch` a9f5d529, functional sim `main` d3bff9d, Python `~/.venvs/atalla` (3.11.6), with
`ATALLA_COMPILER_PATH`, `ATALLA_SIM_PATH` and `PYTHONPATH` pointing at this worktree's submodules. Every
number below was measured on this branch unless a line says "recorded".

## 1. What merged

| Order | Branch (tip merged) | Merge commit | Brings |
|---|---|---|---|
| 1 | `close/size-push` 095fd28 (and 94281be, docs only, merged again as 094e2af) | e3aedec | GEMM partial-tile padding, buffer placement around the compiler's vector-spill band plus the compile-time guard, row softmax up to 1024 on the simulator, `--tokens/--dim/--hidden/--blocks`, `docs/size_limits_2026-11-29.md`, `docs/baselines-size-2026-11-29/` |
| 2 | `close/legal-packets` 94f8821 | 312532d | compiler packetizer as the default, per-image packet-legality audit, violation fails the strict gate, `docs/packet_legality.md`, `docs/baselines-2026-11-29-legal/` |
| 3 | `close/gemm-shapes` 412ec8f | b4a49e9 | 46-shape atalla-sim cycle study, `auto_schedule()` by calibrated cycle estimate, `cycle_runs/sim_a7f2209_shapes/` |

The three tips were checked again after the last run in this document. `close/size-push` had gained one
docs-only commit (94281be: independent rerun notes and a corrected `.in` file size in
`docs/size_limits_2026-11-29.md`); it was merged again as 094e2af. No code changed, so no suite was rerun
for it. The other two tips had not moved.

## 2. Conflicts and how they were resolved

Merge 1 was clean. No feature was dropped in merges 2 and 3.

| File | Conflict | Resolution |
|---|---|---|
| `atalla-graph/codegen/c_emitter.py` (merge 2) | `LayerEmission.__slots__`: size-push added `pad_crop`, legal-packets added `packetizer`, `packet_legality` | all three kept |
| `atalla-graph/codegen/c_emitter.py` (merge 2) | `compile_and_assemble`: size-push inserted `check_vector_spill_band` before the old packetizer branch; legal-packets replaced that branch with `assemble_asm` | `check_vector_spill_band(raw_s, emission.dram, tag)` runs first, then `assemble_asm(raw_s)` (compiler packetizer by default), then the audit |
| `atalla-graph/run_graph.py` (merge 2) | per-layer record: size-push added `host_compile_s`, `host_sim_s`, `host_*_cpu_s`; legal-packets added `packetizer`, `packet_rows_checked`, `packet_violating_rows`, `packet_rule_counts` | both groups kept |
| `bench/run_benchmark.py`, `docs/benchmark_metrics.md` (merge 2) | **both branches bumped `summary.json` to schema 1.2 with different field sets** (size: `model_size`, `host_*`; packets: `packetizer`, `packet_*`, `dyn_packets_non_nop`, `sched_packets_empty`) | the merged harness writes **schema 1.3 = the union**. The version table now has two `1.2` rows (told apart by the presence of `packetizer`) and a `1.3` row. Committed run folders were not rewritten: `docs/baselines-size-2026-11-29/` stays 1.1 / 1.2 (size), `docs/baselines-2026-11-29-legal/` stays 1.2 (packets) |
| `docs/gemm_schedule_cycle_study.md` (merge 3) | legal-packets and gemm-shapes both added a section 9 | both kept. Section 9 is the packet-legality / stall-row section; the per-shape study is **section 10** (10.1 to 10.7). References updated in `kernels/gemm.py`, `tests/kernels/test_gemm_schedule.py`, `cycle_sim/analyze_shapes.py`, `cycle_sim/shapes_2026-11-29.txt`, `cycle_runs/sim_a7f2209_shapes/model_runs_functional.json` |

Not conflicts, but found by the merged tests and fixed in a follow-up commit:

* `bench/inference/sb_ingest.py` had no `model_size` / `host_*` keys, so
  `bench/inference/tests/test_sb_ingest.py::test_harness_key_list_matches_run_benchmark` failed. It fails
  the same way on `close/size-push` 095fd28 alone (1 failed, 15 passed there). The ingest now writes the five
  keys as null (the ELF path does not measure them) and stamps schema 1.3.

`kernels/gemm.py`, `bench/inference/sb_ingest.py` (packet fields), `docs/STATUS_2026-11-29.md` and the test
files merged without textual conflict.

## 3. Tests

After each merge: `tests/kernels` and the pure-Python CI set.

| State | `tests/kernels` | CI set |
|---|---|---|
| after merge 1 (e3aedec) | 33 passed | 19 passed (`test_frontend_nosim.py`, `bench/test_run_benchmark.py`) |
| after merge 2 (312532d) | 42 passed | 21 passed on the same two files (`test_packet_legality_nosim.py`, which this merge adds to the CI set, was first run after merge 3) |
| after merge 3 (b4a49e9) | 44 passed | 36 passed (three files) |

Every suite on the merged tree (b4a49e9 for the emulator-backed suites; the bench suites after the ingest fix):

| Suite | Command | Result |
|---|---|---|
| Graph tests | `$PY -m pytest atalla-graph/tests -q` | 134 passed, 7 subtests passed, 504 s |
| Kernel tests | `$PY -m pytest tests/kernels -q`, run as three file shards | 44 passed (12 + 22 + 10) |
| CI set | `$PY -m pytest atalla-graph/tests/test_frontend_nosim.py bench/test_run_benchmark.py atalla-graph/tests/test_packet_legality_nosim.py -q` | 36 passed |
| Harness and ingest | `$PY -m pytest bench/test_run_benchmark.py bench/inference -q` | 22 passed (21 passed, 1 failed before the ingest fix) |
| Workbench API | `$PY -m pytest bench/ui/test_server.py -q` | 9 passed, 1 failed: `test_run_detail_log_artifact` (needs a gitignored `out/` directory; the same known failure as on `close/fa26-wrapup`) |
| Simulator unit tests | `cd functional_sim && $PY -m pytest tests/unit -q` | 77 passed |

No test or threshold was changed, except that the section number in one comment of
`tests/kernels/test_gemm_schedule.py` went from 9 to 10.

## 4. Model runs on the merged tree

`bench/run_benchmark.py --seed 42`, validate mode, chained inputs, default packetizer (compiler), strict gate
enforced, tree b4a49e9 clean. Run folders (without the gitignored `out/`):
`docs/baselines-2026-11-30-integration/`. The runs were written to a scratch directory and copied in, so
`out_root` / `command` paths in each `config.json` name that directory.

| Run | Strict | Violating packet rows | Static / dynamic packets | Retired instructions | Final cosine | Against the committed row |
|---|---|---|---|---|---|---|
| basic, strict-chained | pass | 0 of 2,535 | 2,535 / 6,342 | 3,255 | 1.0000000 | identical to `baselines-2026-11-29-legal` |
| layernorm_smoke, strict-chained | pass | 0 of 1,153 | 1,153 / 2,429 | 1,229 | 0.9999936 | identical |
| alexnet_small scale 0.01 | pass | 0 of 6,167 | 6,167 / 319,364 | 117,614 | 0.9999992 | identical |
| vit_micro, default SDPA | pass | 0 of 5,810 | 5,810 / 113,516 | 46,630 | 0.9999952 | identical |
| gpt2_mlp | pass | 0 of 1,919 | 1,919 / 77,472 | 30,154 | 0.9999980 | identical |
| gpt2_attn | pass | 0 of 4,605 | 4,605 / 77,043 | 31,163 | 0.9999986 | identical |
| gpt2_block | pass | 0 of 6,524 | 6,524 / 154,515 | 61,317 | 0.9999957 | identical |
| alexnet_small scale 0.125 | pass | 0 of 6,169 | 6,169 / 1,742,488 | 681,184 | 0.9999802 | no legal-packet row existed. Legacy row (`baselines-size-2026-11-29`, schema 1.1): 3,631 / 581,054 packets, 681,163 instructions, same SDMA bytes (1,912,808 / 301,396), same cosine and rel-L2 (0.006301) |
| gpt2_block N=64 D=64 | pass | 0 of 6,766 | 6,766 / 930,844 | 345,651 | 0.9999960 | no legal-packet row existed. Legacy row: 3,871 / 280,250 packets, 345,310 instructions, same SDMA bytes (998,528 / 360,448), same cosine and rel-L2 (0.002818) |

"Identical" means static packets, dynamic packets, packets that carry an instruction, retired instructions,
SDMA bytes loaded and written, final cosine and rel-L2 all equal the committed `summary.json`; the only
differing keys are `schema_version` (1.3) and the new `model_size`.

Larger sizes with legal packets on the merged tree: see section 4.1.

### 4.1 Largest sizes, legal packets

Same command and conditions as above (tree: the code of b4a49e9; `summary.json` records d8d4f51, a later
commit that changes only docs and `bench/inference/sb_ingest.py`). GELU is on the host by default in
`gpt2_block` (21 nodes on the simulator, 1 NumPy), as in the size sweep.

| Run | Strict | Violating packet rows | Static / dynamic packets | Packets that carry an instruction | Retired instructions | Final cosine | rel-L2 | CPU s compile + sim | Against `close/size-push` |
|---|---|---|---|---:|---:|---|---|---|---|
| alexnet_small scale 1.0 | pass | 0 of 6,169 | 6,169 / 82,919,890 | 31,663,830 | 32,542,694 | 0.9999650 | 0.008549 | 56 + 710 | identical to its compiler-packetizer row (`alexnet_small__legal-scale1.0`): packets, instructions, SDMA bytes 105,801,256 / 13,060,628, cosine |
| gpt2_block N=64, D=768, hidden 3072 | pass | 0 of 6,768 | 6,768 / 81,192,170 | 26,140,842 | 27,381,013 | 0.9999914 | 0.004152 | 25 + 691 | new with legal packets. Legacy row: 3,873 / 22,453,216 packets, 27,380,672 instructions; same SDMA bytes (90,198,144 / 30,007,296), cosine and rel-L2 |
| gpt2_block N=128, D=768, hidden 3072 | pass | 0 of 6,768 | 6,768 / 164,658,422 | 53,015,030 | 55,528,901 | 0.9999919 | 0.004025 | 21 + 1,150 | new with legal packets. Legacy row: 3,873 / 45,533,668 packets, 55,528,240 instructions; same SDMA bytes (182,862,080 / 60,850,176), cosine and rel-L2 |

So the size fixes and the legal packetizer coexist at the largest sizes the sweep reached: AlexNetSmall scale
1.0 and the GPT-2 block at width 768 both pass the unchanged strict gate with 0 packet-legality violations.
Not rerun on the merged tree: the rest of the size sweep (gpt2_block N=256 D=256 and N=1024 D=32, vit_micro
above 32x32, AlexNetSmall 0.25 to 0.75, GELU on the simulator at size, two-block stacks).

## 5. Does the new `auto` rule make the committed `sched-auto` rows stale? No.

`close/gemm-shapes` changed which schedule `ATALLA_GEMM_SCHEDULE=auto` picks (weight_stationary whenever a
GEMM has more than one M tile; before, only when it also moved no more DMA bytes). The four `sched-auto` rows
of `docs/baselines-2026-11-29-legal/` were produced with the old rule, so they were rerun on the merged tree:

| Model | Old rule, committed (static / dynamic / non-empty dynamic packets; retired; bytes loaded / written) | New rule, merged tree | Changed |
|---|---|---|---|
| basic | 2,574 / 6,171 / 2,878; 3,081; 7,296 / 640 | 2,574 / 6,171 / 2,878; 3,081; 7,296 / 640 | no |
| alexnet_small scale 0.01 | 6,656 / 226,124 / 70,556; 74,282; 92,462 / 9,128 | 6,656 / 226,124 / 70,556; 74,282; 92,462 / 9,128 | no |
| gpt2_attn | 4,683 / 76,701 / 27,912; 30,815; 77,824 / 30,720 | 4,683 / 76,701 / 27,912; 30,815; 77,824 / 30,720 | no |
| gpt2_block | 6,628 / 153,492 / 54,831; 60,343; 155,648 / 55,296 | 6,628 / 153,492 / 54,831; 60,343; 155,648 / 55,296 | no |

Final cosine is also equal in all four. This agrees with section 10.5 of the study: in these models every
GEMM has one M tile, or several M tiles and one K tile, where the two rules pick the same schedule.
`docs/baselines-2026-11-29-legal/DELTA.md` and the `sched-auto` figures in `docs/STATUS_2026-11-29.md` stand.

The rule does change alexnet_small at scale 0.125 (and above). That model under each schedule, legal packets,
merged tree (the legacy-packetizer version of this table is section 10.7 of the study):

| Schedule | Dynamic packets | vs baseline | Packets that carry an instruction | vs baseline | Retired instructions | vs baseline | SDMA bytes loaded / written |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 1,742,488 | | 659,816 | | 681,184 | | 1,912,808 / 301,396 |
| double_buffer | 1,667,827 | -4.3% | 599,943 | -9.1% | 615,462 | -9.6% | 1,684,540 / 110,632 |
| weight_stationary | 1,535,055 | -11.9% | 553,733 | -16.1% | 568,595 | -16.5% | 1,750,552 / 301,396 |
| auto (new rule) | 1,521,243 | -12.7% | 539,747 | -18.2% | 554,675 | -18.6% | 1,719,532 / 270,376 |

All four pass strict with cosine 0.9999802 and 0 violating packet rows. These are functional-simulator
counts, not cycles. The old rule was not run on this model under legal packets (it no longer exists in the
tree), so there is no measured old-versus-new pair for it; the study's estimate is 14.5% against 18.0% fewer
GEMM cycles.

## 6. Numbers that differ from the per-branch reports

| Item | Per-branch report | Merged state |
|---|---|---|
| `summary.json` schema | 1.2 on `close/size-push` and 1.2 on `close/legal-packets`, different fields | 1.3 (union) |
| Study section for the 46-shape matrix | section 9 (`close/gemm-shapes`) | section 10 |
| Graph tests | 132 (`close/legal-packets`, `docs/ENVIRONMENT.md`) | 134 |
| Kernel tests | 37 (`close/legal-packets`); 33 after merging `close/size-push` alone | 44 |
| CI set | 34 (`close/legal-packets`) | 36 |
| `bench/inference` tests | 1 failed, 15 passed on `close/size-push` | 16 passed (22 with `bench/test_run_benchmark.py`) |
| alexnet_small 0.125 schedule table (study 10.7, legacy packetizer) | dynamic packets 581,054 / 518,062 / 478,842 / 464,922; retired 681,163 / 615,441 / 568,574 / 554,654 | with the default (legal) packetizer: 1,742,488 / 1,667,827 / 1,535,055 / 1,521,243; retired 681,184 / 615,462 / 568,595 / 554,675 (21 more in each); SDMA bytes equal |
| Default packetizer for the size sweep | legacy (size-push ran before the default changed) | compiler; AlexNetSmall 1.0 and gpt2_block N=64 / N=128 at D=768 rerun here with legal packets (section 4.1) |
| Requirement count (`docs/STATUS_2026-11-29.md` section 4) | 13 delivered / 5 partial / 6 not delivered | 14 / 5 / 5 (row 17 delivered, row 18 partial) |

No functional-simulator count, cosine or cycle count reported by a branch changed in the merge.

## 7. Not done

* The full 40-run rebaseline was not repeated on the merged tree. Eleven of its configurations were rerun
  (section 4 and 5) and are identical.
* `./run_kernel_tests.sh` (the shell wrapper) and the compiler's own test suite were not run.
* The single-program schedule mode (`--mode schedule --verify-schedule`) and the training schedule were not
  rerun as commands; they are covered only as far as `atalla-graph/tests` covers them.
* Nothing was rerun on atalla-sim: the 46-shape matrix, the stall-row experiment and the `basic` single
  program are recorded from their branches. Checked instead: `kernels/gemm.py` is untouched by
  `close/size-push` (its padding is in the DRAM image, `codegen/c_emitter.py`), and `gemm_c()` on the merged
  tree returns byte-identical C to `close/gemm-shapes` for all 46 shapes x (baseline, double_buffer,
  weight_stationary, auto), 184 sources, so the committed cycle table still describes the merged kernel.
* The legacy and `compiler-compact` packetizer rows, the flash-SDPA and GELU-on-emulator configurations and
  the workbook were not regenerated.
* Whole-model cycles on the ELF path and the RTL cross-check quoted in `docs/STATUS_2026-11-29.md` come from
  other repositories and were not reproduced here.
* Nothing was pushed and no pull request was opened.
