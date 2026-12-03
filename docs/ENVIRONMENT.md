# Environment setup (verified recipe)

Written on 2026-11-04 and re-checked on 2026-11-29 on branch `close/fa26-wrapup` (compiler `a9f5d529`,
functional_sim `d3bff9d`) on macOS (Darwin 25). Test counts in section 4 are from the 2026-11-29 run on that
branch. Packet and instruction counts in the section 3 example comments are from the 2026-11-04 pins; current
values are in `docs/baselines-2026-11-29/`.

## 1. Clone with submodules (ITaP URLs, ssh)

The compiler and simulator moved to Purdue's GitHub Enterprise in Oct 2026. `atalla-models` itself stays on
github.com. You need a Purdue login (and an ssh key registered there) for the submodules.

```bash
git clone git@github.com:Purdue-SoCET/atalla-models.git
cd atalla-models
                               # stay on main (robert has the same tree; inference-dev pins an older toolchain)
git submodule update --init    # NOT --remote (see gotchas); --recursive is not needed
git submodule status
#  a9f5d529f1665e78581533acaaa90c01012537ed aihw-ppci-compiler (atalla-arch tip, 2026-11-28)
#  d3bff9db335eee6ff8e3c2bcd352f5d5d041db3c functional_sim (main tip, 2026-11-11)
# (pins bumped 2026-11-29 from 351b5fab / f159f0d; docs/experiments/pin_bump_2026-11-29.md)
```

`.gitmodules` on `main`:

| Submodule | URL | Branch |
|---|---|---|
| `aihw-ppci-compiler` | `org-726@github.itap.purdue.edu:SoCETOrganization/aihw-ppci-compiler.git` | `atalla-arch` |
| `functional_sim` | `org-726@github.itap.purdue.edu:SoCETOrganization/atalla-functional-sim.git` | `main` |

If ssh to `github.itap.purdue.edu` is refused, add your key at the ITaP GitHub (Settings -> SSH keys) and test
with `ssh -T git@github.itap.purdue.edu`. The `org-726@` user in the URL is what the org's deploy settings
hand out; plain `git@` also works for a personal key.

## 2. Python 3.11 virtualenv

Homebrew's `python@3.14` is on `PATH` on this machine and **does not work** (`torch` has no 3.14 wheel, and
`atalla_cc` is `#!/usr/bin/env python3`, so it would pick 3.14 and fail with `No module named ppci`).
Use a dedicated 3.11 venv:

```bash
python3.11 -m venv ~/.venvs/atalla
~/.venvs/atalla/bin/python -m pip install --upgrade pip
~/.venvs/atalla/bin/python -m pip install torch numpy pytest pydot openpyxl
~/.venvs/atalla/bin/python -m pip install -e aihw-ppci-compiler     # editable ppci; never -r requirements.txt
```

Verified versions in `~/.venvs/atalla/bin/python` (3.11.6): torch 2.15.0, numpy 2.4.6,
pytest 9.2.0, pydot 4.0.1, openpyxl 3.1.5, ppci 0.5.9 (editable from `aihw-ppci-compiler/`).

Do **not** `pip install -r aihw-ppci-compiler/requirements.txt`: it pins old tooling that conflicts with the
venv and is not needed to run `atalla_cc`.

Convenience: `export PY=~/.venvs/atalla/bin/python`, or `source ~/.venvs/atalla/bin/activate` so that bare
`python3` (and therefore `atalla_cc`) resolves to the venv.

## 3. The three canonical commands

All from `atalla-graph/`; outputs go under `out/<name>/` (gitignored). Numbers are from this session.

```bash
cd atalla-graph
PY=~/.venvs/atalla/bin/python

# (a) validate: per-node emulator run, chained inputs, final output vs PyTorch
$PY run_graph.py --model basic --mode validate --out-dir out/graph --metrics-json out/graph/m.json
#   -> 10 emulated layers, final cos = 1.000000, ~7 s wall

# (b) schedule: static DRAM allocation + sequential C schedule (no emulator)
$PY run_graph.py --model basic --mode schedule --out-dir out/sched
#   -> out/sched/graph_schedule.c, out/sched/dram.bin

# (c) training: forward + MSE loss + backward graph, gradients validated on the emulator
$PY run_graph.py --model basic --mode validate --training --out-dir out/train
#   -> 51 nodes: 24 emulated, 0 numpy, 18 passthrough (all layout-only); prediction cos = 1.000000;
#      loss emu 0.80859 vs ref 0.81361 (rel_l2 0.0062); 6 gradients compared, rel_l2 0.0035-0.0057,
#      lowest cos 0.999989 (re-measured 2026-11-29; the earlier "worst cos = 1.000000" came from
#      reference values being copied into alias/cast nodes, see docs/schedule_verify_relu3.md)
```

Every run prints a `COVERAGE` line (also with `--quiet`): emulated / host NumPy / skipped /
passthrough, with passthrough split into layout-only and PyTorch-reference. `--strict-coverage`
(alias `--no-passthrough`) exits 3 if any operator is not executed on the simulator.

Useful flags: `--quiet`, `--validate-inputs {chained,oracle}`, `--relaxed-end` (the strict end-to-end gate is
the default; `--strict-end` is accepted as a no-op), `--layer-metrics-csv PATH`,
`--export-kernel-bundle DIR`, `--all-gradient-losses`, `--scale` (AlexNetSmall channel scale), `--seed`
(default 0; the committed baselines use 42), `--overrides FILE`, `--progress-jsonl FILE`.

Registered models: `basic`, `alexnet_small`, `layernorm_smoke`, `vit_micro`, `gpt2_mlp`, `gpt2_attn`,
`gpt2_block`. All seven validate at these pins (`docs/baselines-2026-11-29/README.md`).

Things that look like failures but are documented behaviour:

* The strict end-to-end gate (cos >= 0.999, rel-L2 <= 0.02, rel-max <= 0.05) is enforced by default and a
  miss exits 1. `--relaxed-end` turns a strict miss with cos > 0.95 into `RELAXED PASS` (exit 0).
* `--verify-schedule` gates on graph outputs; an intermediate over a threshold prints as `WARNING`
  (`--strict-intermediates` makes it fatal). See `docs/schedule_verify_relu3.md`.
* `alexnet_small` baselines use `--scale 0.01`. With the max-pool fix it passes strict at 0.02, 0.05 and
  0.125 (re-measured on this branch) and at 0.25 and 0.5 (measured on `close/maxpool`); scale 1.0 fails strict
  at `conv2d_3` (rel-L2 0.043785 at the output; `docs/maxpool_multichannel_fix.md`).

The benchmark harness wraps (a) with provenance and writes `docs/baselines/<model>__<config>__<stamp>/`
and the workbook: `bench/run_benchmark.py`, `bench/build_workbook.py` (`summary.json` schema and field
table in `docs/benchmark_metrics.md`).

## 4. Tests

| Suite | Command (from repo root) | Needs | Measured |
|---|---|---|---|
| front-end, harness schema, packet-legality logic (no toolchain) | `$PY -m pytest atalla-graph/tests/test_frontend_nosim.py atalla-graph/tests/test_packet_legality_nosim.py bench/test_run_benchmark.py -q` | torch, numpy (no submodules) | **36 passed on `close/fa26-final` (2026-11-30); 34 on `close/legal-packets`**; **39 once main is merged into `atalla-linalg-kernels` (2026-12-03; the 3 extra are the max-pool-with-indices cases in `test_frontend_nosim.py`)**; this is what CI runs (`.github/workflows/tests.yml`) |
| graph capture, backward graph, overrides | `$PY -m pytest atalla-graph/tests -q` | torch + `functional_sim` submodule (`run_graph.py` imports the sim at module load; without it collection fails with `ModuleNotFoundError: No module named 'src'`); `test_overrides_inspect.py` also runs the compiler and emulator | **134 passed (+7 subtests) in 8.4 minutes on `close/fa26-final` (2026-11-30)**; before the merge: **132 passed (+7 subtests) in about 12 to 15 minutes on a loaded machine** (131 measured at d010f6b and again at 063bfae on `close/legal-packets`, plus one pure-Python PASS-line test added after; includes `test_packet_legality_models.py`: all seven models strict and RTL-legal by default, plus the single-program schedule; capture, backward graphs, overrides, max-pool, verdict, schedule adapters, coverage and gate) |
| standalone kernels | `$PY -m pytest tests/kernels -q` or `./run_kernel_tests.sh [avgpool]` | compiler + sim submodules | **44 passed on `close/fa26-final` (2026-11-30; three shards of about 1.5 minutes)**; before the merge: **37 passed in about 4 minutes** (d010f6b; includes `test_packet_legality.py`: negative cases, pin-bump tripwire, three packetizers on one GEMM) |
| workbench API | `$PY -m pytest bench/ui/test_server.py -q` | fastapi, httpx; run folders with their gitignored `out/` directories | 9 passed, 1 failed in a fresh checkout (same on `close/fa26-final`): `test_run_detail_log_artifact` needs `docs/baselines/<run>/out/matmul.c`, and `out/` is gitignored. Side effect: the file rewrites the tracked `output/Atalla_Benchmarking_Tracker.xlsx` and creates `output/runs/` |
| simulator unit tests | `cd functional_sim && PYTHONPATH=$PWD/../aihw-ppci-compiler $PY -m pytest tests/unit -q` | compiler on `PYTHONPATH` | **77 passed** (sim `d3bff9d`) |
| compiler's own suite | `cd aihw-ppci-compiler && $PY -m pytest test -q` | - | not measured |

`tests/kernels` resolves the toolchain through `tests/kernels/_paths.py`: `ATALLA_COMPILER_PATH` and
`ATALLA_SIM_PATH` if set, else the in-repo submodules. It runs `atalla_cc -p -S` (compiler packetizer),
checks for stack spills in the loop body, assembles with `functional_sim/build_compiler.py --prepacked`,
runs `functional_sim/run.py`, and diffs against a BF16 NumPy golden.

## 5. Environment variables

| Variable | Read by | Meaning |
|---|---|---|
| `ATALLA_SIM_PATH` | `atalla-graph/codegen/c_emitter.py`, `tests/kernels/_paths.py` | functional_sim checkout (default: `<repo>/functional_sim`) |
| `ATALLA_COMPILER_PATH` | `atalla-graph/codegen/c_emitter.py`, `tests/kernels/_paths.py` | aihw-ppci-compiler checkout (default: `<repo>/aihw-ppci-compiler`). The graph path puts it on `PYTHONPATH` for the `python -m ppci atalla_cc` subprocess, so it overrides an editable `ppci` install |
| `PYTHONPATH=<compiler>` | `functional_sim/tests/unit` | the sim's tests import `ppci` |
| `ATALLA_PACKETIZER` | `atalla-graph/codegen/packet_legality.py` | `compiler` (default: the compiler's packetizer, RTL-legal, audited), `compiler-compact` (same without the all-NOP latency rows) or `legacy` (sim `schedule_program`; not RTL-legal, the run is stamped `packet_rtl_legal: false`). `docs/packet_legality.md` |
| `ATALLA_PACKET_AUDIT` | `atalla-graph/codegen/c_emitter.py` | `0` skips the per-image packet audit; a default run then fails the strict verdict as unaudited |
| `ATALLA_KERNEL_SOURCE` | `atalla-graph/kernels/common.py`, `atalla-graph/graph/overrides.py` | `generated` (default: Python-generated C with literal dimensions; what every baseline in `docs/` was measured with) or `runtime` (the standalone runtime-configured `.c` kernels from `atalla-linalg-kernels`: add, mul, relu, GEMM, row softmax, LayerNorm read their shapes from config memory; graph MaxPool2d uses `pooling_nchw_max.c`, GELU uses `gelu_piecewise.c`, chained validate raises on a node with no kernel; validate mode only). `gemm.c` pushes weight rows last-to-first and ignores `ATALLA_GEMM_LWVI_ORDER` |
| `ATALLA_GEMM_SCHEDULE` | `atalla-graph/kernels/gemm.py` | `baseline` (default), `double_buffer`, `weight_stationary` or `auto` (picks per GEMM shape; `docs/gemm_schedule_cycle_study.md`) |
| `ATALLA_GEMM_LWVI_ORDER` | `atalla-graph/kernels/gemm.py` | `last` (default: weight rows pushed last-to-first, required by the pinned sim) or `first` (legacy order for a functional sim older than `30d9f2c`) |
| `ATALLA_STRIP_NOP_PACKET_ROWS`, `ATALLA_FUNCTIONAL_SCHED_LATENCY` | `functional_sim/build_compiler.py` | set to `0` / `1` by `tests/kernels` for deterministic packing |
| `FUNCTIONAL_SIM_GEMM_TRACE_FILE` | `functional_sim/src/functional_sim.py` | append GEMM traces as JSON lines (debugging) |

## 6. Gotchas

* **Never `git submodule update --remote`.** It moves the pins to whatever the ITaP branch heads are; the
  pipeline is validated against the pins in `git submodule status`. Use `--init` only.
* **Nested `aihw-ppci-compiler/functional_sim/`** exists (the compiler repo carries its own sim reference)
  but this repo uses the top-level `functional_sim/`. `_paths.py` falls back to the nested copy only if the
  top-level one is missing.
* **`gh` needs a Purdue login for ITaP.** `gh auth status` here shows github.com only; for ITaP use
  `gh auth login --hostname github.itap.purdue.edu` or plain `git` over ssh.
* **Old pin `ef513d0b` ("not our ref").** Before 2026-11-16 `main` pinned functional_sim `ef513d0b`, a
  commit that exists only on the pre-ITaP github.com remote, so `git submodule update` failed. `main` has pinned
  ITaP commits since then and a fresh clone works. Branches that still carry the old pair (`atalla-linalg-kernels`,
  `sparsity`: compiler `fda49604`, sim `ef513d0`) still fail the same way.
* **Existing checkout from before the ITaP move.** If `git submodule status` shows a leading `+` or the
  submodule remotes still point at github.com, run `git submodule sync && git submodule update --init`.
  A run from a checkout whose submodules are not at the pins does not reproduce `docs/baselines-2026-11-29`.
* **`atalla_cc` and PATH.** The script uses `#!/usr/bin/env python3`; outside an activated venv call it as
  `$PY aihw-ppci-compiler/atalla_cc ...`. The graph path avoids the script entirely
  (`python -m ppci atalla_cc -m atalla -S`).
* **Weight-load order.** Since the `a9f5d529` / `d3bff9d` pins `lw.vi` shifts each vector in at systolic
  column 0 and nothing resets the buffer. `atalla-graph/kernels/gemm.py` pushes rows last-to-first to match.
  The kernel and the pins must move together (old kernel on new pins: basic cosine 0.42).
* **No `while (i >= 0)` count-down loops.** The functional sim compares `blt.s`/`bge.s` operands unsigned, so
  the loop never exits. Use `int i = n; while (i > 0) { i = i - 1; ... }`
  (`docs/experiments/signed_branch_countdown_repro.md`).
* **In-process `ppci`.** `functional_sim/build_compiler.py` imports `ppci.arch.atalla.packetizer` in the
  calling process for `--packetize` and for the default graph-path packetizer. If the venv's editable `ppci` points at a
  different checkout, export `PYTHONPATH=<repo>/aihw-ppci-compiler` (the graph path pins it itself and
  raises on a mismatch).
* **Never commit `out/`, `*.in`, `.DS_Store`.** `.gitignore` covers them.
* `timeout(1)` is not on macOS by default; use `gtimeout` from coreutils if you want to bound a run.
