# bench/inference: benchmark the atalla-inference ELF path

Self-contained addition to the Software Benchmarking harness. It does not use
`atalla-graph/run_graph.py`, the in-tree compiler pin or the in-tree functional
simulator pin; it drives checkouts of the repos the other Atalla teams use and
ingests what they produce.

| File | Role | Needs |
|---|---|---|
| `run_inference_benchmark.py` | CLI. Checks repo SHAs, launches the stack runner, writes `config.json`, `summary.json`, `layers.csv` | Python 3.9+, git |
| `sb_stack_runner.py` | Builds the ELF with atalla-inference, runs it on the functional sim and atalla-sim with read-only observers, writes `raw/` | torch, numpy, pillow, the five checkouts |
| `sb_ingest.py` | `raw/` -> harness `summary.json` schema. Also a CLI: `python bench/inference/sb_ingest.py <run_dir>` re-ingests an existing run | standard library |
| `build_inference_readme.py` | README table for a directory of runs, plus the legacy-vs-ELF comparison | standard library, git (for `--rtl-repo`) |
| `tests/test_sb_ingest.py` | Parser / ingest tests on a committed fixture (a real `basic` run) | pytest |

## Quick start

```bash
# 1. checkouts at the verified set (docs/atalla_repo_map_2026-11-29.md section 8.1)
S=../inference-stack && mkdir -p $S
for r in atalla-inference:0707ac4 atalla-kernels:760e389 aihw-ppci-compiler:4830deaa \
         atalla-functional-sim:d3bff9d atalla-sim:42245aa atalla-training-datasets:c660570; do
  git clone git@github.itap.purdue.edu:SoCETOrganization/${r%%:*} $S/${r%%:*}
  git -C $S/${r%%:*} checkout --detach ${r##*:}
done

# 2. run (a Python with torch, numpy, pillow; --link-submodules symlinks the
#    checkouts into atalla-inference's empty submodule directories)
python bench/inference/run_inference_benchmark.py --stack-root $S --link-submodules --model basic
python bench/inference/run_inference_benchmark.py --stack-root $S --model alexnet_small --scale 0.01
python bench/inference/run_inference_benchmark.py --stack-root $S \
    --weights weights/shapes-low.pt --image tests/tri_wide.jpg --tag shapes-low-tri_wide

# 3. table
python bench/inference/build_inference_readme.py --baselines docs/baselines-inference \
    --legacy-run docs/baselines/alexnet_small__scale0.01-chained__20261104-1458

# tests (no toolchain needed)
python -m pytest -q bench/inference/tests
```

An initialised atalla-inference checkout (`git submodule update --init ...`)
works too: pass `--stack-root` pointing at a directory that has it, and give
the other roots as `--compiler-root <atalla-inference>/aihw-ppci-compiler`
etc. The CLI refuses to run when a checkout is not at the expected SHA
(`--expect none` or `--allow-sha-mismatch` to override; the mismatch is then
written to `summary.json.notes`).

Wall-clock on an Apple-silicon laptop, pure-Python atalla-sim with the
observers attached: `basic` about 30 s; `alexnet_small` scale 0.01 and the
shapes checkpoint take tens of minutes (about 4,000 simulated cycles per
second), so run them in the background.

Definitions, caveats and the measured results are in
`docs/inference_stack_benchmarks.md` and
`docs/baselines-inference-2026-11-29/README.md`.
