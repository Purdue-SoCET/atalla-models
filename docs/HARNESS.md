# Unified benchmark harness

`bench/atalla_bench.py` runs a model through a graph-compilation path onto one or more
simulators and records each (path, target) pair as an ordinary run directory with a
`summary.json` (schema 1.4, `docs/benchmark_metrics.md`).

This file is completed in the last build step; `bench/atalla_bench.py matrix` and
`bench/atalla_bench.py doctor` print what is implemented and usable.
