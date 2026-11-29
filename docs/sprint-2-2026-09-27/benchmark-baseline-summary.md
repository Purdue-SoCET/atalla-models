# Benchmark baseline capture — 2026-09-27

## Scope and provenance

These are **functional-simulator structural metrics** captured with the current `atalla-graph` path. They are not hardware-cycle, RTL, or silicon measurements. The regression capture uses `torch.manual_seed(42)` and `numpy.random.seed(42)` and writes both oracle and chained JSON files.

- Capture command: `python scripts/capture_regression_baselines.py`
- Chained end-to-end confirmation: `python run_graph.py --model <model> --mode validate --validate-inputs chained`
- Root / atalla-graph revision: `28d1421`; functional simulator: `ef513d0`; AtallaC compiler: `fda49604`. Record the local `git status` separately; this workspace may contain uncommitted changes.
- Artifacts: `atalla-graph/out/regression_baselines/` and `docs/sprint-2-2026-09-27/evidence/`

## Current chained baselines

| Model/configuration | Graph nodes / emulated / NumPy / passthrough | End-to-end output | Structural metrics | Qualification |
|---|---:|---|---|---|
| AlexNetSmall, `scale=0.01`, 32x32, 10 classes | 42 / 21 / 0 / 4 | strict pass; cosine 0.999999; relative L2 0.001287; relative max 0.002392 | 106,928 B total traffic; 3,534,840 FLOPs; AI 33.058; static slot efficiency 0.2778; dynamic slot efficiency 0.2820 | A usable current functional baseline. |
| ViT-Micro, `dim=32`, `n_tokens=32`, one encoder block | 48 / 18 / 3 / 7 | relaxed result; cosine 0.999995; relative L2 0.003127; relative max 0.003289 | 154,176 B total traffic; 771,805 FLOPs; AI 5.006; static slot efficiency 0.2784; dynamic slot efficiency 0.2893 | Not a full target-execution baseline: SDPA, 32x64 Add, and GELU use NumPy. |

## Comparison to the Spring 2026 final report

The final report's Table 7 gives historical functional-simulator summaries:

| Model | Historical coverage | Historical cosine | Historical AI | Historical slot efficiency |
|---|---:|---:|---:|---:|
| AlexNetSmall, `scale=1` | 42 / 21 simulated / 0 NumPy | 0.9999 | 33.1 | 0.278 |
| ViT-Micro, `dim=32`, `n_tokens=32` | 48 / 20 simulated / 1 NumPy | 0.978 | 3.6 | 0.279 |

Do **not** compare the AlexNet rows as a performance change: the current regression script uses `scale=0.01`, whereas the report's table uses `scale=1`. The ViT shape is the same, but fallback coverage has changed; resolve that first before treating the two rows as comparable evidence of an optimization or regression.

## Next baseline work

1. Create a `scale=1` AlexNet capture with a recorded model/target revision if it remains practical on the accepted target.
2. Restore or explicitly document the current SDPA, Add, and GELU target paths for ViT-Micro.
3. Keep oracle and chained outputs together, then add the same workload to a timing/RTL adapter before reporting cycles or stalls.
