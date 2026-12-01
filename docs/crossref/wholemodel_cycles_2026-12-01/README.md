# Whole-model cycles with and without the GEMM schedule selector (2026-12-01)

Every per-layer program the graph compiler emits (`run_graph.py --mode validate`, seed 42, AlexNetSmall `--scale 0.01`, compiler packetizer) run on atalla-sim a7f2209 (default config, fixed 6-cycle DRAM) through `cycle_sim/run_in_image.py`, with `ATALLA_GEMM_SCHEDULE=baseline` and `=auto`; cycles summed per model. All 14 graph runs pass the strict gate.

| Model | Layers | Baseline | Auto | Change |
|---|---:|---:|---:|---:|
| AlexNetSmall | 21 | 523,107 | 356,902 | -31.8% |
| GPT-2 MLP | 6 | 141,696 | 137,945 | -2.6% |
| basic | 10 | 20,979 | 20,487 | -2.3% |
| LayerNorm smoke | 3 | 8,440 | 8,276 | -1.9% |
| GPT-2 block | 21 | 292,240 | 287,985 | -1.5% |
| ViT Micro | 19 | 220,815 | 219,036 | -0.8% |
| GPT-2 attention | 15 | 150,544 | 150,040 | -0.3% |

AlexNetSmall GEMM and convolution layers alone: 494,287 -> 328,082 (-33.6%), matching the earlier standalone-GEMM estimate (-34%).

Verification: an independent re-run of all 42 AlexNetSmall layer programs matched every count; non-GEMM layer images are byte-identical between schedules; cycle counts do not change with oracle vs chained inputs.

Caveats:
- Sum of separate per-layer programs, each with cold caches; activations pass between layers through the host.
- The graph path unrolls convolution patches (im2col) on the host, so this AlexNetSmall total excludes the on-device unrolling that is 68% of the ELF path's 4.77M cycles.
- GELU (GPT-2 MLP and block) and ViT attention run on host and are not counted.

Files: `L_<model>_<schedule>.cycles.tsv` (layer, cycles); `job.sh` and `runlayers.sh` (local paths).

## Sequence-length scaling (GPT-2 block, width 32)

`job2.sh <tokens> <schedule>` with `--tokens 128` / `256`; per-layer cycles in `tok_layers.tsv`. All four runs pass the strict gate.

| Tokens | Baseline | Auto | Change | Matmul layers only |
|---:|---:|---:|---:|---:|
| 32 | 292,240 | 287,985 | -1.5% | -3.0% |
| 128 | 1,666,567 | 1,488,537 | -10.7% | -23.7% |
| 256 | 4,762,851 | 4,189,537 | -12.0% | -27.5% |

At 32 tokens every GEMM is one 32-row tile tall, so weight_stationary has no reuse; the gain grows with rows. Non-GEMM layers are about 55% of the block's cycles and are unchanged.
