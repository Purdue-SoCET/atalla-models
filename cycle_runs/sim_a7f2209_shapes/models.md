# ESTIMATE: per-model GEMM cycles by schedule

Not a measurement of a model run. Each GEMM node of the census is charged the cycles of the standalone
atalla-sim program of its shape (-O0, `default` config, seed-42 random inputs), summed per model. Non-GEMM
nodes are not included (no cycle numbers for them on this path), so the percentages are changes in GEMM
cycles only; `GEMM share of dyn pkts` (functional sim, baseline schedule) indicates how much of the model
that is. Each standalone program also carries its own start-up and halt drain.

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
