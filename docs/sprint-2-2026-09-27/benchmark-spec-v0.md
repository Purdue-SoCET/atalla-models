# Atalla benchmark specification v0

**Owner:** Software Benchmarking  
**Scope:** functional-simulator baseline first; timing/RTL comparison only after the same workload can execute through a validated timing adapter.

## 1. What every benchmark run must record

### Correctness and coverage

| Metric | Definition | Use |
|---|---|---|
| Final chained cosine | Cosine similarity between the final chained emulator output and BF16 PyTorch reference | Quick directional check; never use alone. |
| Final relative L2 | `||out-ref||_2 / ||ref||_2` | Primary accumulated-error measure. |
| Final relative max error | `max(abs(out-ref)) / max(abs(ref))` | Catches a bad individual value. |
| Per-node error | cosine, max absolute error, RMSE, relative L2 | Localizes drift before it propagates. |
| Target coverage | total FX nodes, emulator nodes, NumPy/reference nodes, passthrough nodes | Prevents a nominal model pass from hiding host execution. |
| Fallback manifest | node name, op, shape, fallback reason, and target configuration | Required for every reference/host result. |

For the current functional path, keep the existing chained strict gate as a starting rule: cosine >= 0.999, relative L2 <= 0.02, and relative max <= 0.05. A target-execution benchmark must also have **zero unapproved compute fallbacks**. Oracle runs stay in the record for kernel isolation, but cannot be used as end-to-end proof.

### Structural execution and data movement

| Metric | Definition | Use |
|---|---|---|
| Scheduled packets / slots filled | Static packet layout after `build_compiler` scheduling | Compares instruction density and empty-packet removal. |
| Retired packets / instructions | Functional-simulator dynamic counters | Relative issue-work proxy only. |
| Static and dynamic slot efficiency | Filled VLIW slots divided by available slots | Identifies packing headroom; not throughput. |
| Bytes loaded / written | SDMA DDR-to-scratchpad loads and stores; retain SP0/SP1 split | Measures movement and reuse hypotheses. |
| FLOPs and arithmetic intensity | Model work counters / (loads + stores) | Compares work per measured memory byte. |
| Tile geometry | M/N/K, tile counts, conv or attention shape, layout | Makes a schedule comparison reproducible. |
| Retired operation mix | branch, SDMA, scalar, vector, systolic, move/convert counters | Explains where a changed packet count came from. |

### Provenance and future timing fields

Every run records model name, shape, dtype, seed, input mode (`chained` or `oracle`), compiler and simulator flags, `ATALLA_SDPA_FLASH`, root/submodule revisions, generated C/assembly/image paths, and the exact target backend. When a timing/RTL adapter is validated, add cycles, stall cycles by cause, unit utilization, and peak memory occupancy. Do **not** label packets, slot efficiency, or emulator elapsed time as cycles before then.

## 2. Re-baselining results — September 27, 2026

The baseline script exists in `atalla-graph/scripts/capture_regression_baselines.py`; it fixes Torch and NumPy seeds to 42 and writes oracle plus chained JSON. The table below uses fresh chained runs.

| Configuration | Target coverage | End-to-end result | Structural result | Decision |
|---|---:|---|---|---|
| **AlexNetSmall**, `scale=0.01`, input `1x3x32x32` | 42 nodes; 21 emulator; 0 NumPy; 4 passthrough | **Strict pass:** cosine 0.999999; relative L2 0.001287; relative max 0.002392 | 106,928 B traffic; 3,534,840 FLOPs; AI 33.058; 4,225 scheduled packets; static / dynamic slot efficiency 0.2778 / 0.2820 | Current CNN regression baseline. |
| **ViT-Micro**, `B=1,N=32,D=32`, default flash flag `0` | 48 nodes; 18 emulator; 3 NumPy; 7 passthrough | relaxed result: cosine 0.999995; relative L2 0.003127; relative max 0.003289 | 154,176 B traffic; 771,805 FLOPs; AI 5.006; 3,915 scheduled packets; static / dynamic slot efficiency 0.2784 / 0.2893 | Correctness reference only; not a full target-execution baseline. |
| **ViT-Micro**, `B=1,N=32,D=32`, `ATALLA_SDPA_FLASH=1` | 48 nodes; 19 emulator; 2 NumPy; 7 passthrough | relaxed result: cosine 0.981641; relative L2 0.191645; relative max 0.170230 | 289,408 B traffic; 1,082,053 FLOPs; AI 3.739; static / dynamic slot efficiency 0.2792 / 0.2805 | **Failing hardware-path reproducer.** SDPA itself reaches cosine 0.250269 and propagates error. |

The Spring final report's Table 7 is historical context, not a direct comparison: it reports AlexNetSmall at `scale=1` (cosine 0.9999, AI 33.1, slot efficiency 0.278) and ViT-Micro (cosine 0.978, AI 3.6, slot efficiency 0.279). The current AlexNet baseline uses `scale=0.01`; current ViT fallback coverage also differs.

## 3. Model audit and workload ladder

| Tier | Exact workload | Why it is in the suite | Current readiness / exit criterion |
|---|---|---|---|
| Regression guard | `BasicModule`, `1x32` | Fast GEMM/add/ReLU sanity check for compiler, image, and simulator interfaces | Ready; preserve its strict chained pass. |
| CNN baseline | AlexNetSmall `scale=0.01`, `1x3x32x32` | Existing full graph with conv, ReLU, max pool, linear, and add | Ready and strict-passing. |
| CNN expansion | AlexNetSmall `scale=0.125`, then `0.25`, still `1x3x32x32` | Adds multi-tile channels and wider fully connected layers without changing the supported topology | Next CNN step. Require a memory-layout manifest and no new fallback. |
| CNN stretch | Full torchvision AlexNet, `1x3x224x224` | Relevant deployment-shaped model | **Not ready.** Current runner does not expose it; full AlexNet contains grouped convolutions and adaptive average pooling. The planner currently does not model conv groups, adaptive average pooling is a NumPy path, and max pool has a width-32 functional limitation. Do not claim this as a target-execution benchmark yet. |
| Transformer baseline | ViT-Micro `B=1,N=32,D=32` | Covers LayerNorm, Q/K/V projections, attention, residual add, FFN, and GELU | Use default-flash run for reference behavior; treat flash-enabled failure as the first attention-kernel bug to isolate. |
| Transformer expansion | ViT-Micro `B=1,N=32,D=64` followed by `N=64,D=32` | Separates multi-tile projection/FFN pressure from multi-tile attention pressure | Partial only: current flash SDPA is fixed to `B=N=D=1/32/32`; larger attention must report fallback until parameterized. |
| GPT-2 block A | **GPT-2-style MLP block:** `x[1,32,32] → LayerNorm(32) → Linear(32,128) → GELU → Linear(128,32) → residual Add` | A controlled multi-tile FFN with the actual GPT-2 4x expansion pattern | First GPT target. Requires target GELU and 32x128 Add/FFN coverage. |
| GPT-2 block B | **Causal attention block:** `x[1,32,32] → LayerNorm → Q/K/V Linear(32,32) → causal masked SDPA → output Linear → residual Add` | Isolates GPT-2-specific causal attention from the FFN | Diagnostic only until causal masking and the `N=D=32` flash kernel pass chained validation. Current `AtallaSdpa` is non-causal. |
| GPT-2 block C | One complete `B=1,T=32,H=32,Hff=128` GPT-2-style block: A + B | End-to-end representation of the core transformer block | Stretch after Blocks A and B have target coverage and strict chained checks. |
| Sparse case | 2:4 structured sparse GEMM / linear microbenchmark, `M=N=K=128` | Measures a defined sparsity format before claiming sparse-model support | Only activate with an agreed compiler/ISA/RTL format. MoE and unstructured sparsity are out of current scope. |

## 4. Functional-simulator limitation register

| Limitation | Evidence / impact | Benchmark rule |
|---|---|---|
| No cycle timing, stalls, contention, or exact unit latency | Packet count and slot efficiency are structural proxies; emulator elapsed time is host-time dependent | Never report packets as cycles or utilization as throughput. Use a timing/RTL adapter for those metrics. |
| Traffic is incomplete | Current bytes cover SDMA DDR-to-scratchpad movement, not all scratchpad-to-register movement | State the traffic domain beside every byte/AI result. |
| Host fallbacks can hide target gaps | Default ViT baseline achieves strong output similarity with SDPA, 32x64 Add, and GELU on NumPy | Pair every accuracy result with target coverage and fallback manifest. |
| Flash SDPA is shape- and flag-gated | It only attempts `B=1,N=32,D=32` with `ATALLA_SDPA_FLASH=1`; the fresh chained run has SDPA cosine 0.250269 | Gate flash attention on strict per-node and end-to-end correctness before using its traffic or packet numbers as a benchmark. |
| Graph schedule is partial | `run_schedule` does not yet emit LayerNorm, GELU, or fused SDPA | Do not treat graph-schedule output as an executable schedule for transformer workloads. |
| Model/operator support is not equivalent to full-model support | Full AlexNet needs grouped conv and adaptive pooling handling; larger MaxPool widths fall back | Audit every new model at the operator, shape, and target-coverage level before adding it to the suite. |
| Memory-image interface can fail independently of arithmetic | Issue #19 records a generated ReLU image rejected by flat-RAM conversion due to address overlap | Keep image conversion and loader validation as a separate pass in the harness. |

## 5. Next concrete actions

1. Add the metric contract above to the harness result schema and export a one-row run manifest plus per-node CSV for every baseline.
2. Add AlexNetSmall scale 0.125 and 0.25 captures before attempting full torchvision AlexNet.
3. Make the ViT flash reproducer deterministic, isolate the SDPA mismatch, and require its strict pass before expanding token or hidden dimensions.
4. Implement GPT-2 Block A as the first new workload; only begin Block B after a causal attention contract is agreed.
5. Select a timing/RTL backend and calibrate which cycle and stall counters can be trusted before making performance claims.
