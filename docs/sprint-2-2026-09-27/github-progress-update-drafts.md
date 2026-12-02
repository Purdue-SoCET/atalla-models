# GitHub progress-update drafts

These comments are ready for posting when the GitHub session is available.

## Issue #19 — Rebaseline atalla-models and define the benchmarking workbench interfaces

### Sprint 2 rebaseline update

I captured current functional-simulator baselines and documented the metric/workload contract for the benchmark harness.

- **AlexNetSmall (`scale=0.01`, chained):** 42 graph nodes; 21 emulator nodes; 0 NumPy fallbacks; 4 passthrough nodes. Strict pass: cosine 0.999999, relative L2 0.001287, relative max 0.002392. Structural counters: 106,928 B traffic, 3,534,840 FLOPs, AI 33.058, static slot efficiency 0.2778.
- **ViT-Micro (`B=N=D=1/32/32`, default flash flag):** 18 emulator / 3 NumPy / 7 passthrough; cosine 0.999995 and relative L2 0.003127. This is not full target coverage: SDPA, the 32x64 Add, and GELU use NumPy.
- **ViT-Micro with `ATALLA_SDPA_FLASH=1`:** 19 emulator / 2 NumPy, but the fused SDPA node has cosine 0.250269 and final chained relative L2 is 0.191645. This is now a failing target-path reproducer, not a performance result.

The documented harness contract records final and per-node correctness, target/fallback coverage, packets and slot density, SDMA traffic, FLOPs/AI, tile geometry, retired-op mix, flags, revisions, and generated artifacts. Packet and slot counters remain structural proxies, not cycle measurements.

Next: preserve the current AlexNetSmall baseline; add scale 0.125 then 0.25; isolate the flash-SDPA mismatch; and start a GPT-2-style FFN block (`LN(32) -> Linear(32,128) -> GELU -> Linear(128,32) -> residual Add`). Full torchvision AlexNet remains gated on grouped-convolution, adaptive-pooling, and wider-maxpool support.

**Issue state:** leave open. Mark the AlexNetSmall/ViT-Micro reproduction and initial workbench-requirements checklist items complete; interface agreement remains open.

## Issue #13 — Define Atalla Models and Performance Metrics

### Sprint 2 model and metric audit

The initial benchmark suite and metric contract are now defined:

- **Regression / CNN:** BasicModule; AlexNetSmall scale 0.01 baseline; then scale 0.125 and 0.25 for multi-tile pressure.
- **Transformer:** ViT-Micro `B=1,N=32,D=32` as the reference and flash-SDPA correctness reproducer; larger `D=64` or `N=64` only after the current attention path passes.
- **GPT-2 target:** start with the FFN block `LN(32) -> Linear(32,128) -> GELU -> Linear(128,32) -> residual Add`; causal attention is a follow-on dependency, not yet a target-execution benchmark.
- **Sparse work:** defer to a 2:4 structured sparse GEMM/linear case after the compiler/ISA/RTL format is agreed.

Every run will capture correctness (final and per-node), target/NumPy/passthrough coverage and reasons, scheduled/retired packets, slot efficiency, SDMA traffic, FLOPs/AI, tile geometry, and provenance. Cycles and stalls are out of scope until a validated timing/RTL backend exists.

**Issue state:** move to In Progress and close once the team accepts this initial documented list and metric contract.
