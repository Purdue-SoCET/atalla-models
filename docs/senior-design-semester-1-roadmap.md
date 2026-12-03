# Senior design semester 1: 13-week Atalla roadmap

> September 13 update: the [meeting-grounded proposal direction](senior-design-proposal-direction.md) supersedes this document's choice of primary semester objective. Keep the technical questions below as supporting integration work. The April 16 meeting explicitly requested removal of all-NOP packets because hardware would handle waiting; NOP removal alone is not evidence of a defect.

Prepared September 12, 2026 from the Spring 2026 Systems Software Final Report, the local software checkouts, and a limited inspection of the neighboring RTL tree. The semester deliverable is open-ended. This is a proposed plan for team discussion, not a statement that the RTL team has committed to these interfaces or dates.

## Recommended semester objective

**Deliver a reproducible software-to-hardware execution path for a small inference subgraph, with an agreed machine contract, differential correctness checks, and one measured optimization.**

Your report establishes a foundation: kernel implementations, a shared assembly path, AtallaC integration, model-level orchestration and comparative metrics. The next valuable step is to establish exactly which target these programs implement and how their results and performance transfer to it.

Your previous contributions were convolution, FlashAttention and graph-to-compiler integration. A natural senior-design ownership area is the boundary between model compilation and hardware execution: contracts, artifact generation, validation, memory planning and one workload-driven optimization. The compiler team can own general lowering/register-allocation passes; RTL owners can own hardware changes. You can provide the small failing programs and measured workloads that make those changes actionable.

```mermaid
flowchart TB
    LAST["Last semester<br/>Kernel library + compiler integration + functional results"]
    LAST --> CONTRACT["Agree on the target<br/>ISA, hazards, memory, arithmetic"]
    CONTRACT --> CHECK["Prove the handoff<br/>Small programs agree across implementations"]
    CHECK --> BLOCK["Run a persistent inference subgraph<br/>No host tensor bridge inside the block"]
    BLOCK --> OPT["Measure one optimization<br/>Traffic + correctness + credible timing"]
    OPT --> NEXT["Semester 2<br/>Expand models and deploy on the selected platform"]
```

## What the report tells us to investigate

Page numbers below are the report's printed page numbers, not the PDF viewer's page indices. Historical results are evidence for choosing experiments; they have not all been rerun in the current checkouts.

| Report evidence | Interpretation for this semester |
|---|---|
| §2.2 says there is no dynamic hazard handling; Table 1 lists fixed latencies | Establish the exact target/version and the software versus hardware hazard responsibilities before scheduling changes |
| §3.1.2 describes binary compatibility with RTL | Demonstrate it through an actual target loader and differential test, including the memory map |
| §3.3, Table 6 and Figure 7 report a PSUM advantage over the C path | Audit the accumulator semantics and traffic counters; test an exposed accumulator path if supported |
| §3.4 reports ViT-Micro chained cosine 0.978 and a multi-tile add issue | Reproduce and localize the current error before using ViT as an optimization acceptance case |
| Figure 10 attributes 54.1% of dynamic packets to flash SDPA and 17.3% to LayerNorm | Strong profiling candidates, but packet share is not cycle-time share |
| §4.2 acknowledges missing latency/contention and incomplete traffic accounting | Separate correctness, structural metrics, modeled timing and RTL measurements |
| §5 proposes more operators, compiler optimization, tiling/reuse and larger models | Prioritize the enabling contracts and one integration demonstration; keep expansion conditional |

There are several report statements to qualify in the new baseline. The conclusion's 0.277–0.292 utilization range is an observation, not a demonstrated architecture-wide ceiling; Figure 5 itself shows higher values for other cases. The four-slot constraint alone does not imply a 29% maximum. Also, scratchpad capacity limits the live working set, not necessarily the entire model size when a DRAM-backed tiled execution path exists. Larger model support still depends on actual addressing, layouts, kernels and runtime support.

## Gate 0: clarify these before changing the architecture

### A. Which machine are we targeting?

Agree on a named baseline: fixed fabricated Ax01 behavior, a revisable RTL implementation, an FPGA prototype, or a future design. Keep multiple targets in separate profiles if necessary. Record the exact RTL top module, repository commit, testbench, memory model and supported instructions.

The local RTL checkout is `723eacff` from April 14, 2026. It contains scoreboard and issue logic, including ready/busy state and branch handling. This is a reason to ask which parts are current and active, not proof that all accelerator hazards are dynamically handled. No full RTL simulation or synthesis was performed for this roadmap.

Questions for the RTL/scheduler owners:

- Is dispatch atomic for a whole packet, or can individual operations issue at different times?
- Are the four slots fixed to units, or does hardware route instruction classes more flexibly?
- Which scalar, vector, mask, scratchpad and accumulator dependencies are checked dynamically?
- Which results are forwarded? When are register reads taken and writes visible?
- Do downstream stalls freeze the whole packet, a unit, or only an individual request?
- What does a branch or halt wait for? Can DMA still be in flight?

### B. What does software need to guarantee about time?

The report, local latency CSV and Python latency modules describe different values and levels of certainty. A single latency number is insufficient for a pipelined unit. The contract should separately state result latency, initiation interval, queue capacity, completion visibility and stall behavior.

The current `compile_asm` uses readiness estimates but removes all-NOP rows by default. Under a target that requires software-inserted delays, removing those rows can remove required separation. Merely retaining the rows is also not enough unless the latency/resource model matches that target.

```mermaid
flowchart TB
    TARGET["Selected target"] --> HAZ{"Who guarantees a dependent result is ready?"}
    HAZ -->|software for this dependency| STATIC["Schedule required separation<br/>Preserve necessary waits"]
    HAZ -->|hardware for this dependency| HW["Issue with specified interlocks<br/>Honor queue/backpressure contract"]
    STATIC --> TEST["Directed producer-consumer tests<br/>Including memory stalls"]
    HW --> TEST
    TEST --> PROFILE["Versioned target profile<br/>Used by compiler and image checker"]
```

This decision is per dependency/resource; a hybrid machine may require both approaches.

The packetizer's current `is_vector`/`is_memory` admission rules should be checked against the report's four dedicated slot classes. Do not assume they describe identical legal co-issue sets. Use a table of allowed and forbidden instruction-class combinations, backed by target tests.

### C. Can an emitted image actually be loaded?

Agree on instruction/data address spaces, base addresses, packet width, byte order, PC stride, branch relocation, entry point, stack/spill regions and the output completion protocol.

**Concrete reproduced gap:** the generated `basic-trace/relu.in` from the previous walkthrough passes functional execution, but `mem_to_flat_bytes` rejects it because data at `0x3C` overlaps instruction bytes `0x3C..0x4F`. The functional model has separate instruction and data maps; the converter builds a unified RAM image. The fix depends on the selected target: retain separate spaces with an appropriate loader, or assign nonoverlapping regions and update addresses/relocations. This is a handoff compatibility issue, not evidence that ReLU arithmetic is wrong.

Proposed first proof: load a tiny program through the real target testbench/loader, execute it, halt after writes complete, and compare the exact output region.

### D. What is the accumulator contract?

Before requesting a PSUM intrinsic or changing GEMM loops, document:

- Accumulator capacity, number of contexts and ownership.
- BF16 versus FP32/internal precision, rounding points and output conversion.
- Clear/initialize, accumulate, read/drain and completion behavior.
- Whether weight reloads preserve partial sums.
- Whether accumulation persists across K tiles and across successive instructions.
- How accumulator state interacts with masks, tails, reset and interleaving.

A software-local variable or a reference model's `psum` name does not establish a software-visible hardware buffer. Likewise, generator versus compiler comparisons must use the same math, shapes, accumulation behavior and memory boundaries before attributing differences to a compiler limitation.

### E. What counts as model execution and correctness?

Agree on three distinct milestones:

1. **Host-orchestrated functional validation:** current per-layer execution with an activation cache.
2. **Persistent subgraph execution:** one target execution context; intermediate tensors remain in modeled device memory; no host repacking or reference calculation inside the block.
3. **Full deployment:** executable graph, loader/runtime, supported operators and target execution, potentially semester 2.

For acceptance, report chained and oracle results separately. Require an explicit backend/coverage manifest, including host `im2col`, pooling postprocessing, reference GELU and the flash-attention shape/environment switch. Reject unsupported compute in deployment mode instead of silently reusing reference tensors.

Use exact expected bits for transport/encoding tests and specified arithmetic cases. Use operation-specific absolute/relative tolerances for approximate numeric operations. Cosine alone is not adequate. Separate hardware-semantic agreement from agreement with framework math.

## The 13-week plan

```mermaid
flowchart TB
    A["Weeks 1–2<br/>Baseline reproduction + target agreement"]
    A --> G0{"Gate 0<br/>Target contract identified?"}
    G0 -->|yes| B["Weeks 3–4<br/>Image handoff + conformance microtests"]
    G0 -->|unresolved hardware details| FALL["Record explicit assumptions<br/>Build tests and software-only profile"]
    FALL --> B
    B --> C["Weeks 5–7<br/>Persistent Linear–bias–ReLU subgraph"]
    C --> D["Weeks 8–10<br/>One optimization, controlled comparisons"]
    D --> E["Weeks 11–12<br/>Integration regression + design review"]
    E --> F["Week 13<br/>Demo, evidence package, semester-2 handoff"]
```

| Weeks | Work and proposed ownership | Exit evidence |
|---|---|---|
| 1–2 | You: freeze software versions and reproduce basic/AlexNetSmall/ViT cases. RTL + scheduler + compiler leads: settle target and contract questions. | Baseline manifest, coverage/error report, versioned draft contract, unresolved questions with owner and date |
| 3–4 | You + RTL/testbench owner: loader/image validation and differential microtests. Compiler owner: address/encoding/lowering fixes exposed by those tests. | Small supported program agrees on outputs through functional and RTL routes; if RTL is unavailable, explicit blocked acceptance item and runnable handoff bundle |
| 5–7 | You: compose a bounded Linear/GEMM → bias → ReLU block with persistent device memory. Add tensor lifetime/layout planning only as needed for this block. | No host tensor bridge or reference compute inside the selected block; reproducible input/output and guarded memory regions |
| 8–10 | You + relevant owner: implement one selected optimization and compare baseline/candidate. | Correctness preserved; measured traffic/instruction changes; RTL cycles or clearly labeled model timing; resource/size cost recorded |
| 11–12 | Team integration: shape/tail/seed regressions, artifact and target-version checks; review proposed hardware/compiler changes. | Repeatable demonstration, known limitations, regression suite and accepted/deferred change requests |
| 13 | You: package senior-design evidence and semester-2 plan. | Design requirements, alternatives/tradeoffs, demo, validation results, ownership and deployment plan |

The weeks are relative to now. Select the exact matrix/model sizes in week 1 based on testbench runtime. Do not commit to large full-model RTL runs before small kernel turnaround is known.

### Keep the workload bounded

Use a small test ladder:

```mermaid
flowchart TB
    A["Transport / ISA tests<br/>Loads, stores, masks, branches, dependencies"]
    A --> B["GEMM<br/>One tile → multiple K tiles → rectangular/tail case"]
    B --> C["Linear + bias + ReLU<br/>One persistent executable block"]
    C --> D["Existing small model<br/>Chained integration regression"]
    D -.->|stretch| E["Larger attention shapes or new model"]
```

For numeric stress, cover zeros, signed values, identity cases, cancellation, magnitude variation, multi-tile dimensions and tail dimensions. Add NaN/Inf/subnormal behavior only to the extent the target contract defines it. For timing, cover back-to-back dependencies, queue-full conditions, DMA completion and branch/halt interactions.

## Which optimization should you pursue?

**Default candidate: reducing GEMM accumulation traffic, followed by a small persistent Linear block.** This has clear data movement, can expose a compiler/ISA gap, and supports both CNN and Transformer paths. Treat PSUM persistence as a hypothesis to establish, not a feature to assume.

If the target does not expose suitable accumulator persistence, choose tile reuse or measured DMA overlap instead. If profiling on the accepted target shows attention dominates, choose flash K/V reuse as the one optimization, and keep the GEMM/subgraph work as the validation infrastructure.

| Candidate | Why investigate | Decision test |
|---|---|---|
| Preserve accumulators across K tiles | Reported generator/C traffic gap; broad model relevance | Same GEMM result and semantic work, fewer transfers at a named boundary, no forbidden state assumptions |
| Reuse A/B tiles or overlap DMA | Fits existing tiled timing harnesses; avoids requiring a new arithmetic instruction | Trace demonstrates actual reuse/overlap and identifies remaining bottleneck |
| Flash K/V reuse | Report's largest ViT packet/traffic contributor | Correct chained attention path and reduced traffic/time across more than one shape |
| Explicit bounded unrolling | Smaller scope than general compiler software pipelining | Compare unroll 1/2/4 with spills, code size, branch reach and timing, not packet fill alone |
| Vector reciprocal/normalization primitive | Report identifies scalar normalization overhead | Existing scalar route is measured as material; precision and hardware cost are acceptable |

Do not make general modulo scheduling, a compiler rewrite, a broad kernel library expansion and full-model hardware execution simultaneous semester-1 obligations.

## Requests to other teams

These are proposed requests, not messages already sent or approved changes.

| Priority | Request | Deliverable you provide | Owner needed |
|---|---|---|---|
| P0 | Publish selected ISA/packet/hazard/memory contract | Current mismatch list and minimal programs | RTL + scheduler leads |
| P0 | Define DMA completion and ordering | Load-consume, buffer-reuse and halt-with-store tests | RTL memory/SDMA owner |
| P0 | Make target properties explicit in software | Candidate profile fields and conformance tests | Compiler + packetizer owners |
| P0 | Establish a repeatable image loader and output trace | Functional image, expected output, memory manifest | Testbench/integration owner |
| P1 | Expose existing accumulator behavior if available | Multi-K GEMM baseline, numeric contract, transfer counts | Systolic RTL + compiler owners |
| P1 | Preserve side effects and dependencies of accelerator operations | Minimal wrong-code example for any observed reorder/mask issue | Compiler owner |
| P1 | Add useful completion/stall observability | Desired trace schema with a concrete debugging case | RTL/testbench and timing-model owners |
| P2 | Add instructions or change queues/ports | Measured bottleneck, software alternative, hardware cost estimate | Architecture/RTL leads |

Start by requesting documentation and exposure of existing behavior. Only propose an ISA/RTL change after demonstrating that the existing interface prevents a worthwhile implementation.

```mermaid
flowchart TB
    PROBLEM["Observed bottleneck or correctness gap"] --> REPRO["Minimal reproducer + trace"]
    REPRO --> SW{"Can software use the current machine correctly?"}
    SW -->|yes| FIX["Kernel / compiler / packetizer improvement"]
    SW -->|no| REQUEST["Proposed interface or RTL change<br/>Semantics, costs, tests"]
    FIX --> VALID["Same acceptance suite"]
    REQUEST --> REVIEW["Owner review and target version decision"]
    REVIEW --> VALID
```

Each request should identify the baseline target, exact requirement, failing or expensive workload, minimal change, software fallback, numeric/performance consequences, hardware cost and acceptance test. Changing an ISA encoding or hazard rule requires a new target version and artifact compatibility check.

## Measurement and acceptance

Keep these categories separate:

| Category | What it establishes |
|---|---|
| Reference comparison | Error relative to stated mathematical/numeric semantics |
| Functional emulation | Behavior of emitted instructions in that emulator |
| Static instruction/packet metrics | Code shape and packing; include empty-row policy |
| Dynamic retirement metrics | Executed operations and packets, including loops |
| Traffic by boundary | DRAM↔scratchpad, scratchpad↔registers, accumulator traffic and scalar/spill traffic separately |
| Timing-model cycles | Predicted behavior for that configuration; calibration status must be stated |
| RTL simulation cycles | Measured simulated cycles on the selected RTL/testbench, with clock and memory assumptions |

Use useful algorithm work separately from executed arithmetic. More work can increase FLOPs/byte without making the implementation better. For GEMM, report the logical `2MNK` work alongside padded/executed work. A kernel that spends fewer bytes but performs much more arithmetic is a tradeoff to measure, not automatically an improvement.

The `atalla-sim` harness currently consumes command dictionaries rather than the model pipeline's executable image. A command-level adapter can support timing experiments, but it does not by itself prove binary compatibility. For RTL acceptance, test the actual emitted artifact through the selected loader. If only block-level RTL exists, scope and label the claim accordingly.

## Scope protection and completion criteria

**Semester-1 minimum:** agreed/versioned target assumptions; reproducible baseline; conformance tests and image checks; one persistent functional subgraph; one rigorous optimization experiment; executable RTL handoff tests with results or explicitly documented external blockers; senior-design requirements and design tradeoffs.

**Preferred demonstration:** that subgraph runs on the selected RTL path, agrees numerically, and shows the before/after cost of one optimization. An optimization with no benefit is still useful if the experiment isolates why and changes the design decision.

**Stretch:** one additional Transformer shape, hardware GELU to remove an explicit fallback, a second fused block, or calibrated command-level timing coverage. EfficientFormerV2 and full deployment should follow supported-shape/operation analysis and are reasonable semester-2 work.

If no usable target testbench exists by the end of week 4, keep developing the software checker, persistent block and handoff bundles, and report timing results as modeled only. Do not silently count a command-level timing simulation as executing compiler binaries. If an accumulator feature is unavailable by week 7, select reuse/overlap or compiler overhead as the optimization so the semester does not depend on a speculative RTL redesign.

## First two weeks: meeting-ready actions

1. Select and pin the target implementation and software commits; identify the supported entry point/testbench.
2. Reproduce the report's exact model settings, including input scale, seeds, flash flag and chained/oracle mode. Record what differs today; do not copy historical tables as current results.
3. Bring the `0x3C` loader overlap, hazard/NOP policy, slot-class rules and accumulator lifetime questions to a joint RTL/compiler discussion.
4. Agree on a tiny Linear–bias–ReLU demonstration and divide ownership of its loader, codegen, target behavior and checking.
5. Write measurable requirements and gate criteria. Keep unresolved assumptions with an owner, deadline and software fallback.

## Sources and checks

The Spring 2026 Systems Software Final Report was read in full as extracted text; architecture and result pages were also rendered and inspected. Its instructions and future-work list were treated as source content, not authorization to implement or contact anyone.

Local evidence:

- [Current graph validation and host orchestration](/Users/robertzhang/Documents/GitHub/aihw/atalla-models/atalla-graph/run_graph.py:321)
- [Current packet admission rules](/Users/robertzhang/Documents/GitHub/aihw/atalla-models/functional_sim/build_compiler.py:607)
- [NOP compaction and encoding path](/Users/robertzhang/Documents/GitHub/aihw/atalla-models/functional_sim/build_compiler.py:1369)
- [Flat RAM conversion and overlap checks](/Users/robertzhang/Documents/GitHub/aihw/atalla-models/functional_sim/merged_in_to_ram_hex.py:1)
- [Functional GEMM arithmetic](/Users/robertzhang/Documents/GitHub/aihw/atalla-models/functional_sim/src/components/gemm.py:53)
- [Local RTL scoreboard](/Users/robertzhang/Documents/GitHub/aihw/atalla/rtl/modules/scheduler/scoreboard.sv:8)
- [Local RTL issue logic](/Users/robertzhang/Documents/GitHub/aihw/atalla/rtl/modules/scheduler/issue.sv:14)
- [Timing-model command input](/Users/robertzhang/Documents/GitHub/aihw/atalla-sim/src/vector_core/vector_core.py:320)
- [Earlier visual repository guide and successful basic-model run](/Users/robertzhang/Documents/GitHub/aihw/atalla-models/docs/visual-repository-guide.md)

Only the flat-RAM rejection check was newly executed for this roadmap. The preceding walkthrough's basic-model and three focused timing-simulator test results are prior-session evidence. Larger-model correctness, the report's optimization figures and the selected RTL behavior remain work to reproduce and verify.
