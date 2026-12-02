# Atalla Workbench: semester 1 proposal direction

Prepared for Robert Zhang, September 13, 2026. Proposed scope for discussion with the current mentor and teammates; 13 weeks remain and the proposal presentation is due in two weeks. This revises the earlier integration-centered roadmap after reviewing spring Granola meetings. No new GitHub task has been posted.

## Recommended end-of-semester goal

**Deliver a visual workbench that reproducibly runs and validates supported Atalla workloads, explains their operator coverage and execution costs, compares toolchain/kernel changes, and demonstrates one measured improvement.**

The intended user is another Atalla developer: a compiler engineer testing a pass, an RTL engineer investigating a workload, or a new student trying to understand why a model fails. The system should preserve enough evidence for that person to reproduce the result without Robert reconstructing the environment for them.

Proposed presentation title: **Atalla Workbench: Reproducible Model Validation and Performance Analysis for a Custom AI Accelerator.**

The GUI is the user-facing part. The main engineering work is the execution service, consistent experiment artifacts, correctness checks, traceable metrics, and adapters between changing toolchain components. Packetization migration is one integration milestone inside this project.

```mermaid
flowchart TB
    USER["Developer selects workload<br/>Shape, implementation, target, version"] --> RUN["Robert's experiment runner<br/>Build, execute, capture evidence"]
    RUN --> CHECK["Correctness and coverage<br/>Reference comparison and host fallbacks"]
    RUN --> COST["Execution analysis<br/>Traffic, instructions, packets<br/>Cycles only from a timing source"]
    CHECK --> UI["Visual workbench<br/>Graph → layer → generated artifacts"]
    COST --> UI
    UI --> COMPARE["Compare two runs<br/>Locate the change and its impact"]
    COMPARE --> FIX["Kernel improvement or focused<br/>compiler / RTL change request"]
    FIX --> RUN
```

## What the spring evidence changes

### Packetization is a real dependency, but not your semester identity

The April 16 transcript explicitly describes `build_compiler` as a temporary scheduling/packing solution while packetization was being incorporated into PPCI. April 17 discusses an eventual ELF-based handoff, data layout, and what the scheduler/vector teams need to load. These are historical plans, not proof that the migration shipped. [April 16](granola://meeting/8aca7a46-29ba-41ab-b260-14fa732caffa), [April 17](granola://meeting/69faf5da-8007-4441-9688-aab2420e69da).

The current local graph emitter still calls `build_compiler.compile_asm` after C compilation. Thus the consumer boundary really exists. It is appropriate for Robert to supply acceptance workloads, preserve result/metric collection, and adapt the harness once the compiler output contract is agreed. The compiler team owns implementing its packetizer; issue #16 already covers that work.

**Correction to the earlier emphasis on NOP removal:** April 16's transcript specifically says to remove entirely empty packets because the hybrid VLIW hardware handles necessary waiting. That explains the current default that strips all-NOP packet rows and re-encodes branches. Removing them is not, by itself, a demonstrated bug. The remaining question is whether the selected RTL revision implements the interlocks required by these programs. Do not restore latency padding solely because the final report describes static scheduling. The notes and report conflict; directed tests and the target owners must settle the current contract.

The separate observed flat-memory overlap at `0x3C` remains a loader-contract mismatch. It does not prove that the arithmetic or packetizer is broken. A Harvard-style separate instruction/data loader and a unified-memory loader require different image layouts.

### Your prior work was already substantial systems integration

| Period | Evidence in the spring meetings | Implication for the proposal |
|---|---|---|
| January | Robert and Vihaan assigned PyTorch integration; ahead-of-time compilation and static memory planning discussed | Present graph/toolchain integration as the starting foundation |
| February | Convolution mapping, output-spatial tiling, PSUM routing exploration, visualization and timing models | Distinguish algorithm experiments from hardware-validated behavior |
| March | Convolution buffering work, C/assembly interfaces, register pressure and packetization issues | A reusable comparison and regression system addresses actual recurring problems |
| April 3 | AlexNet convolution layers running through compiler → assembler → DRAM image → emulator; per-node outputs and metrics | Do not propose basic PyTorch-to-emulator integration as entirely new work |
| April 16–17 | ViT packet breakdown, questionable timing estimates, spilling/extra moves, missing format agreement and planned ELF handoff | The next contribution is trustworthy, usable analysis across these boundaries |

Sources: [January 26](granola://meeting/0fb03a78-5de5-49c4-a66d-c42d6f29f169), [January 29](granola://meeting/2b146f35-379f-4487-8cfe-c51ccf658abb), [February 23](granola://meeting/6eba3ac8-5c0a-437c-ab75-1b46e3f0508b), [February 26](granola://meeting/bf3ed6d2-886b-4058-be51-d1685d5cbf68), [March 23](granola://meeting/72d43f8f-e67f-4435-868c-92f5dbe98da9), [April 3](granola://meeting/e2f7779a-2aa7-46fd-9cad-c785a837d1b3), [April 16 review](granola://meeting/eb37d6e4-1072-4405-ad73-4f93b23cb453).

Use the final report for the semester's final AlexNetSmall/ViT-Micro configurations and results. Earlier meeting status is not the final state. The fresh Sprint 1 evidence currently establishes only the basic model's strict chained pass, not a new AlexNetSmall or ViT-Micro pass.

### The remembered GUI idea remains unverified

I did not find an explicit benchmarking GUI proposal in the accessible January–May notes or the targeted transcript checks. The April 3 Akshath discussion asks for visual presentation slides and a worked FX-node example; it also advocates comparing handwritten ISA and compiled C using slot efficiency, bytes moved and arithmetic intensity. Those support the workbench's usefulness, but do not establish that Akshath requested a GUI. Treat the GUI as a proposal to confirm, not a prior commitment.

February 20 does contain fall-project discussion: sparsity, mixed precision, quantization and an inference optimizer. The transcript's speakers are anonymous, and the inference-engine idea appears as a participant's own idea. Do not attribute all these suggestions to Akshath or assume they were approved. [February 20](granola://meeting/cf9c1c0d-950d-4b5e-8e85-21d74c2a1792).

## What you would demonstrate in December

A teammate opens the workbench, chooses a supported model/configuration, and starts a run. The graph shows which operations execute in the emulator, which require host computation or layout handling, and where errors occur. Selecting a layer reveals its shape, C/assembly/image artifacts and measured costs. The teammate compares a baseline with a modified kernel or compiler revision and exports a reproducible report explaining the change.

| Deliverable | Proposed acceptance evidence |
|---|---|
| Reproducible runner | Same runner backs CLI and GUI; records commits/submodules, flags, seed, input/weight identity, dtype, target, commands and logs; another teammate reproduces a saved run |
| Workload suite | Rebaseline AlexNetSmall and ViT-Micro with their documented configurations; explicitly report failures/fallbacks. Add a small regression suite spanning GEMM, convolution, elementwise and reduction behavior, including tails and multi-tile cases |
| Correctness diagnostics | Chained validation and per-node error/coverage view; golden-reference/oracle mode clearly identified; failed or unsupported work cannot silently appear as deployed success |
| Visual analysis | Clickable graph/layer inspection, comparable-run view, generated artifacts and report export; design with two actual team users |
| Execution handoff proof | A supported multi-operation block, initially Linear/GEMM → bias → ReLU, runs as one program without Python rebuilding intermediate tensors; compiler/image format agreed with owners |
| One improvement study | Correctness-preserving change compared with a pinned baseline over multiple shapes; include traffic/instruction changes and any regressions. Claim speedup only if measured with an appropriate timing source |
| Maintainable delivery | Smoke/regression checks, setup documentation and a short recorded demonstration; handoff tested by someone other than Robert |

These are proposed requirements, not completed results or mentor-approved counts. Decide during the proposal period whether the persistent-block proof is a core commitment given the compiler team's delivery date; otherwise explicitly reduce the semester scope before presenting it.

Keep functional counters, analytic estimates, timing-simulator cycles, RTL cycles and physical measurements in separate fields. Missing counters must display as unavailable. Count useful mathematical work and executed arithmetic separately where padding/redundant computation matters. Packet occupancy is not PE utilization or throughput. Model initialization, host preprocessing and accelerator execution need separately defined measurement regions.

## Choose one technical depth area

The workbench needs one engineering case study; do not commit to all of these.

| Candidate | Concrete experiment | Fit and dependency |
|---|---|---|
| **Memory movement and reuse — preferred starting point** | Compare baseline with one tiled/buffer-reuse implementation; track intermediate writes, scratchpad/DRAM traffic and register spills | Builds on your convolution/GEMM experience. Coordinate with the existing tiling workstream so ownership is distinct |
| Operator placement / coverage | Implement and compare a vector-core depthwise convolution route against a suitable baseline; demonstrate a supported workload that benefits | April 3 transcript discusses this as unfinished exploration. Requires workload demand and supported addressing/arithmetic |
| Attention execution | Diagnose ViT-Micro error and fallback boundaries, then improve a bounded attention/normalization path | Strong continuity, but numerical and shape constraints make it riskier as the first guaranteed demo |
| Quantization / sparsity co-design | Compare accuracy, traffic and runtime for one supported reduced-precision or sparse representation | Historically discussed, but requires committed ISA/compiler/RTL partners; better as semester 2 or a separately agreed feature team |

Select the case study after baseline measurements. A useful outcome can be a validated finding that a proposed optimization loses to a simpler one; do not promise a fabricated speedup percentage before measuring a baseline.

## How Vihaan's MLIR plan fits

“His own MLIR” needs clarification. A custom **Atalla dialect and lowering passes within MLIR** can coexist with torch-mlir as the PyTorch entry point. Replacing torch-mlir's frontend is a much broader project. MLIR supports progressive lowering and mixed dialects; torch-mlir provides a bridge from PyTorch into that ecosystem. These are not inherently mutually exclusive choices. [MLIR tutorial](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-5/), [torch-mlir project](https://github.com/llvm/torch-mlir).

Recommended boundary: Vihaan owns graph representation, transformations and lowering; Robert owns running the emitted workload and explaining its correctness/performance. Agree on an artifact manifest and node-provenance map so the workbench can consume the present FX/C path and later an MLIR-based path. A manifest describes the program, inputs, outputs, shapes, dtype/layout, target and mappings; it does not require the GUI to parse every intermediate language.

```mermaid
flowchart TB
    PT["PyTorch model"] --> OLD["Existing FX frontend"]
    PT -. proposed .-> NEW["torch-mlir and/or<br/>Atalla dialect + lowering"]
    OLD --> HAND["Agreed build artifacts<br/>Program + data + provenance"]
    NEW -. same boundary .-> HAND
    HAND --> COMP["Compiler-owned code generation<br/>Packetization and image output"]
    COMP --> RUN["Robert's runner and validation"]
    RUN --> FUNC["Functional execution<br/>Correctness + structural counters"]
    RUN -. adapter when ready .-> TIME["Timing simulator or RTL<br/>Cycles and stalls"]
    FUNC --> UI["Robert's visual comparison and diagnosis"]
    TIME --> UI
```

The existing timing simulator is not currently a drop-in consumer of the graph runner's `.in` file. An adapter and agreement on numerical/workload semantics are real work. Do not draw the proposed edge as already implemented in the presentation.

Questions for Vihaan before the proposal: What limitation does the new dialect solve? Which frontend is retained? What is emitted—AtallaC, assembly, or a lower IR? Which two operators form the first executable slice? Who owns tiling, buffer allocation and kernel choice? Can original node IDs survive fusion/splitting through a many-to-many provenance map? What remains runnable if migration slips?

## Ownership and change requests

| Area | Suggested responsibility to agree |
|---|---|
| Workbench runner, result schema, validation/diagnosis, selected integration and optimization study | Robert |
| Graph frontend / MLIR, graph transformations and agreed lowering output | Vihaan |
| Candidate models, coverage matrix and metric definitions | Shared #13 work; agree a primary owner with DK |
| PPCI packetizer, register allocation, compiler optimization and compiler CI | Compiler team; #16 and related compiler tasks |
| Scheduling/interlocks, target loader, RTL behavior and instrumentation | Current scheduler/RTL owners |
| Timing model and calibration | Simulator owners, with Robert supplying identical workloads and analysis |

For any compiler/scheduler/RTL request, supply a tiny reproducer, pinned versions, expected semantics, observed behavior, affected workloads, proposed interface and an acceptance test. Examples: preserve graph-node provenance; expose ROI cycle/stall counters; define loadable program/data regions; clarify DMA completion and branch relocation; support an intrinsic only when a measured workload needs it. Do not request new hardware merely because a Python fallback exists.

## Thirteen-week roadmap

| Weeks | Outcome | Exit evidence |
|---|---|---|
| 1–2 | Rebaseline and define the project; meet compiler, graph and RTL owners; prepare proposal | Historical/current capability matrix, target/handoff decision log, failing examples, GUI workflow sketch, agreed scope |
| 3–4 | Build reusable execution service and result format around the existing path | Repeatable CLI runs, complete manifests, numerical and fallback reporting, regression fixtures |
| 5–6 | Deliver first GUI using real runner output | Start/open a run, inspect graph/layer, view artifacts and export report; teammate usability feedback |
| 7–8 | Prove selected compiler/image handoff and persistent block; add timing adapter if the backend is ready | Correct block output, loader evidence and end-of-run protocol; timing sources labeled |
| 9–10 | Implement one chosen improvement and compare configurations | Controlled before/after study, correctness, traffic and spill results; timing when supported |
| 11–12 | Broaden regressions, stabilize and test handoff | Teammate reproduction, clear failures, documented limitations and dependency status |
| 13 | Final demonstration and report | Versioned release/demo bundle, evaluated requirements, evidence-backed semester 2 plan |

**Dependency contingency:** keep the existing frontend/functional execution path operational while compiler and MLIR work evolves. If timing/RTL integration is not ready, complete the functional workbench and traffic/coverage study, show the missing backend honestly, and move calibrated hardware-performance claims to semester 2. Avoid quietly redefining success at the deadline.

Semester 2 can expand the validated block to a full model image on the selected platform, add measured hardware timing and more models, and pursue one jointly owned sparsity/precision feature if the architecture supports it.

## What to do before the proposal presentation

1. Meet the mentor and agree whether this is Robert's individual contribution or the Software Benchmarking team's umbrella project. Resolve the required semester-1 hardware component, if any.
2. With Vihaan, draw current and proposed frontends and fix their output boundary. Do not make the workbench depend on a complete frontend rewrite.
3. With compiler and RTL owners, settle output format, packetization ownership, NOP/interlock policy, memory map and completion protocol. Record specific commits/branches and owners.
4. Reproduce the two historical model configurations, retaining failures and fallbacks. Choose the first persistent block and a provisional improvement study from evidence.
5. Sketch three user workflows: launch/reproduce; inspect a failing layer; compare two runs. Review them with a compiler engineer and an RTL/simulator engineer.
6. Prepare slides around problem → existing foundation → proposed workbench → your ownership → measurable demo → timeline/dependencies. Use one layer as a worked example, following the spring presentation feedback.

## Better immediate GitHub task

**Title:** Rebaseline atalla-models and define the benchmarking workbench interfaces

**Goal:** Establish a reproducible current baseline and the frontend/compiler/execution contracts needed for the semester's workbench proposal.

**Scope:** reproduce basic, AlexNetSmall and ViT-Micro configurations; record per-node coverage/errors and exact versions; document current versus proposed packetization/ELF paths; validate or isolate one loader incompatibility; agree target semantics and interface owners; produce the workbench requirements and proposal diagram.

**Done when:** results or bounded failure reproducers are attached, coverage/metric meanings are explicit, open interface decisions have owners, and the mentor/team has a concrete scope to review. Implementation migration into a not-yet-delivered compiler packetizer is a later task dependent on #16.

Suggested primary assignee Robert, team Software Benchmarking, size one week, target September 18 (re-scope if reproducibility takes longer). Link [readings #12](https://github.itap.purdue.edu/SoCETOrganization/atalla/issues/12), [models/metrics #13](https://github.itap.purdue.edu/SoCETOrganization/atalla/issues/13), and [compiler packetization #16](https://github.itap.purdue.edu/SoCETOrganization/atalla/issues/16). This does not duplicate implementing #16.

## Evidence and limits of this review

The MCP date-range listing returned 112 note records, including two June 1 boundary records that were excluded from the January–May scope. I reviewed candidate notes across the range and checked original transcripts for the April 3 Akshath discussion, April 16 packetization discussion and February 20 future-project discussion. Searches also covered GUI/dashboard/interface/harness, Atalla/Atala, AIHW, systems software and vague-title candidates. No clearly relevant May SoCET meeting was identified. Unrelated internship, course, competition and personal material was excluded from the conclusions.

Granola search summaries sometimes mixed projects, guessed names or contradicted direct records; those summaries are discovery aids, not authoritative specifications. For example, the February 23 fusion competition and March 2 GPU scheduler discussion do not establish Atalla commitments. Anonymous transcript labels do not prove speaker identities. Missing notes or unrecorded conversations can contain the GUI idea.

Local code rechecked: `atalla-graph/codegen/c_emitter.py:1180`, `functional_sim/build_compiler.py:947` and `:1369`, plus neighboring RTL scoreboard/issue logic. This turn did not execute RTL or re-run the large models. See the existing [Sprint 1 evidence](sprint-1-2026-09-13/README.md) and [repository flowcharts](visual-repository-guide.md) for the prior local checks. No source implementation was changed.
