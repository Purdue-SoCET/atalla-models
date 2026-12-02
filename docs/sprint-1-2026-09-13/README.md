# Sprint 1 integration audit evidence

Recorded September 13, 2026 for Robert Zhang's Software Benchmarking sprint preparation. These files document repository review, planning and local verification. They do not represent new kernel/compiler implementation or completed RTL validation.

## Recommendation

Create one task: **Audit and rebaseline atalla-models for compiler packetization integration**. Assign Robert as the primary owner, use the Software Benchmarking team and the **Compiled end-to-end model and benchmarking suite** milestone, and link issues #12, #13 and #16. Suggested size: 1 week; target: September 18, 2026. Record the issue's actual creation date and the work's actual dates. Keep it In Progress until baseline documentation and handoff criteria are shared and the remaining model baseline work is completed or isolated into explicit reproducers.

The task complements shared readings (#12), model/metric selection (#13), and compiler packetization work (#16). In Arc on September 13, #16 was assigned to James Robert Erwin (erwin17), and Hassan's comment stated: “Change compiler flow to integrate the VLIW packetization in place of the functional simulator, and update the CI flow once it is pulled”. The interpretation to clarify is migration of packetization ownership; the functional emulator still has a separate execution role.

Verified board links:

- [Shared readings #12](https://github.itap.purdue.edu/SoCETOrganization/atalla/issues/12)
- [Models and metrics #13](https://github.itap.purdue.edu/SoCETOrganization/atalla/issues/13)
- [VLIW Packetization #16](https://github.itap.purdue.edu/SoCETOrganization/atalla/issues/16)
- [Current milestone](https://github.itap.purdue.edu/SoCETOrganization/atalla/milestone/2)

## Historical context versus current work

Last semester already integrated the nested graph frontend, graph-side AtallaC generators, PPCI compilation, functional-sim packetization and per-layer model validation. The report's AlexNetSmall and ViT-Micro results should be described with their original configurations, fallbacks and error limitations. They are historical results, not newly reproduced large-model results for this sprint.

The local Git history supports Robert's integration role:

- `92c4adc` — Initial commit: PyTorch-to-Atalla end-to-end pipeline.
- `0c48e37` — add atalla-graph/kernels/ package, remove old C stubs.
- `405e81d` — unified entry with Vihaan's graph scheduler and kernel backend; updated FX capture and tile planner.

Full commit IDs, authors and dates are in the evidence snapshot. These commits substantiate background and ownership; they must not be presented as this sprint's implementation commits.

The inspected path is PyTorch → FX graph → module lowering / operation normalization / tile metadata → graph-side AtallaC generators → PPCI frontend/IR/backend → assembly → `compile_asm` → `.in` → functional execution. Do not add a separate ATen-IR or MLIR stage unless referring to a specific implemented path. PyTorch/ATen operation targets can appear within FX.

## Current evidence

| Evidence | Result and limit |
|---|---|
| `evidence/basic-validation.log` | Fresh strict chained basic-model run passed; final reported absolute and relative errors were zero |
| `evidence/basic-metrics.json` | 18 non-output nodes; 10 emulated operations; 0 reference-compute fallbacks; 1 passthrough; remaining nodes are inputs/parameters |
| `evidence/snapshot.json` | Exact commits, interpreter, repository status and selected environment overrides |
| `evidence/relu.in` | Generated ReLU image used for the compatibility check |
| `evidence/handoff-check.txt` | Flat-RAM conversion rejects data/instruction overlap at `0x3C`; no RTL execution was attempted |
| Existing visual repository guide | 15 diagrams explaining code paths, fallback boundaries and simulator differences |
| Existing semester roadmap | 13-week proposal with target-contract questions and proposed milestones |

The basic run used the existing Python 3.11.6 interpreter and completed in about five seconds. Packet and FLOP counters are model statistics, not hardware cycle measurements.

## Reproduce

Run from the atalla-models root using a Python environment with the project dependencies:

```bash
python atalla-graph/run_graph.py --model basic --mode validate --strict-end --out-dir out/sprint1-basic --metrics-json out/sprint1-basic/metrics.json
```

To reproduce the compatibility check from the same root:

```python
import sys
sys.path.insert(0, "functional_sim")
from src.misc.memory import Memory
from merged_in_to_ram_hex import mem_to_flat_bytes

mem_to_flat_bytes(Memory("out/sprint1-basic/relu.in"))
```

Expected for the captured baseline: `ValueError` reporting data at `0x3C` overlapping the instruction packet at `0x3C..0x4F`. The functional simulator stores instruction and data memory separately; this converter creates unified RAM. The required fix depends on the target memory map. This reproducer establishes a handoff incompatibility, not an arithmetic failure or a diagnosis of the active RTL.

## Next work and completion criteria

1. Reproduce AlexNetSmall and ViT-Micro using documented shape, scale, seed, flash flag and validation mode; save pass/fail and per-node backend/error results. Reduce failures where feasible.
2. Confirm the authoritative compiler, ISA, target and scheduling profile with current owners. The sibling and nested compiler checkouts differ.
3. Agree with #16 on migration tests for dependencies, legal co-issue, NOP policy, branch relocation, accelerator side effects and supported image layouts. Compare program results and legal schedules; optimized packets need not be textually identical.
4. Give #13 a distinction between existing functional counters and desired timing/stall counters, and give #16 small reproducible input/output fixtures.
5. Publish reviewable evidence and open bounded follow-up issues for unresolved defects. Keep measured failures separate from target-contract questions.

## Submission preparation

The grading guide requests tagged GitHub tasks (20%), evidence (40%), blockers (15%) and next-sprint goals (25%) within the progress tracker. It also says to prepare the tracker before or during the mentor meeting. No mentor review or meeting has been claimed here.

These artifacts are local and uncommitted. A grader cannot use local filesystem links. Before submitting, attach the compact evidence files to the appropriate private issue or publish reviewed documentation through the team's normal process, then use the resulting real issue/artifact links in the tracker. Do not claim all four readings in #12 are complete based on this review. No GitHub issue, comment, upload or Gradescope submission was created by this session.
