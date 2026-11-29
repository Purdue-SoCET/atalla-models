# Discord reply drafts, 2026-11-29 (NOT SENT)

Drafts for the unanswered asks 1-11 aimed at Software Benchmarking / atalla-models. Nothing here has been
posted. Each reply is written to be pasted as-is; `[CHECK ...]` marks a value that depends on work that was
still in progress on 2026-11-29 (branches `close/pins`, `close/pr6`, `close/maxpool`) or that another person
has to confirm. Remove or resolve every `[CHECK]` before sending.

Facts behind the replies: `main` is a4bfa93, compiler pin 351b5fab, functional sim pin f159f0d
(both 2026-11-03). Sources: `README.md` ("What this repo produces and does not produce"),
`docs/STATUS_2026-11-29.md`, `docs/frontend_decision.md`.

---

## 1. Peter KG (10/6-10/7): `ValueError: Unsupported scratchpad sid for vreg.st: 3`

@Peter late reply, sorry. this is fixed on atalla-models `main` since 11/16. the functional_sim pin there
(f159f0d) includes the vreg spill fix (sid 3), so `python atalla-graph/run_graph.py` and
`--model basic --mode validate` both run clean now (basic: 10 emulated nodes, cos 1.000000). pull main and
`git submodule update --init`. if you still see it, `git submodule status` is probably showing a `+`
(submodule not at the pin), in that case run `git submodule sync && git submodule update --init`.

## 2. Peter KG (10/9): functional_sim pin ef513d0b "not our ref"

@Peter use `main` (a4bfa93). it pins compiler 351b5fab (atalla-arch) and functional_sim f159f0d (main), both
on ITaP, and a fresh clone + `git submodule update --init` works. ef513d0b only existed on the old github.com
sim repo, which is why it failed after the ITaP move. branches `atalla-linalg-kernels` and `sparsity` still
carry that old pin and will fail the same way. setup notes are in docs/ENVIRONMENT.md.
[CHECK: if the pin bump lands before sending, replace the two SHAs with the new pins]

## 3. Peter KG (10/9): how does validate mode work

@Peter validate runs the model one graph node at a time. for each node that has a kernel it generates an
AtallaC program, compiles it with ppci, builds a `.in` (instructions + that node's DRAM image), runs it on
a fresh functional sim, reads the output tensor back and compares it to the same node in BF16 PyTorch.
python passes the tensors between nodes; with the default `--validate-inputs chained` each node gets the
previous node's emulator output, so the last cosine is a real end-to-end number. nodes without a kernel run
on the host (numpy or passthrough) and are counted separately in the summary line. weights and input are
random with `--seed`. one catch: the default verdict is "RELAXED PASS (cos>0.95 only)", add `--strict-end`
for the real gate (cos >= 0.999, rel_l2 <= 0.02, relmax <= 0.05). diagram is in docs/REPO_GUIDE.md section 1.

## 4. Vihaan / Hassan (10/7, 10/19): compiling graph_schedule.c + kernels into a final ELF

@Hassan @Vihaan status on the end-to-end ELF from atalla-models: it does not exist on `main`. schedule mode
there writes `graph_schedule.c` + `dram.bin`, but the `*_kernel` bodies in kernels/kernels.c are stubs and
the file doesn't compile with atalla_cc (stops at `stddef.h`), so Vihaan's 10/7 description is still right
for main. what exists: PR #6 (inference-dev merged with main, Aaditi's single-program mode) compiles the
whole graph into one AtallaC main() and runs it once on the functional sim, per-node checked. that is one
`.in`, not a linked ELF. the linked-ELF builders today are atalla-sim `models/` and atalla-inference
(basic and alexnet_small @0.01), which use copies of our FX graph code with their own C kernel library.
[CHECK: PR #6 state and result after close/pr6]

## 5. Hassan (10/7): generic fallback for un-mapped nodes on the scalar core

@Hassan on the generic fallback: not implemented. today a graph node without a kernel is computed on the
host (numpy reference, or copied from the PyTorch activation for reshape-type nodes) and never reaches the
simulator. the run reports these as numpy / passthrough counts, so it is visible, but there is no lowering
to plain scalar C. current host fallbacks in our models: GELU (default; there is an opt-in kernel), the
default attention reference in ViT micro, adaptive_avg_pool. I've written it up as a semester 2 proposal
(docs/STATUS_2026-11-29.md section 7, proposal F), first emitter estimated at 10-20 h. it has not been
scoped with anyone yet.

## 6. Rafael (10/20): status of the ViT micro scale-up

@Rafael ViT micro scale-up is not done. it is fixed at N=32 tokens, D=32, 1 head, because the fused
attention kernel only exists for 32x32 and there is no multi-tile row softmax or multi-head attention yet.
what did get fixed on 11/4: the flash attention kernel at 32x32 (ViT micro with it: cos 0.999994, 20 of 21
compute nodes on the functional sim), and GPT-2 style mlp / attention / full block at N=32, D=32 (full
block cos 0.999996). these all run per node on the functional sim. none of the transformer models can run
on atalla-sim today: the ELF builder in atalla-sim/models does not have layernorm, GELU or attention
kernels. so for atalla-sim before end of semester the options are basic and alexnet_small @0.01.

## 7. Rafael to Vihaan (10/30): what is left to feed the graph lowering to the compiler for atalla-sim

@Rafael answering for the atalla-models (FX) side, Vihaan can add the MLIR side. what is left before our
graph output can go compiler -> atalla-sim as one program:
1. land PR #6 so the graph is one AtallaC program instead of one program per node
2. bump the submodule pins and reverse the lw.vi weight order in kernels/gemm.py (main still loads
   first-to-last, so GEMM/conv output is column-reversed on atalla-sim)
3. build with `atalla_cc -p` instead of the legacy `build_compiler.compile_asm` packetizer we use now
4. link to an ELF with the data segment layout atalla-sim expects (your models/ flow already defines one:
   data at 0x80000 plus kernel_manifest.json / tensor_manifest.json)
what already works: 6 single-GEMM programs from our kernels on atalla-sim 1.2.0 (PR #5), -O0 only.
[CHECK: items 1 and 2 after close/pr6 and close/pins] [CHECK: Vihaan to add the MLIR path status]

## 8. Rafael to Vihaan (11/15): is all the linalg MLIR compile infrastructure under atalla-graph

@Rafael from what is in the repos (Vihaan please correct): ITaP `atalla-graph` main takes StableHLO or
Linalg MLIR and outputs verified Linalg MLIR, nothing more. the C backend (typed kernel schedule ->
graph_schedule.c + kernels + dram.bin + plan.json, MLP and full AlexNet schedules, built with ppci) is on
the branch `cleanup/atallac-backend`, last commit 11/11, not merged. separately, Aman's linalg-named C
kernels are in atalla-models on branch `atalla-linalg-kernels`, and your conv kernels are PR #4 on top of
that branch. nothing in atalla-models main depends on the MLIR repo. comparison table in
atalla-models docs/frontend_decision.md. [CHECK: Vihaan to confirm branch status]

## 9. myles (11/18): golden model or reference outputs

@myles for atalla-models: no stored goldens. every validate run recomputes the reference by running the
same model in BF16 PyTorch with seeded random weights and input, then compares per node (cosine, rel_l2,
relmax). no trained checkpoints, no committed output tensors (the per-run `out/` dumps are gitignored).
if you need files to diff against, the places that have them are the compiler's
test_validation_kernels/run_kernel_validation.py (numpy goldens for the small kernels) and atalla-sim
(tests/equivalence/programs, numerical_report.json from `atalla-sim models verify`). I can export
per-node reference tensors for a given model + seed if that helps, tell me the format.

## 10. Hassan (11/21, 11/29): end-to-end on RTL, numbers to cross-reference against the sim

@Hassan nothing from atalla-models has been run on RTL, and I don't have numbers that can be compared
directly with RTL. what we have for alexnet_small @0.01 (seed 42) is per-layer functional-sim counts:
21 nodes emulated, final cos 0.999999, 101,215 dynamic packets, 119,805 retired instructions, 97,652 /
9,276 SDMA bytes loaded / written. caveats: these are from per-node programs, packetized by the legacy
functional-sim scheduler (not `atalla_cc -p`), on the 11/3 compiler pin with the old lw.vi order, so
packet counts will not match what RTL executes and there are no cycles. the references that match RTL's
binaries are the compiler CI kernels (test_validation_kernels) and atalla-sim's model ELF (alexnet_small
@0.01, about 5.2M cycles per its docs). which ELF ran on 11/29? if it is the atalla-sim / atalla-inference
alexnet ELF, the right cross-reference is atalla-sim's numerical_report.json for the same ELF hash.
[CHECK: replace counts with the re-baselined numbers if close/pins lands first]

## 11. Aaditi (11/27): alexnet_small larger errors for some nodes in a single end-to-end pass

@Aaditi I see it too, and it depends on the seed. on the PR #6 branch, alexnet_small @0.01 single-program
verify: seed 0 passes; seed 42 fails overall because one intermediate node, relu_3, has rel_l2 0.0200424
against the 0.02 threshold. the final output still passes. per-node validate on main gives
the same picture at seed 0 (worst node relu_4: rel_l2 0.0087). so it looks like accumulated BF16 error
sitting right at the threshold, not a kernel bug. separate real bug that shows up if you raise the scale:
maxpool is wrong for the larger pool outputs (ok at 1x16x16, wrong at 3x16x16), so alexnet_small fails from scale 0.05
(first pool cos 0.497); 0.01 and 0.02 are fine. which branch, pins, scale and seed were you on? if your
errors are bigger than 2% I'd like to reproduce them.
[CHECK: relu_3 number and maxpool status after close/pr6 and close/maxpool]
