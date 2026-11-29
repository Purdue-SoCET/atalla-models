# Discord reply drafts, 2026-11-29 (NOT SENT)

Drafts for the unanswered asks 1-11 aimed at Software Benchmarking / atalla-models. Nothing here has been
posted. Each reply is written to be pasted as-is.

Every number below was measured on 2026-11-29 on the local branch `close/fa26-wrapup` (pins: compiler
a9f5d529, functional sim d3bff9d) unless the reply says otherwise. **The replies describe that branch as if it
were available to the reader. Push the branch (or merge it to `main`) before sending replies 1, 2, 4, 7, 10
and 11, and replace "branch close/fa26-wrapup" with "main" if it has been merged.** `main` on GitHub is still
a4bfa93 with pins 351b5fab / f159f0d. Replies 7 and 8 describe Vihaan's MLIR repository from reading it; he
has not confirmed them, so check with him before sending those two.

Sources: `README.md`, `docs/STATUS_2026-11-29.md`, `docs/baselines-2026-11-29/DELTA.md`,
`docs/crossref/README.md`, `docs/frontend_decision.md`.

---

## 1. Peter KG (10/6-10/7): `ValueError: Unsupported scratchpad sid for vreg.st: 3`

@Peter late reply, sorry. this is fixed on atalla-models `main` since 11/16: the functional_sim pin there
includes the vreg spill fix (sid 3), so `python atalla-graph/run_graph.py` and `--model basic --mode validate`
run clean (basic: 10 emulated nodes, cos 1.000000). pull main and `git submodule update --init`. if you still
see it, `git submodule status` is probably showing a `+` (submodule not at the pin), in that case run
`git submodule sync && git submodule update --init`.

## 2. Peter KG (10/9): functional_sim pin ef513d0b "not our ref"

@Peter use `main`. it pins compiler 351b5fab (atalla-arch) and functional_sim f159f0d (main), both on ITaP,
and a fresh clone + `git submodule update --init` works. ef513d0b only existed on the old github.com sim
repo, which is why it failed after the ITaP move. branches `atalla-linalg-kernels` and `sparsity` still carry
that old pin and will fail the same way. heads up: branch close/fa26-wrapup moves the pins to the current
upstream tips (compiler a9f5d529, functional_sim d3bff9d); after it merges you need
`git submodule update --init` again. setup notes are in docs/ENVIRONMENT.md.

## 3. Peter KG (10/9): how does validate mode work

@Peter validate runs the model one graph node at a time. for each node that has a kernel it generates an
AtallaC program, compiles it with ppci, builds a `.in` (instructions + that node's DRAM image), runs it on
a fresh functional sim, reads the output tensor back and compares it to the same node in BF16 PyTorch.
python passes the tensors between nodes; with the default `--validate-inputs chained` each node gets the
previous node's emulator output, so the last cosine is a real end-to-end number. nodes without a kernel run
on the host (numpy or passthrough) and are counted in the COVERAGE line. weights and input are random with
`--seed`. on `main` today the default verdict is "RELAXED PASS (cos>0.95 only)" and you need `--strict-end`
for the real gate (cos >= 0.999, rel_l2 <= 0.02, relmax <= 0.05); on branch close/fa26-wrapup strict is the
default and a miss exits 1. diagram is in docs/REPO_GUIDE.md section 1.

## 4. Vihaan / Hassan (10/7, 10/19): compiling graph_schedule.c + kernels into a final ELF

@Hassan @Vihaan status on the end-to-end program from atalla-models. on `main` schedule mode only writes a
call list (`graph_schedule.c` + `dram.bin`, kernel bodies are stubs, doesn't compile). on branch
close/fa26-wrapup (PR #6 = Aaditi's single-program mode merged with main, plus fixes) the whole graph
compiles into one AtallaC main() and runs once on the functional sim with every node checked. measured
11/29 at seed 42 on the current upstream pins: basic 10/10 nodes, vit_micro 21/21, gpt2_block 22/22 pass
strict; alexnet_small @0.01 passes at the output (cos 0.999999, rel_l2 0.0013) with one intermediate, relu_3,
at rel_l2 0.0200424 vs the 0.02 limit; basic training schedule 28/28. that is one packetized `.in`, not a
linked ELF, and as emitted it does not run on atalla-sim (it is packetized by the legacy functional-sim
scheduler; it hangs at cycle 57,344 on a packet with more than one scalar-ALU op). the linked-ELF builders
today are atalla-sim `models/` and atalla-inference (basic and alexnet_small @0.01).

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

@Rafael answering for the atalla-models (FX) side, Vihaan can add the MLIR side. state on branch
close/fa26-wrapup as of 11/29:
1. graph as one AtallaC program instead of one per node: done (PR #6 merged in), verified on the functional
   sim for basic, alexnet_small @0.01, vit_micro, gpt2_block
2. submodule pins at the upstream tips (compiler a9f5d529, functional_sim d3bff9d) and lw.vi weight order
   reversed in kernels/gemm.py: done, all 7 models pass strict, outputs match numpy on atalla-sim with no
   column flip
3. packets that are legal for the RTL: opt-in only. `ATALLA_PACKETIZER=compiler` uses the compiler packetizer
   and passes ci/packet_legality with 0 violating rows; the default legacy scheduler does not (alexnet_small
   237 of 3,629 rows). the single-program path still uses the legacy one
4. link to an ELF with the data layout atalla-sim expects: not done
also found: the single-program basic, recompiled with atalla-sim's compiler at -O0, costs 1,359,020 cycles
vs 36,515 for atalla-sim's own basic ELF, because our glue copies tensors one element at a time with a divide
per element. what works on atalla-sim from our kernels: 6 single-GEMM programs (a7f2209, -O0), e.g.
128x32x32 baseline 38,411 cycles vs weight_stationary 29,646.

## 8. Rafael to Vihaan (11/15): is all the linalg MLIR compile infrastructure under atalla-graph

@Rafael from what is in the repos (Vihaan please correct, I have only read the repo, not built it): ITaP
`atalla-graph` main takes StableHLO or Linalg MLIR and outputs verified Linalg MLIR, nothing more. the C
backend (typed kernel schedule -> graph_schedule.c + kernels + dram.bin + plan.json, MLP and full AlexNet
schedules, built with ppci) is on the branch `cleanup/atallac-backend`, last commit 11/11, not merged as of
the clone I read on 11/29. separately, Aman's linalg-named C kernels are in atalla-models on branch
`atalla-linalg-kernels`, and your conv kernels are PR #4 on top of that branch. nothing in atalla-models main
depends on the MLIR repo. comparison table in atalla-models docs/frontend_decision.md.

## 9. myles (11/18): golden model or reference outputs

@myles for atalla-models: no stored goldens. every validate run recomputes the reference by running the
same model in BF16 PyTorch with seeded random weights and input, then compares per node (cosine, rel_l2,
relmax). no trained checkpoints, no committed output tensors (the per-run `out/` dumps are gitignored).
if you need files to diff against, the places that have them are the compiler's
test_validation_kernels/run_kernel_validation.py (numpy goldens for the small kernels) and atalla-sim
(tests/equivalence/programs, numerical_report.json from `atalla-sim models verify`). I can export
per-node reference tensors for a given model + seed if that helps, tell me the format.

## 10. Hassan (11/21, 11/29): end-to-end on RTL, numbers to cross-reference against the sim

@Hassan nothing from atalla-models has been run on RTL. there are now numbers meant for cross-referencing:
docs/crossref/ on branch close/fa26-wrapup. for the 12 compiler validation kernels it has the exact image,
final DRAM hash, retired-instruction count and atalla-sim cycles (add 619, relu 643, softmax 647, layernorm
1,377, maxpool 722, conv_baseline 1,178, gemm_tiled_baseline 5,299), plus atalla-sim's model ELFs: basic
36,515 cycles and alexnet_small @0.01 4,436,782 cycles (4,520,805 with the 8 KB icache). final DRAM and
instruction counts should match RTL exactly for the same image; cycles are a model prediction (atalla-sim
a7f2209, fixed 6-cycle DRAM). to line them up I need: the compiler commit and flags you build with, the
testbench DRAM latency, the icache size, and whether the RTL has 2 or 4 scratchpads (atalla-sim's alexnet ELF
uses pads 2 and 3). no gelu numbers, gelu.c from atalla-arch-gelu-kernels doesn't compile on 4830deaa.
our own per-layer functional-sim counts for alexnet_small @0.01 (seed 42, new pins): cos 0.999999, 98,980
dynamic packets, 117,593 retired instructions, 97,652 / 9,276 SDMA bytes; those packets are from the legacy
scheduler and are not RTL-legal (with the compiler packetizer: 319,364 dynamic packets, 117,614 instructions).
which ELF ran on 11/29?

## 11. Aaditi (11/27): alexnet_small larger errors for some nodes in a single end-to-end pass

@Aaditi I see it too, and it depends on the seed. alexnet_small @0.01 single-program verify, re-measured
11/29 on the current upstream pins: seed 42 has one intermediate node over the limit, relu_3 at rel_l2
0.0200424 vs 0.02; the final output passes (cos 0.999999, rel_l2 0.0013). seed 0 passes at every node
(worst relu_4, rel_l2 0.0087; that one measured at the 11/3 pins). it is not a schedule bug: the single program is bit-identical to
per-node validate at all 21 nodes, and the ReLU is exact on its input. only 12 of 128 elements survive that
ReLU, so the relative error is inflated (the BF16 PyTorch reference itself is 0.011 from FP32 there). on
branch close/fa26-wrapup verify now gates on graph outputs and prints intermediates over the limit as
warnings; `--strict-intermediates` gives the old behaviour. details in docs/schedule_verify_relu3.md.
separate real bug, now fixed on that branch: maxpool was wrong with more than one channel of 32x32 input
(`ch * 2048` compiled to muli_s with an immediate that wraps to -2048), so alexnet_small failed from scale
0.05 (first pool cos 0.497). with the fix 0.02 / 0.05 / 0.125 pass strict (rel_l2 0.0028 / 0.0027 / 0.0063),
0.25 and 0.5 also pass, full scale still fails at conv2d_3 (rel_l2 0.044 at the output, not root-caused).
which branch, pins, scale and seed were you on? if your errors are bigger than 2% I'd like to reproduce them.

