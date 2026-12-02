# Atalla repository map (as of 2026-11-29)

Audience: Robert Zhang, Vihaan, and next semester's Software Benchmarking (SB) team.
Source: fresh clones in `/Users/robertzhang/Documents/GitHub/aihw/audit-clones` (`itap-*` = github.itap.purdue.edu/SoCETOrganization, `gh-*` = github.com/Purdue-SoCET), eight per-area audits each followed by an independent verification pass, plus spot checks by the synthesizer. Fall 2026 is taken as 2026-08-25 onward.

Evidence conventions used below:
- **ran** = executed during this audit (command and result given).
- **read** = read in code / git objects at the stated SHA, not executed.
- **doc claim** = stated in a README or doc in the repo, not reproduced.
- **not verified** = nobody in this audit checked it.
- Team names and "bot identity = Seth" are inferred from commit content and the Discord digest; git only proves author strings.

---

## 1. Orientation

The Atalla project moved from github.com/Purdue-SoCET to github.itap.purdue.edu/SoCETOrganization during October 2026 (compiler merge commit f9e97edb "Merge from github.com repo", 2026-10-18; atalla-sim submodule URLs moved to ITaP in 42245aa, 2026-11-22). For every repo that exists on ITaP, ITaP is current and the github.com copy is frozen or stale: `aihw-ppci-compiler` (gh atalla-arch stops at 0df04a93, 2026-10-16), `atalla` RTL (gh FA26_integration stops at d47f3423, 2026-10-07), `atalla-functional-sim` (gh main is April 2026), `atalla-sim` (gh master frozen at 9139908, 2026-11-05). Four repos exist only on ITaP: `atalla-inference`, `atalla-kernels`, `atalla-graph` (MLIR), `atalla-isa`, `atalla-training-datasets`. **`atalla-models` exists only on github.com** and is not in the ITaP organisation. A small amount of live Fall work still sits only on github.com: `gh-atalla-sim` branches `atalla_sim_mxn`, `sparse_sim`, `aihw-int8`; `gh-atalla-functional-sim` branch `atalla_sim_mxn`; six `gh-atalla` verification/memory branch heads; and every `atalla-models` branch. Default branches are not always the working branch: RTL default `main` is an August snapshot (work is on `FA26_integration_memory`), atalla-sim's default is `master` (a dead 2025 `main` also exists), the compiler's default is `atalla-arch` (not `master`).

---

## 2. Repo table

| Repo | Host (current) | Purpose | Owning team (inferred) | Lead people (git) | Default branch | Production / verified version | Latest working WIP | Depends-on pins |
|---|---|---|---|---|---|---|---|---|
| aihw-ppci-compiler | ITaP | AtallaC compiler (ppci fork): Atalla backend, VLIW packetizer (`atalla_cc -p`), CI kernel validation | Compilers | James Erwin (erwin17 / James / Prowl-113, same-person inferred), Aman Katyal, Aryan Karani, Seth Baird, Misha Golovenchits | `atalla-arch` | **atalla-arch@a9f5d529 (2026-11-28)**. ran: 12-kernel validation (24 OK, compiled + handwritten), `test_validation/run_all_validation.py` 12 OK, `test.arch.test_atalla` 6 OK, packetizer pytest 174 passed, `ci.packet_legality` rc 0. Not run: ci.stress, ci.determinism. The version downstream repos pin is **4830deaa (2026-11-19)**, 6 commits earlier | Unmerged: swpipe (1878c6bc), scalar-lowering (989026dc), scalar-register-pool (2aec0e1e), remove-all-nops-option (4412e52d), loop unroll (8d6ae827), strength reduction (2faf66df) | functional_sim gitlink d3bff9db |
| atalla-functional-sim | ITaP | Instruction-level simulator (values only, no timing), assembler/encoder (`build_compiler.py`), handwritten kernels | Compilers / systems | James Erwin (maintainer, merges), Seth Baird, Aman | `main` | **main@d3bff9d (2026-11-11)**. ran: pytest 77 passed with compiler a9f5d529 and with 4830deaa on PYTHONPATH. Pinned by compiler atalla-arch, atalla-sim master, atalla-inference main | sim-scalar-signed-semantics@43f6bc1 (signed branch compare, remainder sign; ran: 128 passed; unmerged) | Tests import `ppci.arch.atalla`; must be paired with compiler >= 4830deaa (ran: d3bff9d + compiler 351b5fa = 5 failed / 72 passed) |
| atalla-sim | ITaP | Cycle-accurate simulator (scheduler, vector core, MEISSA, 4 scratchpads + SDMA, DRAM / Ramulator2); also carries an older copy of the model runner under `models/` | Cycle-accurate sim | Rafael Pinheiro (socet149 / rafael, ~85 of ~106 Fall commits), Seth Baird | `master` | **master@a7f2209 (2026-11-25, v1.4.0)**. ran: `atalla-sim bench` 17/17 match frozen baselines; `models verify basic` PASS 36,515 cycles; pytest 761 passed / 12 failed (8 of the 12 are stale strict-xfail entries that now pass; 4 are frozen `.in` images / decode test vs new functional sim). The commit atalla-inference actually pins is **42245aa (2026-11-22)** | graph-backend@87628c6 (MLIR wiring, not buildable: submodule points at unpublished commit) | compiler 4830dea, functional-sim d3bff9d, ramulator2 CMU-SAFARI c6c7a5d |
| atalla (RTL) | ITaP | SystemVerilog: scheduler core, vector core, systolic array, scratchpads, caches, AXI/DDR, testbenches | Verification & Integration | Myles Querimit, Nikhil Vaidyanath, Rafael Pinheiro, memory team (Jack Zimmerman, Matthew Pung) | `main` (stale, 2026-08-05) | **FA26_integration_memory@40b7fcd9 (2026-11-28)**. doc claim: AlexNet-small random 6,058,305 Verilator cycles (22 layers vs PyTorch); trained "triangle" 9,703,180 cycles bit-exact vs functional sim. ran (software half only): checked-in `shapes_triangle.elf` on functional sim = 2,902,293 packets, 22/22 bit-exact vs `shapes_triangle_fsim.json`; ELF sha256 equals a fresh atalla-inference build. RTL simulation not run (no simulator on this machine) | FA26_integration@050c477d (core-only, 69 behind, still `imm<<2` branch scaling) | README names atalla-inference 0707ac4, atalla-kernels 760e389, compiler 4830deaa; unit kernels built with compiler f6696bec + fsim d3bff9db. Submodule gitlinks in the repo (compiler 7eaab364, atalla-sim 41c4245) are dead and should be ignored |
| atalla-inference (README title "atalla-model-runner") | ITaP only | PyTorch FX model -> one linked, packetized ELF (code 0x1000, data 0x80000) for functional sim, atalla-sim and RTL; `train.py`, `inference.py`, `verify_model.py`, 9 checkpoints | Compilers / model runner | Seth Baird (PR merges); 35 of 46 commits authored by bot identity "Atalla Model Runner" | `main` | **main@0707ac4 (2026-11-22)**. ran at pinned submodules: `verify_model.py --model basic --backend cycle-accurate` 9/9 PASS, 36,940 cycles; `--model alexnet_small --backend cycle-accurate` 22/22 PASS, 4,772,253 cycles (ELF sha256 1d56f6d4..., same as RTL repo's random case); `tests/test_kernel_numerics.py` 17 passed; `inference.py` shapes-low + tri_wide.jpg -> triangle 99.0%, 2,902,293 packets. **Broken:** `verify_model.py --backend functional` fails (stale GEMM B flip at verify_model.py:95, only 2 scratchpads) and `tests/test_verify_model_backends.py` has 1 failing test | none (2 branches, both merged) | compiler 4830dea, functional-sim d3bff9d, atalla-sim 42245aa (branch decode-2-support), atalla-kernels 760e389, datasets c660570 |
| atalla-kernels | ITaP only | C kernel library with GlobalTile ABI (`kernels.h`, `RUNNER_ABI.md`, `capabilities.json`); 69 top-level .c/.h imported from atalla-models branch atalla-linalg-kernels-rafael@468c5e0 (60 identical, 8 modified, +graph_tiles.c), `experimental/gemm` from atalla-models d10b8c8, `compiler_validation/` from the compiler | Compilers / model runner | Seth Baird (integrator, bot "Atalla Kernels"); imported authorship from Aman, Rafael, Robert Zhang, James Erwin | `main` | **main@760e389 (2026-11-22)**. Only the 7 graph-callable files (add, mul, relu, gemm, conv_2d_nchw_fchw, pooling_nchw_max, layout) are exercised, via atalla-inference tests (ran, above). No tests or CI of its own; the other ~60 standalone kernels: not verified | none | `COMPILER_BASELINE` says 351b5fab (stale marker; runner builds with 4830dea) |
| atalla-graph (MLIR) | ITaP only | C++/MLIR graph compiler (StableHLO/Linalg in). Unrelated code to every FX directory named `atalla-graph` | Software Benchmarking (Vihaan) | vihaanrc (sole author, 11 commits) | `main` | **None verified.** main@7732b2d (2026-10-25) is a Linalg round-trip only; never built in this audit (needs LLVM/MLIR source build) | cleanup/atallac-backend@4fc8200 (2026-11-11): only branch with a backend. ran: `tests/test_kernels.py` 7 OK (host), runtime C compiles to assembly with ppci a9f5d529 | FetchContent LLVM 2b8bff6 + StableHLO 9d0b3cc; docs pin ppci aa7bdbf6 and functional-sim 6fc1914 plus a locally patched ppci |
| atalla-isa | ITaP only | Intended home of the ISA spec | ISA / vector core | emminicha (2 commits, 2026-11-23) | `main` | **No content.** main@918efe0 is a one-line README; ax02-dev@ed4d3f8 is placeholder templates (read) | — | — |
| atalla-training-datasets | ITaP only | Prepared 32x32 grayscale datasets (mnist 25k, pets 25k, shapes 2.4k) | Compilers / model runner | Seth Baird | `main` | main@c660570 (2026-11-13), single commit, 52,435 files (read); pinned by atalla-inference | — | — |
| atalla-models | **github.com only** | Original PyTorch FX graph stack: per-node AtallaC emitters (`c_emitter.py`, `kernels/*.py`), `run_graph.py` on functional sim, benchmark harness, workbook, workbench UI, ViT / GPT-2 blocks | Software Benchmarking | Robert Zhang (all main commits since 2026-11-04) | `main` | **main@a4bfa93 (2026-11-16; tree identical to 22f5b22)** at its own pins. ran: `run_graph.py --mode validate` basic cos 1.000000, alexnet_small 0.999992, gpt2_block 0.999995, vit_micro 0.999994. ran with functional-sim d3bff9d: basic final cos 0.490, alexnet_small 0.922 (fails). Nothing downstream pins or consumes main | merge/inference-dev-into-main@780b6da (ran: 70 passed / 1 failed); bench/gemm-schedule-cycle-study@d10b8c8; local uncommitted rebaseline in `poster-exp/upstream-rebaseline` | compiler 351b5fab (2026-11-03), functional_sim f159f0d (2026-11-03); no atalla-sim pin |
| aihw-design-logs | ITaP | Spring 2026 weekly logs | all | — | `master` | master@825e24e (2026-04-27); 0 commits this semester (read) | — | — |
| atalla-models-inference | github.com | Fork of atalla-models frozen at 28d1421 (2026-05-01) | — | — | `main` | dead; staging point for the November import into atalla-inference (read) | — | — |
| atalla-ramulator2, atalla-graph-compiler | github.com | Spring Ramulator2 fork (dead since 2026-04-06); empty repo | — | — | — | not used (atalla-sim pins CMU-SAFARI upstream) | — | — |

---

## 3. Branch tables

Only branches that are active in Fall 2026, are integration lines, or are referenced by another repo.

### 3.1 aihw-ppci-compiler (ITaP; 43 remote branches)

| Branch | Head | Last commit | Owner | Purpose | Status |
|---|---|---|---|---|---|
| atalla-arch | a9f5d529 | 2026-11-28 | James Erwin, Aman, Aryan Karani, Seth, Misha (mergers) | Default / integration; CI-gated | production (ran, see section 2) |
| (PR #31 merge) | 4830deaa | 2026-11-19 | Misha Golovenchits | Hardwired x0/m0; the SHA pinned by atalla-sim master, atalla-inference, and named by RTL | on atalla-arch; consumed downstream |
| rf-port-fix | c5d06585 | 2026-11-25 | Aryan Karani, James Erwin | Packetizer read-port limits (4 scalar / 4 vector / 2 mask); lw.vi reads no mask | merged (PR #40) |
| ci-pr-base-comparison | 71309e36 | 2026-11-26 | Aman | Packet legality + PR-base comparison in CI | merged (PR #43) |
| investigate-weight-load-order | 3011ce7c | 2026-11-11 | James Erwin | lw.vi weights loaded last-to-first (pairs with functional-sim 30d9f2c) | merged (PR #18) |
| delete_nondeter_nop_packet_gen | 0ee4c62e | 2026-11-03 | James Erwin | Latency 1 for lw.s / scpad.ld / scpad.st | merged (PR #19) |
| pipeline-atalla-arch-inst-reporting | 82afcd89 | 2026-11-03 | James Erwin | Instruction-mix reporting; merge 351b5fab is what atalla-models pins | merged (PR #15) |
| atalla-arch-dag-ordering / -dead-phi-cleanup / -validation-ci | 7c1c7fcb / 45747742 / e8402807 | 2026-11-15 / 11-19 / 11-14 | Aman | Deterministic traversal; dead phi removal; validation CI | merged |
| atalla-arch-karania-swpipe | 1878c6bc | 2026-11-28 | Aryan Karani | Software pipelining at O2 | active WIP, 33 ahead, not run |
| atalla-arch-scalar-lowering | 989026dc | 2026-11-27 | Aman, James Erwin | Signed imm12 bound, unsigned branches, unsigned div/rem; gitlinks unmerged functional-sim 43f6bc1 | active WIP (ran: fixes the `addi 2048` case) |
| atalla-arch-scalar-register-pool | 2aec0e1e | 2026-11-25 | James Erwin, Aman | 256-register pool; caller_save = all registers (fixes call-clobber bug) | active WIP, not run |
| atalla-arch-volatile-access-metadata / -memory-forwarding | 27b7dd6b / 12a85d7b | 2026-11-26 | Aman | Volatile metadata; load-after-store forwarding | active WIP |
| remove-all-nops-option | 4412e52d | 2026-11-25 | James Erwin | Option to emit no NOP packets | active WIP |
| atalla-arch-cycle-accurate-sim-ci | e56f922b | 2026-11-22 | Seth Baird | On-demand CI on atalla-sim | active WIP |
| ssa_promotion_kshaha | 2faf66df | 2026-11-19 | Khushi Shaha | Strength reduction pass | active WIP, 24 behind |
| sanjay-loopunroll-arch | 8d6ae827 | 2026-11-18 | Sanjay Sriram | Loop unrolling by 4 | active WIP, 31 behind |
| fix_reg_allocation | e52309f3 | 2026-11-15 | James Erwin | Prescheduler / recolor | active WIP |
| atalla-arch-safe-licm / -loop-spill-cost / -initializer-promotion / -asm-output-forwarding | 535a30fb / 5b9134bc / 287e8240 / 0eaf1357 | 2026-11-08 | Aman | LICM and related | stale, unmerged |
| atalla-arch-gelu-kernels | bf254f31 | 2026-11-06 | Anant Chary | gelu / sigmoid / tanh AtallaC kernels | stale, unmerged |
| **fix/addi-imm-range-and-float-literals** | 0cdfd24d | 2026-11-04 | **Robert Zhang** | Signed imm12 gating, float-literal lexing (`1e-05`, `0.5f`), deterministic codegen, call clobbers (+ `test/codegen/test_atalla_calls.py`) | unmerged, 2 ahead / 26 behind, 4 merge conflicts with tip. ran at tip: imm12 and both float-literal bugs still reproduce |
| atalla-models | fda49604 | 2026-05-01 | Robert Zhang | Spring fork with `atalla_tests/kernels`; lacks `atalla_halt` | abandoned; still gitlinked by atalla-models branches sparsity and atalla-linalg-kernels |
| master | 926313eb | 2026-04-02 | — | Old default | stale |

Stale/dead: 14 branches with no commit since 2026-08-25 (atalla-shaunak, pipeline-atalla-arch*, atalla_arch_robert, robert, isa-compliance, emul-update, atalla-arch-emul, vector-finalization, packetization_test, and others), plus atalla-arch-memory-traffic (2026-10-25, superseded). gh mirror: all branches stale.

### 3.2 atalla-functional-sim (ITaP; 10 remote branches)

| Branch | Head | Last commit | Owner | Purpose | Status |
|---|---|---|---|---|---|
| main | d3bff9d | 2026-11-11 | James Erwin (merges), Seth | Default; includes lw.vi shift-in at column 0 (PR #3), inst-count report (PR #2) | production (ran: 77 passed) |
| sim-scalar-signed-semantics | 43f6bc1 | 2026-11-26 | Aman | Signed blt/bge/bgt/ble, remainder takes dividend sign | active WIP; ran: 128 passed. ran: its tests on main = 31 failed / 20 passed, i.e. main compares unsigned |
| instruction-breakdown-seth | 90b167c | 2026-11-03 | Seth, James | Merged as PR #2 = **f159f0d**, the commit atalla-models pins | merged |
| investigate-weight-load-order | 30d9f2c | 2026-11-03 | James Erwin | lw.vi unconditional shift-in; removes SP1-DMA counter reset and `FUNCTIONAL_SIM_GEMM_WEIGHT_TILE` | merged 2026-11-11 (PR #3) |
| delete_nondeter_nop_packet_gen | 6fc1914 | 2026-11-03 | James Erwin | Packetizer test tightening; the sim SHA Vihaan's docs pin | merged (PR #4) |
| lw-vi-shift-in-and-li-expansion | 4f3eb29 | 2026-10-06 | Rafael (socet149) | Early shift-in; still gitlinked by atalla-sim side branches and all gh-atalla-sim Fall branches | stale |
| fix_reg_allocation | 50a9375 | 2026-11-11 | James Erwin | Test-only duplicate of merged content | stale |
| inference_dev | dc2e751 | 2026-10-10 | PeterAKG | 2 commits on April base | abandoned |
| gh only: atalla_sim_mxn | b5f0c46 | 2026-11-26 | Nicha Muninnimit | Opcode 80 `vloop` (relu.vl, gelu.vl) prototype on base 4f3eb29 | active WIP, github.com only, not run |

Stale/dead: 3 merged helper branches (atalla-packetizer-integration, vecreg-spill-seth, and the above merged ones); gh main and April branches dead. Unpublished SHAs referenced elsewhere: ef513d0 (gitlinked by atalla-models branches sparsity and atalla-linalg-kernels, and checked out in Robert's live atalla-models working tree) and e28a737 / 31e0697 (Robert's local SP2/SP3 commits) exist on no remote.

### 3.3 atalla-sim (ITaP 14 remote branches; gh has 3 extra live ones)

| Branch | Head | Last commit | Owner | Purpose | Status |
|---|---|---|---|---|---|
| master | a7f2209 | 2026-11-25 | Rafael Pinheiro | v1.4.0: per-row scratchpad order, 16 KB icache default, decode-2 sync to RTL ef728963 | production (ran, section 2). Defaults differ from the RTL reference it cites: use `--icache-size 8192 --scpad-order pad` for that reference; RTL has since moved to 16 KB + per-row (0198ac7c, 3615cad1) |
| decode-2-support | df01ab7 | 2026-11-25 | Seth, Rafael | RTL decode-2 sync + ITaP pin bump; named in atalla-inference `.gitmodules` (pin 42245aa) | merged |
| scpad-row-order | 2ecab7b | 2026-11-25 | Rafael | scpad_order row/pad, icache size param; tag v1.4.0 | merged |
| model-runner | 7801ea4 | 2026-11-05 | Rafael + "Atalla Model Runner" | Merged `models/` (first copy of the runner, in-tree kernels); v1.3.0 | merged; `models/` not updated since 2026-11-05 |
| sim-usability | 4cf8487 | 2026-11-05 | Rafael | v1.2.0; merge 51c7468 is the SHA Robert's GEMM cycle study measured on | merged |
| graph-backend | 87628c6 | 2026-11-08 | Rafael | `atalla-sim graph` via MLIR atalla-graph `--plan-json`; gitlink a45a19f / branch `atalla-sim-backend` exist on no remote; Linalg kernel selection unwritten | unmerged, 5 ahead / 12 behind, not buildable by others |
| gh only: atalla_sim_mxn | 4b101b5 | 2026-11-23 | Nicha Muninnimit, nguye834 | MxN vector core v2, `vloop` relu/gelu | active WIP, not run |
| gh only: sparse_sim | 55bcca3 | 2026-11-16 | Vedant Sharma | 2:4 sparse MEISSA model, MNIST demo | active WIP, not run |
| gh only: aihw-int8 | c3f836a | 2026-11-08 | Adam Chen | INT8 MEISSA datapath | active WIP, not run |

Stale/dead: 8 (rafael-branch 2026-07, and seven 2025 branches including `main` and `integration`).

### 3.4 atalla RTL (ITaP; 112 remote branches, 31 with Fall commits)

| Branch | Head | Last commit | Owner | Purpose | Status |
|---|---|---|---|---|---|
| FA26_integration_memory | 40b7fcd9 | 2026-11-28 | Myles Querimit; Nikhil, Rafael, memory team | Full system: 4 scratchpads + caches on AXI -> DDR4, ELF flow (`tb/elf/elf2mem.py`), 8-kernel Verilator regression, AlexNet-small random + triangle | latest working (doc claim for RTL results; software half ran) |
| FA26_integration | 050c477d | 2026-11-19 | Myles, Abhiraj Jaswal, Nikhil | Core-only line; no `tb/elf`; branches still `imm<<2` | stale, 4 ahead / 69 behind the memory branch; cannot run current compiler output per the memory branch README |
| FA26_integration_immediate_scaling | f18a2baf | 2026-11-21 | Nikhil | Branch/jal `imm*5` (PR #97) | merged into memory branch 2026-11-28 |
| memory_FA26 | 6284518b | 2026-11-24 | Jack Zimmerman, Matthew Pung | AXI interconnect, DDR bridge | active WIP, 10 ahead |
| ddr_cntrl_sam_merge / ddr_cntrl | efda6be7 / 48561242 | 2026-11-08 / 11-03 | Sam Gutterman / Sandeep | DDR4 controller | active WIP |
| systolic_array_uvm | cab32687 | 2026-11-25 | Leo | Systolic array UVM | active WIP |
| Vector_Verification_F26 | 1c683616 | 2026-11-22 | Rishi Madipalli, Branden Cho | Vector core coverage | active WIP |
| bootloader_bzhuang | 2d583f24 | 2026-11-22 | Steven, Brian Zhuang | Bootloader with AHB top | active WIP, unmerged |
| structured_sparsity_F26 (+5 personal branches) | ea3c3910 | 2026-11-03 (personal to 11-19) | Edward Hu and group | 2:4 structured sparsity MEISSA | active WIP, unmerged |
| unstructured_sparse_tpu_priya | 99d7da5b | 2026-11-22 | Priya | Sparse TPU | active WIP, branched from main |
| new_datatypes | c2e48746 | 2026-10-30 | Adam Chen | MEISSA multi-dtype (FP16/BF16/E5M2/INT8) | active WIP |
| vector_core_chaining_f26 / vectorCore_newOps_f26 | e281f0e6 / c6732487 | 2026-11-12 / 10-15 | vector core team | Chaining; vreciprocal | active WIP |
| fix_stm_handshake, scheduler_integration_wu2091, FA26_*_tb, ScalarDecoderRegFileVerif | — | Oct–Nov | scheduler / verification | Unit TBs and fixes | active WIP |
| main | d3bc9375 | 2026-08-05 | — | Default; pre-semester | stale, 1357 behind |

Stale/dead: 81 branches without a Fall commit (including April in-repo `functional_sim*` branches). gh-atalla: stale; six Fall branch heads exist only there (contents not inspected).

### 3.5 atalla-inference, atalla-kernels, atalla-training-datasets (ITaP)

| Repo / branch | Head | Last commit | Owner | Purpose | Status |
|---|---|---|---|---|---|
| atalla-inference main | 0707ac4 | 2026-11-22 | Seth Baird / "Atalla Model Runner" | FX -> single ELF runner | latest working (ran, section 2); functional `verify_model` path broken |
| atalla-inference atalla-arch-support | 3c45004 | 2026-11-22 | same | Adapt to shift-in lw.vi semantics (removed B flip from `inference.py` only) | merged (PR #1) |
| atalla-inference kernel-organization | 4d75d91 | 2026-11-22 | same | Kernels moved to atalla-kernels submodule | merged (PR #2) |
| atalla-kernels main | 760e389 | 2026-11-22 | Seth Baird / "Atalla Kernels" | Kernel library | latest working for the 7 callable kernels |
| atalla-kernels model-runner-support | 918b926 | 2026-11-22 | same | Import + callable wrappers | merged |
| atalla-training-datasets main | c660570 | 2026-11-13 | Seth Baird | Datasets | in use |

Stale/dead: 0.

### 3.6 atalla-graph MLIR (ITaP; 3 branches)

| Branch | Head | Last commit | Owner | Purpose | Status |
|---|---|---|---|---|---|
| main | 7732b2d | 2026-10-25 | vihaanrc | StableHLO/Linalg text in -> verified Linalg text out; no backend | default; not built, not run |
| cleanup/atallac-backend | 4fc8200 | 2026-11-11 | vihaanrc | Normalize, BF16 precision rewrite, bufferize, schedule to 12 runtime kernels, arena planner, C emitter, scalar AtallaC runtime, MLP + AlexNet fixtures | unmerged, 6 ahead of main; compiler binary not built; host kernel tests ran (7 OK) |
| frontend_test | 644cca1 | 2026-09-27 | vihaanrc | Python frontend demo | ancestor of main; superseded |

Stale/dead: 0 beyond frontend_test. A fourth line exists only on Rafael's machine (commit a45a19f, branch `atalla-sim-backend`, adds `--plan-json`).

### 3.7 atalla-isa (ITaP; 2 branches)

main@918efe0 and ax02-dev@ed4d3f8 (both 2026-11-23, emminicha): no ISA content.

### 3.8 atalla-models (github.com; 12 remote branches)

| Branch | Head | Last commit | Owner | Team | Purpose | Status |
|---|---|---|---|---|---|---|
| main | a4bfa93 | 2026-11-16 | Robert Zhang | SB | FX per-node emitters, harness, workbench, GPT-2 blocks | works at own pins only (ran) |
| robert | 22f5b22 | 2026-11-04 | Robert Zhang | SB | Dev branch | merged (tree identical to main) |
| bench/gemm-schedule-cycle-study | d10b8c8 | 2026-11-22 | Robert Zhang | SB | weight_stationary / double_buffer GEMM schedules + atalla-sim cycle counts; imported into atalla-kernels/experimental/gemm | unmerged, 2 ahead. ran: basic cos 1.0 at own pins. Cycle-sim outputs are column-reversed (documented in its own doc line 57) |
| merge/inference-dev-into-main | 780b6da | 2026-11-22 | Robert Zhang (+ Aaditi's 2 commits) | SB | Conflict-resolved merge of schedule mode (forward + backprop) | unmerged. ran: 70 passed / 1 failed (alexnet_small backward adapter, torch 2.15). Its `basic` schedule on atalla-sim master: no halt at O2; 1,359,971 cycles and cos 0.49 without -O (from audit logs, not re-run by verifier) |
| inference-dev | 5802b97 | 2026-11-12 | Aaditi Vaval (on Peter KG's base) | Multi-tiling & training | Schedule mode forward + backprop | active WIP; ran: 58 passed / 3 failed |
| atalla-linalg-kernels-rafael | 468c5e0 | 2026-11-20 | Rafael Pinheiro (2) on Aman (9) | Compilers / sim | Linalg-named C kernels, 19 conv variants, ELF flow; source of atalla-kernels | unmerged; 24 conflicting paths vs main. ran: `tests/test_conv.py` 36 passed (functional leg). Pins compiler 0df04a9 (older than main's), fsim d3bff9d |
| atalla-linalg-kernels | bccb48f | 2026-11-07 | Aman Katyal | Compilers | Runtime-configured C kernels | superseded by -rafael; pins unreachable (fsim ef513d0) |
| sparsity | 159d7b5 | 2026-11-12 | Aditya Hegde | Sparsity | 2:4 packing, MEISSA transport | active WIP on May base 28d1421; fsim pin ef513d0 unreachable; merges into main without conflicts (merge-tree); not run |
| atalla-arch-training | d42b141 | 2026-10-30 | Aman | Compilers | Training kernels; re-landed as d750b14 (in main) | stale |
| atalla-arch-kernel-intrinsics | aded87b | 2026-10-29 | Aman | Compilers | Merged as PR #2 | merged |
| graph, vihaanc-dev | 73904ea, a1fac10 | 2026-04-07, 2026-04-23 | vihaanrc | SB | Spring work | abandoned |

Stale/dead: 2 (graph, vihaanc-dev). Local-only branches in Robert's checkout, on no remote: exp/cycle-sim, exp/four-scratchpad (pins unpublished fsim e28a737), exp/weight-stationary, exp/merge-readiness, exp/upstream-rebaseline (uncommitted `gemm.py` fix), dryrun/inference-dev, merge/robert-into-main.

---

## 4. How a model gets to each execution target today

### 4.1 Functional sim

- **Path in use by other teams:** `atalla-inference@0707ac4` — `build_model.py` FX-traces the model, emits one `graph_schedule.c` against `atalla-kernels/kernels.h`, `compile_kernels.py` compiles each C source through the ppci API (`atalla_c_to_ir` -> `optimize` O2 -> `ir_to_object(packetize=True)`, with a runner-set callee-save list x9, x11, x18–x27), links code + DRAM into `output.elf` (`api.link`, DRAM at 0x80000). `inference.py` converts the ELF to the functional sim's `.in` format and runs it with four scratchpads via `functional_fourpad.py`, a load-time source patch of the pinned sim (stock functional-sim d3bff9d supports only SP0/SP1). Evidence: ran `inference.py --weights weights/shapes-low.pt --image tests/tri_wide.jpg` -> triangle 99.0%, 2,902,293 packets; the checked-in RTL ELF reproduces the same count. `verify_model.py --backend functional` is broken at this SHA (ran: 9/9 FAIL; `tests/test_verify_model_backends.py` 1 failed).
- **Kernel-level path (compiler CI):** `atalla_cc --machine atalla -O 2 -p -S` then `functional_sim/build_compiler.py --prepacked`. Evidence: ran `test_validation_kernels/run_kernel_validation.py` at a9f5d529 + d3bff9db, all 12 pass.
- **atalla-models path:** `run_graph.py` -> `codegen/c_emitter.py` emits one standalone program per FX node -> `python -m ppci atalla_cc -m atalla -S` (no `-p`) -> `build_compiler.compile_asm` (legacy `schedule_program` packetizer) -> per-node `.in` on functional sim f159f0d (c_emitter.py:1631-1633, :1654). Evidence: ran, passes at its own pins; fails on d3bff9d. The compiler team documents the legacy scheduler as more permissive than hardware and no longer uses it (`KERNEL_STATUS.md:15-16, 56`).

### 4.2 atalla-sim (cycle-accurate)

- **Path in use:** the same atalla-inference ELF, loaded by atalla-sim's `src/scheduler/elf.py`. Evidence: ran `verify_model.py --backend cycle-accurate` basic 36,940 cycles and alexnet_small 4,772,253 cycles (22/22) on atalla-sim 42245aa. Cycle counts depend on the atalla-sim SHA: basic is 35,643 on a7f2209 (ran).
- **Older copy:** `atalla-sim models build|verify` (in-repo `models/`, frozen 2026-11-05, same `kernels.h`). Evidence: ran `models verify basic` on a7f2209, PASS 36,515 cycles. alexnet_small through this copy: not verified.
- **Kernel-level:** `atalla_cc -O 2 -p` via `src/atalla/toolchain.py`; ran `atalla-sim bench`, 17/17 frozen programs match baseline.
- **atalla-models:** no supported path. ran: per-node `matmul.in`, `add.in`, `relu.in` hang on atalla-sim master ("EX1 takes one instruction a packet"). Robert's cycle study compiled individual GEMM C files with the atalla-sim toolchain on v1.2.0 (51c7468); outputs are column-reversed relative to reference because of weight-load order.
- **MLIR atalla-graph:** `atalla-sim model plan.json` stub on master (doc claim: hand-written-Linalg MLP, 5 ops, 2,983 cycles, using functional-sim handwritten gemm/add/relu kernels and a plan from Rafael's local atalla-graph build). Not reproducible from published repos.

### 4.3 RTL

- **Whole model:** `itap-atalla@FA26_integration_memory:tb/elf/alexnet_small` — prebuilt `alexnet_small.elf` and `shapes_triangle.elf` from atalla-inference 0707ac4 + atalla-kernels 760e389 + compiler 4830deaa, converted by `tb/elf/elf2mem.py` (boot stub, jump rebasing for slots 1–3, which is a no-op for these ELFs), run by `run_alexnet.sh`, checked by `check_alexnet.py` against `expected.json` (PyTorch, atol 0.01 / rtol 0.03) or `*_fsim.json` (exact). Evidence: README read; sha256 of `shapes_triangle.elf` equals a fresh atalla-inference build (ran); functional-sim half reproduced 22/22 bit-exact (ran). RTL cycle counts and pass status: doc claim. For the trained triangle model 8 of 22 layers are outside atol vs PyTorch; the RTL criterion there is bit-exactness vs the functional sim.
- **Kernel-level:** `tb/unit/memory/axi_adapters/system_prog/kernels` — eight programs (p1_add … p8_gelu) adapted from the compiler's `test_validation_kernels`, built with `atalla_cc -O 2 -p -S` + `build_compiler.py --prepacked` (compiler f6696bec, fsim d3bff9db), PyTorch goldens, Verilator workflow on PRs. Whether all eight pass on RTL after the 2026-11-28 bf16 scalar change: not verified.
- **atalla-models:** not referenced anywhere in the RTL repo (`git grep` at 40b7fcd9: no hits). It has no ELF output.
- **MLIR atalla-graph:** nothing has run on RTL.

Hardware contract software must match (read at 40b7fcd9): 40-bit instructions, 4 per packet (20 bytes); 256 scalar / 256 vector / 16 mask registers, vector length 32; 4 scratchpads of 32x32; 16 KB direct-mapped icache, 64-byte lines; branch target = packet PC + imm*5, JALR = rs1 + imm*5; boot at PC 0 with stub setting x2; program ends with `halt.s`; no segment below 0x28; scalar BF16 passed as an fp32 pattern with BF16 in bits [31:16].

---

## 5. Model / graph-compiler family tree

```
vihaanrc/atalla-graph (github, FX, spring; last commit b9fa280 2026-03-31)   [abandoned]
        |  (predecessor in spirit; no shared git history verified)
        v
atalla-models (github.com/Purdue-SoCET, FX)  -- main a4bfa93 (Robert)
        |
        +-- 28d1421 (2026-05-01) --------------------------------------------+
        |        |                                                           |
        |        +--> gh atalla-models-inference (fork, frozen, unused)      |
        |        +--> 2026-11-04 filtered import of 11 FX files              |
        |               ("Atalla Model Runner" identity)                     |
        |               +--> atalla-sim/models  (merged 11-05, frozen)       |
        |               +--> ITaP atalla-inference main 0707ac4  [IN USE]    |
        |                                                                    |
        +-- branch atalla-linalg-kernels (Aman) -> -rafael 468c5e0 --+       |
        +-- branch bench/gemm-schedule-cycle-study d10b8c8 ----------+       |
        |                                                            v       |
        |                         2026-11-22 subtree import -> ITaP atalla-kernels 760e389 [IN USE]
        +-- branches inference-dev (Aaditi, Peter), sparsity (Aditya): still on atalla-models

ITaP atalla-graph (C++/MLIR, vihaanrc, root 644cca1 2026-09-27)   separate root, no shared code
        +-- Rafael's local fork (a45a19f, --plan-json), unpublished
              +--> atalla-sim graph-backend 87628c6 (unmerged) and `atalla-sim model` stub on master
```

Who uses which (evidence in sections 2–4):

| Stack | Kernel ABI | Output | Users |
|---|---|---|---|
| atalla-inference + atalla-kernels | `GlobalTile*` descriptors, `*_kernel` entry points, 32x32 BF16 tiles, storage_layout 0/1/2 | one linked ELF + manifests + `numerical_report.json` | RTL integration (Myles, 2026-11-28), atalla-sim users, Seth. Models: `basic`, `alexnet_small` only |
| atalla-sim/models | same `kernels.h` (0 diff), older in-tree kernel files | one ELF | atalla-sim docs; frozen copy |
| atalla-models main | none (standalone `main()` per node, parameter table at address 60) | per-node `.in` | Robert only. Unique coverage: layernorm, softmax, GELU, SDPA/attention, ViT micro, GPT-2 blocks, backward ops, benchmark harness and workbook |
| atalla-models side branches | mixed | — | inference-dev (Aaditi, multi-tiling/training), sparsity (Aditya), linalg-kernels (Aman, Rafael; now harvested into atalla-kernels) |
| ITaP atalla-graph (MLIR) | ABI v3: `atalla_*(arena, AtallaBufferView*)`, dense arena-relative views | `graph_schedule.c/.h`, `.kernels.c/.h`, `dram.bin`, `plan.json` (abi_version 3) | No consumer. Rafael's unmerged atalla-sim branch targets a different plan schema (`atalla-graph-plan-v1/v2`) from an unpublished fork |

Divergence of the shared FX files (blob comparison): `export_fx.py`, `lower_modules.py`, model definitions identical in all copies; `fx_capture.py` and `tile_planner.py` changed only in atalla-models; `memoryallocator.py` changed only on the ITaP side; `generate_schedule.py` differs in all three (atalla-models, atalla-inference, atalla-sim/models). The November import rewrote history, so there is no git merge path between them.

Three independent "graph -> kernel schedule + DRAM layout" implementations exist: (a) atalla-graph `Schedule.cpp` / `MemoryPlanner.cpp` / `CEmitter.cpp`; (b) Rafael's Python `src/atalla/graph` + `model_runner.py` in atalla-sim; (c) FX `generate_schedule.py` + `tile_planner` + `memoryallocator`. Only (c), in its atalla-inference form, produces ELFs that ran real models in this audit.

---

## 6. Vihaan's work this semester

All Fall 2026 commits by vihaanrc are in ITaP `atalla-graph`: 11 commits on 4 calendar days. `git log --all --author` across all 18 clones shows no other Fall commits; his last atalla-models commits are 2026-04-23 (`vihaanc-dev`) and 2026-04-07 (`graph`).

| Date | Commits | Content |
|---|---|---|
| 2026-09-27 | 1 | Python frontend demos: torch.export / JAX / TF -> Linalg text via torch-mlir / StableHLO (507 lines Python). Branch `frontend_test`. |
| 2026-10-12 | 2 | Rewrite as native C++ MLIR CLI (`Compiler.cpp`, `Driver.cpp`, 237 lines): StablehloLegalizeToLinalg + canonicalize + CSE + verify. |
| 2026-10-25 | 2 | add, linear+ReLU and 4-8-3 MLP exporters for PyTorch / JAX / TF; `tests/test_cli.py` (12 tests). Head of `main` (7732b2d). |
| 2026-11-10 – 11-11 | 6 | On `cleanup/atallac-backend` (4fc8200), not merged to main; 64 files, 7,323 insertions vs main: `Normalize.cpp`, `Precision.cpp` (F32 accumulation -> strict BF16), `Bufferization.cpp`, `Schedule.cpp`, `MemoryPlanner.cpp`, `CEmitter.cpp`; `--emit=c`; kernel ABI v3 with 12 runtime entry points; scalar AtallaC runtime (412 lines C); AlexNet 1x3x224x224 fixture; validation tools; docs. Totals on this branch: 2,273 lines C++, 2,605 Python, 1,111 Markdown, 50 test functions in 7 files. |

No commits after 2026-11-11.

What runs (executed in this audit):
- `python3 tests/test_kernels.py cc` on the cleanup branch: 7 tests OK (host BF16 reference kernels against an exact-rational oracle).
- The runtime C files compile to assembly with ppci atalla-arch a9f5d529 (`-m ppci atalla_cc -m atalla ... -DATALLA_ATALLAC -S -p -O 2`, 6,824 lines). Assembly only; not encoded or simulated.

What does not run or was not verified:
- The compiler binary was not built (CMake FetchContent source build of LLVM 2b8bff6 and StableHLO 9d0b3cc; no ninja/LLVM available; roughly 1 hour per atalla-sim docs). Consequently `test_cli`, `test_backend`, `test_precision`, `test_runtime`, `test_alexnet`, the 46-call AlexNet schedule and its "zero bit mismatches" host result are not verified.
- The repo's own toolchain gate (`tools/build_atallac.py` compiler ABI check) rejects upstream ppci at both aa7bdbf (the pinned SHA) and a9f5d529: registers x9, x11, x18–x27 are in neither caller_save nor callee_save (ran the check). `docs/ATALLAC.md:131` states validation used "a temporary checkout with that correction". Equivalent fixes exist unmerged in ppci: Robert's 0cdfd24d (2026-11-04) and `atalla-arch-scalar-register-pool` (Aman / James, 2026-11-20/25).
- "MLP validated on functional sim": stated in `docs/ATALLAC.md:164-171` (5-call MLP, packetized, functional-sim 6fc1914, patched ppci). The cited `artifacts/mlp/atallac-validation/validation.json` is under a gitignored directory; no log or report is committed. Not reproduced.
- "AlexNet schedule validated": per `docs/ALEXNET.md`, a structural schedule (46 calls, 198,699,392-byte arena) plus a host-only numerical check with synthetic weights (seed 7); line 192 states simulator/hardware execution and trained-weight accuracy "remain outstanding"; `tools/validate_alexnet.py` records `full_atalla_simulator_execution: False`.
- Nothing from this repo has run on atalla-sim or RTL.

Properties of the emitted target code (read):
- `runtime/atallac/Kernels.c:3-19`: matmul, conv and pooling are scalar loops over `atc_bf16_mul` / `atc_bf16_add`, which are inline `asm("mul_bf")` / `asm("add_bf")` (`Arithmetic.c:39-51`). Only `VectorAdd.c` uses scratchpad/vector operations. No `gemm`, no 32x32 tiling, no conv-as-GEMM. `docs/ATALLAC.md:22-23` lists tiled GEMM and conv as future work.
- Linalg coverage (`docs/linalg-operation-coverage.md`, 105 rows): 95 Unsupported, 7 routed to a named runtime kernel, 2 "body matching", 1 "region terminator". Named `linalg.add` is listed Unsupported; elementwise add is matched through generic/map bodies.
- Models in tests: 4-8-3 MLP and torchvision-shape AlexNet. No softmax, layernorm, attention, GELU, batchnorm.

Interfaces to other work (read):
- No repo consumes ITaP atalla-graph. No `--plan-json` flag exists on any of its three branches; `CEmitter.cpp:218` emits a `plan.json` with `abi_version` 3, a different schema from the `atalla-graph-plan-v1/v2` that atalla-sim (`model_runner.py:50`, `graph/plan.py:25`) expects.
- Kernel ABI v3 shares no symbols with `atalla-kernels/kernels.h`. Aman's and Rafael's Linalg-named kernels (now in atalla-kernels) are not targeted by `Schedule.cpp`.
- `Startup.c` uses address 60 for a 3-word config (arena base, bytes, status); atalla-models uses address 60 for a per-kernel parameter table (`kernels/common.py:5`). Same address, different meaning.
- Per the Discord digest (second-hand, not code): Rafael's questions to Vihaan on 10/30 and 11/15 about the plan interface have no recorded reply.

---

## 7. Software Benchmarking alignment matrix

Effort figures are synthesizer estimates in person-hours, not measured.

| Interface | State | Evidence | Concrete action | Effort (h) |
|---|---|---|---|---|
| Compiler (aihw-ppci-compiler) | **Drifted.** atalla-models pins 351b5fab (2026-11-03), 20 commits behind the downstream pin 4830deaa and 26 behind tip. AtallaC surface unchanged (`git diff 351b5fab a9f5d529 -- ppci/lang` empty), so a compiler-only bump is safe. atalla-models compiles without `-p` and packetizes with the legacy sim scheduler, so its packet / slot metrics are not comparable to compiler CI or atalla-sim. Robert's fix branch 0cdfd24d is unmerged and conflicting; its imm12 half is duplicated by Aman's c5ffd34b; its float-literal lexer fix is unique and the bug reproduces at tip; its call-clobber fix addresses a bug still on atalla-arch (`arch.py:257-258`), duplicated by `atalla-arch-scalar-register-pool` | ran: atalla-models `tests/kernels` 24/24 with tip compiler + old sim; ran repros of `addi 2048`, `1e-05`, `0.5f` at a9f5d529; c_emitter.py:1631-1633, 1654; `git merge-tree` 4 conflicts | (1) Bump pin to 4830deaa together with the functional-sim bump. (2) Switch `c_emitter` to `atalla_cc -O 2 -p -S` + `compile_prepacked_asm`; relabel existing numbers "legacy scheduler". (3) Rebase the float-literal fix + tests onto atalla-arch as a small PR; tell Aman / James about 0cdfd24d's call-clobber test so one caller_save fix lands. (4) Fix `tests/kernels` so the selected compiler is the one imported (the `atalla_cc` wrapper re-execs `python -m ppci`; `ATALLA_COMPILER_PATH` alone does not select it) | 2 + 10 + 6 + 2 |
| Functional sim | **Conflict.** atalla-models pins f159f0d; everyone else pins d3bff9d, which changed lw.vi to shift-in at column 0 (weights must be loaded last-to-first, or pre-reversed in data as atalla-inference does). Robert's live working tree has submodules checked out at unpublished ef513d0 / fda4960, not the committed pins, and `~/.venvs/atalla` has a `ppci.pth` pointing at `poster-exp/base` | ran: main + d3bff9d -> basic cos 0.490, alexnet_small 0.922; `gemm.py:24-31, 102, 213-227`; `git diff f159f0d d3bff9d -- src/functional_sim.py`. A fix exists uncommitted in `poster-exp/upstream-rebaseline` with `REPORT.md` (14 runs rc 0 on compiler f6696bec + fsim d3bff9d, cosine unchanged, dynamic packets +2 to +16%; not re-run in this audit). That report records a non-terminating `while (wi >= 0)` loop; functional-sim main compares branches unsigned (ran: 31 of Aman's 51 signed-semantics tests fail on main), which is consistent but the root cause was not isolated | Commit the `gemm.py` reversal (also `flash_sdpa` and any other `load_weights` loops), bump to d3bff9d + 4830deaa in the same commit, re-run all baselines, regenerate the workbook. Make `run_graph.py` exit non-zero on validation failure. Run `git submodule update` in the live checkout. Re-check when `sim-scalar-signed-semantics` merges | 8–12 |
| atalla-sim (cycle-accurate) | **No working interface.** No atalla-sim pin in atalla-models. Per-node `.in` files hang on atalla-sim master; the schedule-mode `graph_schedule.c` does not produce correct output there. GEMM cycle-study numbers were taken on v1.2.0 (51c7468) with column-reversed outputs; re-run on a7f2209 gives baseline 38,722, double_buffer 35,414 (-8.5%), weight_stationary 29,695 (-23.3%) vs the doc's 39,625 / 36,696 / 28,763. `docs/benchmark_metrics.md` still says cycles cannot be measured | ran: three `.in` files hang ("EX1 takes one instruction a packet"); ran: 4 GEMM programs on a7f2209 (logs under scratchpad `repoaudit/sim/pr5`); schedule-mode result from audit logs only | Re-measure the GEMM study on atalla-sim v1.4.0 after the weight-order fix, quoting the atalla-sim SHA and config (16 KB icache, row order); rewrite the "not measured" section and section 4 of the cycle-study doc; send the corrected summary to atalla-kernels `experimental/gemm`. Take cycles for whole models from atalla-inference ELFs (below) rather than from atalla-models output | 8 + 4 |
| RTL (itap-atalla) | **No interface.** RTL consumes atalla-inference ELFs and compiler validation kernels; no reference to atalla-models. atalla-models has no ELF output | `git grep` at 40b7fcd9: no hits; `tb/elf/alexnet_small/README.md:60`; ELF sha256 match (ran) | Do not describe atalla-models as the path to RTL. For cross-reference numbers, use the two checked-in ELFs (sha256 1d56f6d4…, d536687f…) and the README's reference counts. If SB wants its own model on RTL, it must deliver one linked ELF + `expected.json` in `check_alexnet.py` format, which in practice means going through atalla-inference | 2 (docs) |
| ISA | **Aligned on encodings; no authoritative document.** atalla-models emits only AtallaC intrinsics, all still present. The four code tables (functional sim 77, atalla-sim 79, RTL 79, compiler 70 encodable) agree on shared opcodes. `atalla-isa` is empty templates. Local April CSVs are stale. `pipelining_latency_model.py` calls `L_scpad=520` authoritative; that value exists only in the functional sim's legacy heuristic table. Open semantic differences across implementations: signed vs unsigned branches (functional-sim main), jalr scaling (sims rs1+imm, RTL rs1+imm*5), tpop/tpus absent from functional sim and compiler encoder. A `vloop` relu/gelu opcode (80) prototype exists only on github.com `atalla_sim_mxn` branches | parser.py:93-106; opcode-table diff (ran by ISA audit); `atalla-isa` trees read; latency tables read | Use code as the ISA reference (compiler `ppci/arch/atalla`, functional-sim `opcode_table.py` / `decode.py`, atalla-sim `docs/known-differences.md`). Remove the "authoritative" wording and the 520 constant's status from SB docs; take DMA cost from atalla-sim. Replace local CSVs with atalla-sim's `tests/scheduler/data/atalla_isa_sheet.csv` | 3 |
| Kernels library | **Superseded / duplicated.** atalla-kernels is the library other teams link; it was harvested from atalla-models branches and has since changed (7 files gained callable entry points). atalla-models' Python emitters (`kernels/*.py`) are a second source for the same operations. atalla-kernels has static, non-callable copies of layernorm, softmax, gelu, avgpool, batchnorm, flash_sdpa; `capabilities.json` marks avg_pool2d unimplemented. Two unreconciled `flash_sdpa_n32d32.c` fixes exist (atalla-models main blob 228ac8f, Robert b6c794e; atalla-kernels blob 04a296f, Aman) | blob comparison 60 same / 8 changed / 1 new (ran); README provenance; `capabilities.json` | Contribute kernels to atalla-kernels by PR instead of extending `atalla-graph/kernels/*.py`. First candidates: callable layernorm, softmax, GELU, SDPA entry points with `capabilities.json` entries and numerics tests; reconcile the two SDPA fixes. Report the stale `COMPILER_BASELINE` | 30–50 for the four transformer kernels |
| Inference / model runner | **Superseded for inference-to-ELF; atalla-models ahead only on operator coverage and measurement.** atalla-inference supports `basic` and `alexnet_small`; atalla-models additionally runs ViT micro and GPT-2 blocks per-node on the old sim. atalla-inference emits `numerical_report.json`, `kernel_manifest.json`, `inference.json`; the SB harness reads none of them. atalla-inference has no CI; its functional `verify_model` path is broken | ran results in section 2; `verify_model.py:95, 103` vs `inference.py:133-136`; file lists | (1) Send Seth the `verify_model.py` fix (remove the B flip, pass 4 scratchpads via `functional_fourpad`). (2) Add an ingest path so the SB harness / workbook consumes atalla-inference builds (ELF + reports + atalla-sim cycles). (3) After the kernels row, add schedule bindings so transformer blocks reach the ELF path. (4) Add a minimal CI to atalla-models (submodule init + basic validate) | 1 + 12–16 + 20–30 + 3 |
| MLIR graph (ITaP atalla-graph) | **No interface; conflicting ABI.** No consumer; kernel ABI v3 and plan.json do not match atalla-kernels or atalla-sim's expected schema; target runtime is scalar; backend on an unmerged branch; validation artifacts uncommitted | section 6 | Decide whether to continue (section 8, decision 2). If yes: merge `cleanup/atallac-backend`, commit the validation artifacts, agree one plan schema with Rafael and publish it (and get his a45a19f pushed), retarget `Schedule.cpp` / `CEmitter.cpp` to GlobalTile descriptors and `*_kernel` calls, drop the private scalar runtime. If no: label it standalone research code in reports | 6 (merge, artifacts, schema agreement) + 40–80 (retarget) |
| Multi-tiling / training | **Drifted.** Aaditi's schedule-mode forward + backprop is on `inference-dev` (compiler 0df04a9, fsim 13ad7e5, both behind); resolved merge exists only on unmerged `merge/inference-dev-into-main`. atalla-inference has no training-on-Atalla support, so this work has no home outside atalla-models | ran: inference-dev 58 passed / 3 failed; merge branch 70 passed / 1 failed; `git merge-tree` 8 conflicting files | Fix the remaining alexnet_small backward-adapter failure, land the merge branch after the pin bump, ask Aaditi and Peter to rebase onto main; validate the basic schedule on atalla-sim before calling it done | 6–10 |
| Sparsity | **Drifted.** `sparsity` (Aditya) is based on the May commit and gitlinks an unpublished functional-sim SHA, so it cannot be checked out with submodules; merge-tree into main shows no conflicts. Sparse hardware models are on github.com-only atalla-sim `sparse_sim` and unmerged RTL branches | `git ls-tree origin/sparsity`; `git cat-file -e ef513d0` fails in both sim clones; merge-tree | Ask Aditya to rebase onto main's pins (after the bump). Add a CI step that runs `git submodule update --init` so an unreachable pin cannot land | 3 |

---

## 8. Recommended baseline and decisions

### 8.1 Baseline

**A mutually compatible set was verified for the inference path (functional sim and atalla-sim executed here; RTL by doc claim plus byte-identical ELF):**

| Component | Repo @ branch @ sha |
|---|---|
| Model runner | SoCETOrganization/atalla-inference @ main @ 0707ac4 |
| Kernels | SoCETOrganization/atalla-kernels @ main @ 760e389 |
| Compiler | SoCETOrganization/aihw-ppci-compiler @ atalla-arch @ 4830deaa |
| Functional sim | SoCETOrganization/atalla-functional-sim @ main @ d3bff9d |
| Cycle-accurate sim | SoCETOrganization/atalla-sim @ (decode-2-support, now in master) @ 42245aa |
| Datasets | SoCETOrganization/atalla-training-datasets @ main @ c660570 |
| RTL | SoCETOrganization/atalla @ FA26_integration_memory @ 40b7fcd9 |

Caveats: use `inference.py` or `verify_model.py --backend cycle-accurate`; the functional `verify_model` path is broken at this SHA. Only `basic` and `alexnet_small` are supported. Forward compatibility was checked for compiler a9f5d529 + atalla-sim a7f2209 (ran: basic 9/9 PASS, 17 kernel numerics tests pass; basic cycles change to 35,643); alexnet_small at those heads was not run, so quote cycle counts with the atalla-sim SHA.

**No verified set includes atalla-models.** atalla-models main a4bfa93 is self-consistent only with compiler 351b5fab + functional_sim f159f0d, which no other repo uses. The candidate that would bring it onto the shared set (the uncommitted `poster-exp/upstream-rebaseline` change, run on compiler f6696bec + fsim d3bff9d) is not committed and was not re-run in this audit.

**No verified set includes ITaP atalla-graph.** The only branch with a backend is cleanup/atallac-backend @ 4fc8200; it was not built.

### 8.2 Decisions the team must make

1. **Role of atalla-models.** Either (a) reposition it as the benchmarking and analysis layer over atalla-inference artifacts and contribute operators upstream to atalla-kernels / atalla-inference, or (b) keep it as an independent model path, which requires re-pinning, the weight-order fix, the compiler packetizer, an ELF link step and atalla-sim validation before any number is comparable. The code evidence is that other teams consume (a)'s upstream, not atalla-models.
2. **MLIR atalla-graph: continue, retarget, or stop.** If continued, it needs one owner-agreed plan schema with atalla-sim and a decision to emit the GlobalTile ABI; as written it exercises the accelerator only for elementwise add.
3. **One owner for the FX front end.** Three copies have diverged with no merge path. Options: treat atalla-inference's copy as upstream and port atalla-models' `fx_capture` / `tile_planner` changes there, or accept a permanent fork and align only at artifact level (schedule C, DRAM image / ELF, manifests).
4. **Kernel ownership and weight-order convention.** Confirm atalla-kernels as the single kernel library, and state per kernel which side owns the lw.vi reversal (compiler validation kernels reverse the loop; atalla-inference pre-reverses packed weights; atalla-models does neither).
5. **Where training and sparsity work lives.** Both currently branch from atalla-models and have no counterpart in atalla-inference.
6. **Hosting.** atalla-models is the only active repo not on ITaP.
7. **Reporting.** Reword poster / report statements to match evidence: atalla-models numbers are functional-sim f159f0d with the legacy scheduler; the MLIR MLP sim run and AlexNet schedule check are documented on an unmerged branch without committed artifacts.
8. **Upstream fixes owed by or to SB:** float-literal lexer fix; call-clobber fix (one of 0cdfd24d or `atalla-arch-scalar-register-pool`) into atalla-arch; `verify_model.py` functional path; SP2/SP3 support in atalla-functional-sim (currently a runtime source patch in atalla-inference and an unpublished commit on Robert's machine).

---

## 9. Not verified / open questions

Not verified by anyone in this audit:
- Any RTL simulation: Verilator cycle counts 6,058,305 and 9,703,180, RTL bit-exactness, and whether all eight unit kernels pass after the 2026-11-28 bf16 scalar change (no simulator available; no logs in the repo).
- atalla-sim cycle count for the triangle case (7,639,820); alexnet_small through `atalla-sim models verify`; alexnet_small on compiler a9f5d529 + atalla-sim a7f2209; Ramulator / DDR4 configuration; `make native`.
- atalla-inference: `verify_model.py --backend functional` for alexnet_small after the one-line fix; `test_shapes_inference_backends` cycle-accurate case (about 90 minutes).
- ITaP atalla-graph: that the compiler builds; all binary-dependent test suites; the MLP functional-sim run; the 1,037-element vector-add run; AlexNet host numbers.
- atalla-models: the 14 rebaseline runs in `poster-exp/upstream-rebaseline/REPORT.md`; root cause of the non-terminating `while (wi >= 0)` loop; whether legacy-scheduled packets pass `ci.packet_legality`; the schedule-mode result on atalla-sim (1,359,971 cycles, cos 0.49) beyond reading logs; cause of the 128-word DRAM difference in the `--golden` run and of the O2 GEMM miscompile (19,789 cycles, cos 0.24); the 402 / 39 / 2 and 61 / 5 test counts on the linalg branches; cause of all-zero output in `test_gemm_runtime_shapes`; sparsity branch (not run).
- Compiler: `ci.stress`, `ci.determinism`, the regression step; actual CI results on the self-hosted runner; whether CI runs at all on ITaP GHE; PR numbers and review states (no network used; inferred from merge commits); the "bf16 wrong half" compiler fix (no matching commit found).
- atalla-kernels: the ~60 standalone kernels; standalone `gemm.c` under the shift-in sim.
- github.com-only branches: `atalla_sim_mxn`, `sparse_sim`, `aihw-int8`, six `gh-atalla` heads (read or listed only).
- People: team labels; that the "Atalla Model Runner" / "Atalla Kernels" / "Atalla Development" identities are operated by Seth Baird; that Prowl-113 is James Erwin; that Nicha Muninnimit is emminicha; Aman's surname appears only via email `katyal0@purdue.edu`.
- The Google Sheet ISA source and the latency CSVs cited in code comments; the "AI HW Relevant Branches" note (not found in any clone).

Open questions:
1. Branch / jump immediate units: atalla-sim decode and functional-sim d3bff9d decode differ by a factor of 5 on `jal` in atalla-sim's differential test; RTL scales by 5 from the packet PC; the cycle-study doc records an 11/22 agreement on packet units. Which convention is final, and will frozen images move again?
2. When will `sim-scalar-signed-semantics` (functional sim) and `atalla-arch-scalar-lowering` (compiler) merge? Both change the production pin pair.
3. Will Rafael publish atalla-graph commit a45a19f (`--plan-json`), and which plan schema is the interface?
4. Will `atalla-sim/models` be retired in favour of atalla-inference, and will atalla-inference move its atalla-sim pin to master (v1.4.0 defaults change cycle counts)?
5. Will atalla-functional-sim gain SP2/SP3 natively?
6. When will `atalla-isa` hold real content, and does ax02 (`vloop` relu/gelu, MxN registers) replace software GELU kernels?
7. Do any atalla-models kernels pass scalars in the old low-half BF16 convention (would read as 0 on RTL)? Not audited.

Leftover audit state (safe to delete, then `git worktree prune` in each audit clone): worktrees and logs under `/private/tmp/claude-501/-Users-robertzhang-Documents-GitHub-aihw-atalla-models/43002a6e-c4c9-42dc-946d-da035146a080/scratchpad/repoaudit/` and `/Users/robertzhang/Documents/GitHub/aihw/audit-clones/itap-atalla-graph-wt-cleanup`. Nothing was modified in atalla-models or poster-exp; nothing was pushed.
