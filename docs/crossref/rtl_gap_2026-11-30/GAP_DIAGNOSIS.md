# Why the RTL takes more cycles than atalla-sim

Date: 2026-11-30. Software Benchmarking.
Work directory: `/Users/robertzhang/Documents/GitHub/aihw/sem-close/rtl-run/gapdiag/`

Setup:
- **RTL:** SoCETOrganization/atalla `FA26_integration_memory` @ 40b7fcd9. Built with Verilator 5.028 (Docker `verilator/verilator:v5.028`). The behavioural DDR model was resized to 4 MB, and its default `+axi_lat=1` was kept. This is the same build as the earlier RTL run.
- **Sim:** atalla-sim a7f2209 default config (16 KB I$, per-row scratchpad order, fixed 6-cycle DRAM), run with `tools/run_kernel.py`.
- **Inputs:** the same 16 ELF/kernel images as `results/results.json`.

Labels: **[M]** means measured, **[I]** means inferred.

## Bottom line

1. **The main cause is the RTL's SRAM-mode register files.** This is now confirmed on the RTL itself [M]. I rebuilt the same RTL with `reg_file` set to `USE_SRAM=0`, the legacy register-file FSM that atalla-sim models. The results:
   - The extra cycles disappear on most programs. gpt2_attn drops from +9.7% to **+0.4%** over the sim, basic from +14.5% to +4.9%, and layernorm_smoke from +11.2% to +4.4%.
   - The same kind of change in the simulator (opt-in `ATALLA_RF_SRAM=1` patch) predicts the RTL's register-file cost almost cycle for cycle. For example, basic 3,545 predicted vs 3,432 measured, gpt2_attn 7,171 vs 6,825, p5_gemm 552 vs 550, and p7_softmax 66 vs 65.
   - Outputs are unchanged. The DRAM dumps of the legacy-RF builds are byte-identical to the baseline RTL on every program that finished.
2. **What is left after that (measured on kernels with per-packet traces):**
   - **(a) SDMA transfers in the RTL move one whole 64 B line per row, serialised.** Each row costs about 18 cycles: AW, 8 W beats, then B before the next AW. The sim moves only the row's bytes, pipelined. On p5_gemm, each 4-row x 8 B `scpad.st` costs 78 cycles on RTL vs 18 in the sim (x4 stores, about +250 cycles). Each small `scpad.ld` costs about +16 to +20 for the packet waiting on it.
   - **(b) The end of every kernel is about 63 to 67 cycles longer on RTL.** Last issue to "Halted and flushed" is 217-221 RTL cycles against 150-158 in the sim. The final `scpad.st` takes about +35 (p1_add: RTL 78 cycles, sim 43), and the D$ flush takes about +31 (RTL 144, sim 113).
   - **(c) The sim over-charges vector reductions and some vector-lane packets.** On p7_softmax, `rsum.vi` waits 17 cycles in the sim vs 6 on RTL, `sub.vv` 34 vs 19, and `vmov.vts` 36 vs 21. This makes the RTL *faster* than the sim on vector work. That offset, not divide/sqrt, is why p3_layernorm and p7_softmax showed near-zero gaps. The earlier divide/sqrt guess is wrong: `sqrt.bf` differs by -1 cycle and `rcp.bf` by +4.
3. **Why the gap differs by program:** the size of the gap tracks how much of the run is *issue-bound*, not memory-bound.
   - **AlexNet** (95% of ops scalar, im2col; 2% of cycles waiting on SDMA) is at +30%.
   - **The transformer ELFs** (58-71% scalar ops; about 19% of sim cycles stalled on SDMA) are at +10% to +22%.
   - **The register-file cost** is about one cycle per issued packet, and it shows only where issue is the bottleneck.
   - **Kernels** additionally carry the fixed ~65-cycle end difference (item 2b), which is about 9% of a 700-cycle kernel and nothing on a model.
4. **Remaining unexplained share:**
   - **Model ELFs:** +0.4% to +4.9% after removing the register-file effect on the RTL.
   - **AlexNets:** +3.9% / +5.1% after the sim model of the register file, plus the D$ READ_LATENCY 2 / LSU depth 8 config. On the RTL itself, making only the scalar register file legacy removes 68% of the AlexNet random gap (6,058,305 -> 5,097,560 cycles). It also removes the 2,944 extra I$ fills (55,452 -> 52,511 vs sim 52,507), so those were a side effect, not an icache difference.
   - **Kernels:** most of the remaining +10% to +15% on p1/p2/p4/p5/p8 is items 2a and 2b. I did not model 2a/2b in the sim, so the exact closure there is not measured.

## 1. How the gap varies across programs [M]

"RTL vs sim+SRF+dc2" is the RTL against the sim with the SRAM register-file model plus D$ READ_LATENCY 2 and LSU depth 8.

| program | RTL | sim base | gap | packets | extra RTL cyc/packet | scalar-op share (sim mix) | sim cycles in stall:hazard:sdma | sim + SRF model | gap closed | sim + SRF + dc2 | gap closed | RTL vs sim+SRF+dc2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1_add | 734 | 619 | +18.6% | 80 | 1.44 | 77% | 0% | 657 | 33% | 681 | 54% | +7.8% |
| p2_maxpool | 1,756 | 1,433 | +22.5% | 220 | 1.47 | 72% | 1% | 1,558 | 39% | 1,580 | 46% | +11.1% |
| p3_layernorm | 1,607 | 1,586 | +1.3% | 143 | 0.15 | 66% | 3% | 1,604 | 86% | 1,625 | 186% | -1.1% |
| p4_conv | 1,317 | 1,113 | +18.3% | 103 | 1.98 | 72% | 5% | 1,165 | 25% | 1,180 | 33% | +11.6% |
| p5_gemm | 7,567 | 6,302 | +20.1% | 1,120 | 1.13 | 78% | 5% | 6,854 | 44% | 6,891 | 47% | +9.8% |
| p6_relu | 839 | 709 | +18.3% | 83 | 1.57 | 74% | 6% | 760 | 39% | 781 | 55% | +7.4% |
| p7_softmax | 1,200 | 1,193 | +0.6% | 124 | 0.06 | 77% | 4% | 1,259 | (overshoots) | 1,280 | (overshoots) | -6.2% |
| p8_gelu | 1,594 | 1,358 | +17.4% | 266 | 0.89 | 67% | 0% | 1,498 | 59% | 1,519 | 68% | +4.9% |
| basic | 40,823 | 35,643 | +14.5% | 5,205 | 1.00 | 72% | 24% | 39,188 | 68% | 39,415 | 73% | +3.6% |
| layernorm_smoke | 14,072 | 12,652 | +11.2% | 1,518 | 0.94 | 75% | 24% | 13,513 | 61% | 13,588 | 66% | +3.6% |
| gpt2_mlp | 113,075 | 92,951 | +21.7% | 16,037 | 1.25 | 58% | 19% | 105,459 | 62% | 105,649 | 63% | +7.0% |
| gpt2_attn | 80,566 | 73,411 | +9.7% | 10,604 | 0.67 | 71% | 18% | 80,582 | 100% | 80,962 | 106% | -0.5% |
| gpt2_block | 193,684 | 166,597 | +16.3% | 26,621 | 1.02 | 63% | 19% | 186,241 | 73% | 186,787 | 75% | +3.7% |
| vit_micro | 163,200 | 142,085 | +14.9% | 22,046 | 0.96 | 67% | 19% | 157,821 | 75% | 158,501 | 78% | +3.0% |
| alexnet_small (random) | 6,058,305 | 4,651,265 | +30.3% | 1,452,612 | 0.97 | 95% | 2% | 5,781,058 | 80% | 5,830,582 | 84% | +3.9% |
| shapes_triangle | 9,703,180 | 7,370,962 | +31.6% | 2,304,087 | 1.01 | 95% | n/a | 9,125,705 | 75% | 9,229,126 | 80% | +5.1% |

Notes on the table:
- "Scalar-op share" counts scalar_alu, scalar ld/st, scalar_muldiv, scalar_bf16, branch, convert and move from the sim's `--report` instruction mix.
- The triangle mix is taken from its SRF run; there is no base report for it.
- AlexNet SRF numbers are from the earlier agent's runs (`rtl-run/logs/*__srf*.log`). All other sim numbers are rerun here (`gapdiag/sim/*.log`).

What the pattern implies:
- **It is not a memory gap.** Traffic matches line for line on the small programs, and the gap is *largest* on the program that waits least on memory (AlexNet) [M].
- **It is a fixed cost per issued packet.** About 1 cycle per packet on every model ELF (0.67 to 1.25). It is diluted wherever issue overlaps long SDMA waits; the transformers spend about 19% of cycles waiting on SDMA, so their percentage gap is smaller [M for the numbers; I for the "diluted" mechanism, though it is consistent with item 2].
- **The register-file model alone leaves kernels at +5% to +12%.** It does not close kernels the way it closes models, which points to fixed or per-transfer costs that matter only on tiny programs (items 2a and 2b) [M].

## 2. Test A: the register-file mode, on the RTL itself [M]

There were two RTL variants. Each is a fresh copy of the 40b7fcd9 tree, built the same way.
- `rtl-srflegacy`: only the scalar register file uses `USE_SRAM=0`. One-line change in `decode_2.sv`.
- `rtl-alllegacy`: scalar, vector and mask register files all use `USE_SRAM=0`. The legacy branch hard-wires `write_ready = '0`, which would block vector writeback forever, so I changed it to `'1` (legacy banks write in one cycle).
  - This is *not* a supported RTL configuration. It finished 7/8 kernels, basic, layernorm_smoke and gpt2_attn.
  - It hung (timeout) on p6_relu, gpt2_mlp, gpt2_block and vit_micro. Those are not used.

Correctness:
- Every finished variant run gives a DRAM dump byte-identical to the baseline RTL's dump. This was checked on all 6 model ELFs for srflegacy, and on basic, layernorm_smoke, gpt2_attn, p1, p5 and p7 for alllegacy.
- Kernel golden checks match the baseline: 7/8 PASS, with p3_layernorm failing the same way (-2.54688 vs -2.51562).
- So the change affects timing only.

The two "RF cost" columns compare the measured RTL cost (RTL - RTL all-legacy) with the sim's prediction (sim+SRF - sim base).

| program | RTL (USE_SRAM=1) | RTL scalar RF legacy | RTL all RF legacy | sim base | RTL RF-mode cost (measured) | sim-predicted RF cost | share of RTL-sim gap due to RF mode | RTL all-legacy vs sim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p1_add | 734 | 710 | 704 | 619 | 30 | 38 | 26% | +13.7% |
| p2_maxpool | 1,756 | 1,692 | 1,647 | 1,433 | 109 | 125 | 34% | +14.9% |
| p3_layernorm | 1,607 | 1,591 | 1,586 | 1,586 | 21 | 18 | 100% | 0.0% |
| p4_conv | 1,317 | 1,283 | 1,268 | 1,113 | 49 | 52 | 24% | +13.9% |
| p5_gemm | 7,567 | 7,128 | 7,017 | 6,302 | 550 | 552 | 43% | +11.3% |
| p6_relu | 839 | 808 | hang | 709 | - | 51 | - | - |
| p7_softmax | 1,200 | 1,157 | 1,135 | 1,193 | 65 | 66 | (gap 7) | -4.9% |
| p8_gelu | 1,594 | 1,550 | 1,498 | 1,358 | 96 | 140 | 41% | +10.3% |
| basic | 40,823 | 38,404 | 37,391 | 35,643 | 3,432 | 3,545 | 66% | +4.9% |
| layernorm_smoke | 14,072 | 13,421 | 13,204 | 12,652 | 868 | 861 | 61% | +4.4% |
| gpt2_mlp | 113,075 | 108,156 | hang | 92,951 | (scalar only: 4,919) | 12,508 | - | - |
| gpt2_attn | 80,566 | 75,875 | 73,741 | 73,411 | 6,825 | 7,171 | 95% | +0.4% |
| gpt2_block | 193,684 | 184,106 | hang | 166,597 | (scalar only: 9,578) | 19,644 | - | - |
| vit_micro | 163,200 | 154,458 | hang | 142,085 | (scalar only: 8,742) | 15,736 | - | - |
| alexnet_small | 6,058,305 | 5,097,560 | not run | 4,651,265 | (scalar only: 960,745) | 1,129,793 | scalar RF alone: 68% | (scalar-legacy: +9.6%) |

Takeaways:
- **The sim model of the SRAM register file matches the RTL's measured cost** on every program where both exist. It is within 5% on basic, layernorm_smoke, gpt2_attn and p5_gemm, and within 3-16 cycles on p2, p3, p4 and p7. It over-predicts by 8 cycles on p1_add and by 44 cycles on p8_gelu. So the opt-in `ATALLA_RF_SRAM` model in `rtl-run/srf_patch.diff` is a sound basis for an upstream fix.
- **About 70% of the register-file cost is the scalar file** on basic (2,419 of 3,432) and gpt2_attn (4,691 of 6,825). The vector and mask files make up the rest.

## 3. Test B: per-packet issue trace, RTL vs sim [M]

Method:
- I added a `+issue_trace` hook to a copy of `system_tb.sv`. It prints the cycle and PC of every valid decode-2 issue. I also added `+axi_trace` to the DDR model, which prints the time of each AR/R-last/AW/W-last/B.
- Cycle counts are unchanged by the hooks: p1 734, p5 7567, p6 839, p3 1607, p7 1200.
- On the sim side I used `--trace` and `--sdma-log`. Script: `gapdiag/align.py`; output: `gapdiag/align.json`.
- The RTL also "issues" all-NOP padding packets, which the sim does not count. After dropping those, **the non-empty packet sequences match exactly** on p1, p3, p5, p6 and p7, so cycles can be compared packet by packet.

Where the extra RTL cycles go, against sim base:

| kernel | gap at last issue | gap from last issue to "flushed" | issue-phase extra cycles, largest classes |
|---|---:|---:|---|
| p1_add | +48 | +67 | scalar ALU +29 (43 pkts), SDMA +10, scalar mem +6 |
| p6_relu | +67 | +63 | vector +23, scalar ALU +20, SDMA +20 |
| p5_gemm | +1,238 | +27 | scalar ALU +925 (685 pkts), vector +251, scalar mem +40 |
| p3_layernorm | -42 | +63 | vector -44 (RTL faster), rest about 0 |
| p7_softmax | -56 | +63 | vector -56, scalar ALU -33 (RTL faster), SDMA +18 |

Against sim+SRF model (`*.srf.trace`):
- **p1 and p6:** the issue-phase gap falls to +12 and +16 cycles.
- **p5:** it falls to +686, of which:
  - 4x `addi.s` after `scpad.st` accounts for +244: the wait after the store is sim 21-22 vs RTL 83 cycles.
  - 12 packets after a small `scpad.ld` account for about +190: 24-25 vs 39-44 cycles.
  - `vreg.ld`/`vreg.st` account for about +200: `vreg.st` 7 vs 10 cycles per packet x32; `vreg.ld` 10-13 vs 25-26 on 7 of 32.

AXI timing behind items 2a and 2b, from the RTL `+axi_trace` against the sim `--sdma-log`:
- **p5 `scpad.st` at 0x848 (4 rows x 8 B, DRAM stride 16 B):** the RTL issues four 8-beat (64 B) AW bursts *to the same line*, one at a time, 18 cycles apart, and finishes 78 cycles after issue. The sim finishes in 18 cycles.
- **p1 final `scpad.st` (4 full 64 B rows):** the RTL takes 78 cycles (4 serialised AW->W->B, 18 cycles each, starting 14 cycles after issue). The sim takes 43.
- **p1 `scpad.ld` (4 x 64 B):** the RTL is *not* slower here: 61 and 70 cycles to last R, against the sim's 77 and 88. Load latency is not a cause when the transfer is line-sized.
- **p1 D$ flush after halt:** the RTL takes 144 cycles (590 -> 734), with one dirty-line writeback inside it. The sim takes 113 (505 -> 618).

Caveat: the behavioural DDR model answers in 1 cycle (`+axi_lat=1`). These RTL numbers therefore *understate* real-DDR time. The memory team quotes about 39 cycles per 8-beat burst. The RTL-vs-sim gap here is core/SDMA timing, not DRAM.

## 4. Test C: other sim parameters [M]

- **D$ READ_LATENCY 2 plus LSU depth 8** (`rtl40b7-dc2.toml`): +15 to +37 cycles on kernels, +75 to +680 on the small ELFs and +49,524 on AlexNet random; that is about 1-5% of the gap. This is real but small.
- **A global DRAM-latency change is the wrong knob.** Sim+SRF with `--dram-latency` 12/20/30 gives p1 752/906/1107 and p5 7778/9024/10581. That overshoots the RTL (734 / 7567) by 12 cycles on p1 already at L=12 and by 1,457 cycles on p5 at L=20, while the RTL's DRAM is 1-cycle. What differs is SDMA row granularity, not DRAM latency.

## 5. AlexNet on the RTL with a legacy scalar register file

Measured with Verilator 5.028, the same build as section 2 with only the scalar file set to `USE_SRAM=0`, wall time 1,094 s:
- **Cycles:** alexnet_small (random) drops from **6,058,305 to 5,097,560**. That is -960,745 cycles, **68% of the 1,407,040-cycle RTL-sim gap**, from the scalar register file alone. The remaining RTL excess over sim base is +9.6%.
- **Agreement with the sim model:** the sim's SRAM model predicts 1,129,793 cycles for all three files together, so the scalar file is 85% of that prediction. This is consistent with AlexNet being 95% scalar ops.
- **Output:** the DRAM dump is byte-identical to the baseline RTL's.
- **The 2,944 extra I$ fills also disappear:** I$ AR goes from 55,452 to 52,511, against the sim's 52,507. So the extra I$ traffic on AlexNet is a side effect of the register-file stall timing, not an icache difference [M]. The mechanism, probably fetch running ahead during the longer stalls and evicting lines in the direct-mapped I$, is [I].
- **Not run:** triangle on this variant, and AlexNet on the all-legacy variant (it hangs on vector-heavy programs).

## 6. What is measured vs inferred

Measured:
- Every cycle count in the tables.
- RTL-variant outputs are identical to the baseline.
- The packet sequences match.
- The per-packet wait differences.
- The AXI burst timing of the SDMA stores and loads and of the D$ flush.

Inferred:
- That SDMA whole-line, per-row serialisation is the *cause* of items 2a and 2b. The timing is measured; I did not build a sim model of it to prove closure.
- That the "diluted by SDMA waits" mechanism explains why transformers show a smaller percentage gap.
- That the extra AlexNet I$ fills come from icache behaviour I did not trace.
- The source of the vector-reduction over-charge in the sim (item 2c). I compared only issue timing, not the sim's reduction latency table.

Not done:
- An RTL variant that keeps SRAM register files but changes SDMA granularity.
- Triangle on RTL variants.
- A sim model of the per-row SDMA line writes.
- All-legacy runs of gpt2_mlp, gpt2_block and vit_micro. My `write_ready` patch hangs on these, because the legacy vector/mask file is not a maintained configuration.

## Files

- RTL variants (fresh copies, not shared trees): `rtl-run/gapdiag/rtl-srflegacy`, `rtl-alllegacy`, `rtl-trace`. Each has its diffs in `git diff`.
- Logs: `rtl-run/gapdiag/rtl_logs_{srflegacy,alllegacy,trace}/`.
- Sim logs and traces: `rtl-run/gapdiag/sim/`.
- Tables: `pattern.json`, `pattern_table.md`, `rtl_variants.json`, `align.json`.
- Scripts: `runsim.sh`, `runrtl.sh`, `table.py`, `align.py`, `axitl.py`.

---

## Draft message to the RTL and simulator teams (NOT sent)

> **RTL vs atalla-sim cycle gap: where it comes from (FA26_integration_memory @ 40b7fcd9)**
>
> We reproduced the README's AlexNet numbers on Verilator 5.028: 6,058,305 cycles for random and 9,703,180 for triangle. atalla-sim a7f2209, set up like that RTL (16 KB I$, per-row order), gives 4.65M / 7.37M, so the RTL is +30% / +32%. The RTL is slower on every program we ran: +10-22% on six small transformer/test ELFs and +17-23% on six of the eight kernels.
>
> **Main cause: the SRAM-mode register files (reggie `USE_SRAM=1`, in since 20383742 on 10/29).** In this mode a packet that reads registers waits one SRAM read cycle after its dependencies clear, which is about 1 extra cycle per issued packet. atalla-sim still models the old register-file FSM. Evidence:
> - We rebuilt 40b7fcd9 with `USE_SRAM=0`. Outputs are byte-identical, and cycles drop: gpt2_attn 80,566 -> 73,741 (sim 73,411), basic 40,823 -> 37,391 (sim 35,643), p5_gemm 7,567 -> 7,017.
> - An opt-in sim model of the SRAM read predicts the RTL's register-file cost to within 5% on basic, layernorm_smoke, gpt2_attn and p5_gemm (e.g. 3,545 vs 3,432 on basic) and within 3-16 cycles on most kernels (p8_gelu is off by 44).
> - On AlexNet random, making only the scalar register file legacy on the RTL removes 68% of the gap (6,058,305 -> 5,097,560 cycles, same output). It also removes the 2,944 extra I$ fills (55,452 -> 52,511; sim 52,507). The sim model of all three files closes 80% (random) and 75% (triangle).
>
> **Smaller items** (from per-packet issue traces on p1/p5/p6/p3/p7, whose packet sequences match the sim exactly):
> 1. The SDMA/AXI adapter writes one whole 64 B line per scratchpad row and waits for B before the next row, about 18 cycles per row. A 4-row x 8 B `scpad.st` takes 78 cycles on RTL and 18 in the sim.
> 2. Halt to D$-flushed is about 65 cycles longer on RTL. This matters only on the small kernels.
> 3. The sim over-charges vector reductions (`rsum.vi` 17 vs 6 cycles, `sub.vv` 34 vs 19). This is why p3_layernorm and p7_softmax looked close. It is not divide/sqrt.
>
> After the register-file effect, the remaining gap is +0.4% to +4.9% on the ELFs we could check on RTL. For AlexNet it is about +4-5% (sim side).
>
> **Questions:**
> - (RTL) Is `USE_SRAM=1` the intended configuration for the tape-out/integration build? Is the 1-cycle read after dependencies clear, plus no new read until issue, intentional, or could reads start speculatively?
> - (RTL/memory) Is the per-row whole-line, serialised SDMA write intended?
> - (Sim) Can we upstream the `ATALLA_RF_SRAM` model (patch available) and update known-differences.md? It still says 8 KB I$, per-pad order and a blocking LSU.
>
> Notes:
> - All RTL numbers use the behavioural DDR model at 1-cycle latency, so real DDR will add time on top of this.
> - We had to build with Verilator 5.028, because 5.020 rejects the input-port defaults.
> - We also resized the behavioural DDR array to 4 MB, because the compiler ELFs load data above 64 KB.
>
> Logs, diffs and scripts are in our rtl-run/gapdiag folder; we can share them.
