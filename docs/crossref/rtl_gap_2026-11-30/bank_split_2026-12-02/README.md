# Register-file cost split (2026-12-02)

Simulator-model estimate, not an RTL measurement. atalla-sim a7f2209 with scratch knobs
(`srf_knobs.diff`, if present, is the working-tree diff that adds them on top of `../srf_patch.diff`).

| log suffix | configuration |
|---|---|
| `base` | atalla-sim a7f2209 as is (legacy register-file model, same-bank conflicts modelled) |
| `noconf` | legacy model with same-bank conflicts switched off (`ATALLA_RF_NOCONF=1`) |
| `srf` | SRAM register-file model (`ATALLA_RF_SRAM=1`) |
| `srfk1` | SRAM model with k same-bank reads charged as one |

Same-bank term, cycles (share of that configuration's total):

| program | legacy model: base - noconf | SRAM model: srf - srfk1 |
|---|---|---|
| p5_gemm | 319 (5.1%) | 166 |
| basic | 763 (2.1%) | 417 |
| gpt2_attn | 1,609 (2.2%) | 793 |
| gpt2_block | 3,921 (2.4%) | 1,964 |

In the SRAM model the same-bank term is 1.0-2.4% of total cycles; the remainder of the
register-file cost is the one-cycle SRAM read per reading packet. AlexNetSmall was not split.
