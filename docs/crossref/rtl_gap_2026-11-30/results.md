# RTL (Verilator) vs atalla-sim a7f2209, 2026-11-30

RTL: atalla `FA26_integration_memory` @ 40b7fcd9 (same cycle counts measured on tip 5aa52527 and on unmerged FA26_icache_sram e3f83310 for p1-p8 and the six small ELFs). Verilator 5.028 in Docker `verilator/verilator:v5.028` (arm64), `run_system_verilator.sh build` / `run`, behavioral DDR at default +axi_lat=1. One local build edit: behavioral DDR array 64 KB -> 4 MB (committed 64 KB cannot hold ELF data at 0x80000+). 5.020 cannot build this commit (input-port defaults unsupported until 5.028).
Sim: atalla-sim a7f2209 `tools/run_kernel.py`, default (16 KB I$, per-row scratchpad, 6-cycle DRAM) and `--axi --dram-latency 1`.
Gap = (RTL - sim)/sim. Memory columns: RTL AXI bursts (64 B lines) vs sim bytes/64; D$ column subtracts the testbench's image load (AW) and dump (AR), which go through the D$ port.
Correctness: golden = RTL repo check_kernel.py; RTL-repo expected = check_alexnet.py vs expected.json (random, PyTorch tol) / shapes_triangle_fsim.json (bit-exact); fsim exact = bit-exact vs functional sim of the same ELF; PyTorch tol = atol 0.01 rtol 0.03 (atalla-sim itself fails the same layer on gpt2_attn, gpt2_block, vit_micro: matmul_dynamic). dump vs sim = bytes differing from atalla-sim's DRAM at >= 0x80000.

| program | RTL cycles (Verilator) | sim a7f2209 default | gap | sim a7f2209 --axi --dram-latency 1 | gap | correct on RTL | Verilator wall (s) | RTL I$ AR / sim I$ lines | RTL D$ AR+AW (minus TB load/dump) / sim D$ lines | RTL SP AR+AW / sim SP lines |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| p1_add | 734 | 619 | +18.6% | 588 | +24.8% | golden PASS | 1.701 | 18 / 18 | 4 / 4.0 | 12 / 12 |
| p2_maxpool | 1,756 | 1,433 | +22.5% | 1,337 | +31.3% | golden PASS | 1.847 | 53 / 53 | 4 / 4.0 | 12 / 2 |
| p3_layernorm | 1,607 | 1,586 | +1.3% | 1,394 | +15.3% | golden FAIL | 1.834 | 93 / 93 | 4 / 4.0 | 8 / 8 |
| p4_conv | 1,317 | 1,113 | +18.3% | 1,039 | +26.8% | golden PASS | 1.815 | 40 / 40 | 4 / 4.0 | 16 / 8 |
| p5_gemm | 7,567 | 6,302 | +20.1% | 5,973 | +26.7% | golden PASS | 2.804 | 75 / 75 | 4 / 4.0 | 96 / 12 |
| p6_relu | 839 | 709 | +18.3% | 659 | +27.3% | golden PASS | 1.719 | 23 / 23 | 4 / 4.0 | 8 / 8 |
| p7_softmax | 1,200 | 1,193 | +0.6% | 1,120 | +7.1% | golden PASS | 1.78 | 34 / 34 | 4 / 4.0 | 8 / 8 |
| p8_gelu | 1,594 | 1,358 | +17.4% | 1,236 | +29.0% | golden PASS | 1.845 | 44 / 44 | 4 / 4.0 | 16 / 16 |
| basic | 40,823 | 35,643 | +14.5% | 33,016 | +23.6% | fsim exact PASS; PyTorch tol PASS; dump!=sim (10 B) | 17.888 | 324 / 324 | 29 / 29.0 | 896 / 896 |
| layernorm_smoke | 14,072 | 12,652 | +11.2% | 11,579 | +21.5% | fsim exact FAIL; PyTorch tol PASS; dump!=sim (34 B) | 11.953 | 277 / 277 | 17 / 17.0 | 290 / 290 |
| gpt2_mlp | 113,075 | 92,951 | +21.7% | 88,677 | +27.5% | fsim exact FAIL; PyTorch tol PASS; dump!=sim (10189 B) | 33.404 | 402 / 401 | 27 / 27.0 | 1730 / 1730 |
| gpt2_attn | 80,566 | 73,411 | +9.7% | 68,689 | +17.3% | fsim exact FAIL; PyTorch tol FAIL; dump!=sim (9351 B) | 29.62 | 687 / 682 | 46 / 46.0 | 1410 / 1410 |
| gpt2_block | 193,684 | 166,597 | +16.3% | 157,462 | +23.0% | fsim exact FAIL; PyTorch tol FAIL; dump!=sim (19743 B) | 54.191 | 1129 / 1129 | 68 / 68.0 | 3140 / 3140 |
| vit_micro | 163,200 | 142,085 | +14.9% | 133,971 | +21.8% | fsim exact FAIL; PyTorch tol FAIL; dump!=sim (16895 B) | 49.148 | 1195 / 1189 | 93 / 92.0 | 2724 / 2724 |
| alexnet_small | 6,058,305 | 4,651,265 | +30.3% | 4,531,777 | +33.7% | RTL-repo expected PASS | 1079.54 | 55452 / 52507 | 3785 / 3783.0 | 5777 / 3926 |
| shapes_triangle | 9,703,180 | 7,370,962 | +31.6% | 7,238,429 | +34.1% | RTL-repo expected PASS | 1624.297 | 55564 / 52621 | 5429 / 5427.0 | 14993 / 9278 |
