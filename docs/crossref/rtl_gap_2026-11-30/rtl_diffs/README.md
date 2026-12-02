# RTL diffs used in the gap study

All against SoCETOrganization/atalla `FA26_integration_memory` @ 40b7fcd9, built with Verilator 5.028 (Docker `verilator/verilator:v5.028`) via `tb/unit/memory/axi_adapters/run_system_verilator.sh`.

| File | What it changes | Used for |
|---|---|---|
| `00_baseline_ddr_4MB.diff` | Build-script only: behavioural DDR array 64 KB -> 4 MB (`MEM_BYTES = 1 << 22`), so compiler ELFs (data at 0x80000+, stack at 0x200000) fit. `+axi_lat=1` default kept. | Every RTL number |
| `01_scalar_rf_legacy.diff` | 00 plus one line in `decode_2.sv`: scalar `reg_file #(.USE_SRAM(0))`. | "Scalar RF legacy" column, AlexNet 6,058,305 -> 5,097,560 |
| `02_all_rf_legacy_unsupported.diff` | 00 plus scalar, vector and mask `reg_file` at `USE_SRAM(0)`, and `reggie.sv` legacy `write_ready '0 -> '1` (without it vector writeback never completes). Not a supported configuration; hangs on p6_relu, gpt2_mlp, gpt2_block, vit_micro. | "All RF legacy" column (basic, gpt2_attn, p5_gemm, ...) |
| `03_issue_and_axi_trace_hooks.diff` | `+issue_trace` in `system_tb.sv` (cycle and PC per decode-2 issue) and `+axi_trace` in the DDR model. Cycle counts unchanged. | Per-packet comparison on p1, p3, p5, p6, p7 |

Kernel images: the committed `tb/unit/memory/axi_adapters/system_prog/kernels/images/<k>.hex`, run as `run_kernels_verilator.sh` does (`+timeout=100000`). Model ELFs: `tb/elf/elf2mem.py` -> `.hex` -> `system_tb`.

atalla-sim side: `../srf_patch.diff` (against atalla-sim a7f2209, `src/scheduler/decode2.py` only; off unless `ATALLA_RF_SRAM=1`) and `../atalla-sim_rtl40b7-dc2.toml` (D$ `sram_read_latency = 2` and `lsu_depth = 8`, copied from the RTL's dcache instance and `ld_st_unit`).
