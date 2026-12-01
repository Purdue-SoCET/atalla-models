# Is the "legacy" packet really illegal? (2026-12-01)

Yes. The RTL is not out of date.

- RTL 40b7fcd9 (same at tip 5aa52527): one instance of each scalar unit EX1-EX5 (`execute_stage.sv`). `xbar_4x5_exec_comb.sv` routes slots to units with fixed priority slot_1 > slot_2 > ...; a second EX1 op in a packet is dropped. decode_2 does not stall or split packets (its overflow check ignores scalar units). The dropped op's destination stays busy in `dependency_checker.sv`, so halt never comes.
- Verilator 5.028 tests (`ex1test/`): two `addi.s` in one packet time out at 20,001 cycles; the same two in separate packets halt in 204 cycles; two `addi.s` to one register halt but store the first value (wrong result).
- History: the single-EX1 crossbar dates from 19bdc1f2 (2026-02-19); the RTL designer's packet checker (25c0013d, 2025-11-09) has `"ALU.S": 1`; the compiler team added the per-unit rule in April 2026 (17b6bd14, c85ef68c); the RTL team's `rtl_image.py` (18b861d0, 2026-11-20) calls an EX1 conflict a deadlock in the program.
- The "legacy" packer is functional_sim `build_compiler.py` `_can_admit`, from emulator code that never modelled scalar units. No spec, RTL, sim or compiler source ever allowed two EX1 ops per packet. The spec spreadsheets map instructions to Units 1-5 but state no per-packet count.
- Our audit: all 95 flagged rows in basic are two or more Unit-1 ops (66 addi+addi, 13 addi+addi+sw, 10 lui+muli+addi+addi, 3 addi x4, 3 addi+addi+vreg.ld); 146 mixed-unit rows correctly pass (`flagged_rows.json`, `classify_rows.py`).
- Wording fix applied to the deck: the RTL does not reject these packets; it drops the extra op, then hangs or writes a wrong value.
