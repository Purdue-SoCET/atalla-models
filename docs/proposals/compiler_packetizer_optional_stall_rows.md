# Proposal: make the packetizer's latency-stall rows optional

For the compiler owners (`aihw-ppci-compiler`, `ppci/arch/atalla/packetizer.py`). Not applied to the
submodule; patch: `compiler_packetizer_optional_stall_rows.patch` (against a9f5d529).

**What.** `packetize()` appends an empty packet for every cycle in which nothing is ready because a producer's
latency has not elapsed. The patch adds `stall_rows=True`; with `False` the empty packets are not emitted. Order
and contents of all other packets, and the label remapping, are unchanged (checked on a GEMM program: 438
packets with 165 empty become the same 273 non-empty packets, labels identical).

**Why it is legal.** No packet rule involves empty packets (`docs/packet_legality.md` section 2). Dependencies
between packets are the scoreboard's job: decode 2 holds a packet until its sources are written
(`rtl/modules/scheduler/decode2/dependency_checker.sv:173-196`, `:312`; `docs/programming_model.md:64`).

**What it buys, measured.**

* atalla-sim a7f2209, six single-tile GEMM programs at `-O0 -p`: 11.8% to 13.2% fewer cycles (38,411 ->
  33,890 for the baseline schedule), outputs bit-identical, `--golden` register writes all match, `--check`
  clean (`docs/gemm_schedule_cycle_study.md` section 9). The empty packets are fetched and decoded for nothing
  (`frontend:refill` 15,267 of 38,411 cycles).
* `basic` as one program: 1,359,761 -> 1,349,126 cycles (-0.8%; that program is divider-bound).
* Static code size: 37% to 44% fewer packet rows in the seven atalla-models models, which also means fewer
  far branches to lower and less icache pressure.
* Functional-sim dynamic packets: 2.3x to 3.2x the legacy count with stall rows, 1.07x to 1.15x without.

**Not measured.** RTL (no HDL simulator here). If the RTL has a path where a not-yet-ready source is not
caught by the scoreboard (for example a result that is written through a path the dependency table does not
track), stall rows could be masking it; the atalla-sim `--check` runs above found none for these programs.

**In atalla-models today.** `ATALLA_PACKETIZER=compiler-compact` does the equivalent after the fact (drops
empty rows from the compiler's schedule and re-encodes); the default keeps the stall rows so that default
numbers describe what the shipped toolchain emits.
