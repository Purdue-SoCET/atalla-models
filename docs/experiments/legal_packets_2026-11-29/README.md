# Legal-packets experiments, 2026-11-29

Scripts and raw outputs behind `docs/packet_legality.md`. Toolchain: compiler a9f5d529, functional sim
d3bff9d, atalla-sim a7f2209 (read only), atalla-models branch `close/legal-packets`.

| File | What it is | How it was produced |
|---|---|---|
| `rtl_contract_audit.py` | static pass of atalla-sim's `contract_violations` (its transcription of the RTL packet contract) over `.in` images | `ATALLA_SIM_ROOT=<atalla-sim> <atalla-sim venv python> rtl_contract_audit.py <run dir or .in> ...` |
| `legacy_set_harness_audit.jsonl` | this branch's audit over the seven default (legacy) and seven `compiler-packetizer` run folders of `docs/baselines-2026-11-29/` | `cd atalla-graph && python -m codegen.packet_legality --json <run dirs>` (needs the runs' `out/` folders, which are not committed) |
| `legacy_set_rtl_contract_audit.jsonl` | atalla-sim's contract over the same 14 run folders | `rtl_contract_audit.py` |
| `legal_set_rtl_contract_audit.jsonl` | atalla-sim's contract over all 40 run folders of `docs/baselines-2026-11-29-legal/`: 33 runs on a legal packetizer, 143,896 rows, 0 violations; 7 legacy runs, 16,747 rows, 1,040 violations (all "EX1 takes one instruction a packet"). Per run, rows and violating rows equal the harness audit recorded in `summary.json` | `rtl_contract_audit.py` |
| `checker_gap_cases.py`, `checker_gap_cases/` | hand-placed packets that the compiler's `ci/packet_legality.py` accepts and the RTL contract rejects (`compiler_checker.json`, `rtl_contract.jsonl`) | `cd atalla-graph && python ../docs/experiments/legal_packets_2026-11-29/checker_gap_cases.py <dir>`, then `rtl_contract_audit.py <dir>/*.in` |
| `inflation_ablation.py`, `inflation_ablation.json` | static rows, stall rows, dynamic packets and retired instructions for six packetizer variants x seven models (42 functional-sim runs); the `nofu` / `noports` variants patch one rule out of the compiler packetizer in memory and are illegal on purpose | `python inflation_ablation.py <out dir>` |

Cycle-simulator artifacts are in `cycle_runs/legal_packets_2026-11-29/`.
