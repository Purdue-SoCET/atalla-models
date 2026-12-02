#!/usr/bin/env python3
"""Packets the compiler's ci/packet_legality.py accepts but the RTL contract rejects.

Hand-places instructions into one packet (bypassing every packetizer), encodes
the image with functional_sim/build_compiler, audits it with the compiler's
checker, and writes the images to <out-dir> so
`rtl_contract_audit.py <out-dir>/*.in` (atalla-sim's transcription of the RTL
contract) can be run over the same files.

No packetizer in this repository or in the compiler emits these packets; the
cases show where the checker would not catch a future packetizer bug.

usage (from atalla-graph/, atalla-models venv): python checker_gap_cases.py <out-dir>
"""
import json
import sys
from pathlib import Path

GRAPH = Path(__file__).resolve().parents[3] / "atalla-graph"
sys.path.append(str(GRAPH))
import run_graph  # noqa: E402,F401  (sets up functional_sim / compiler import paths)
from codegen import packet_legality as pl  # noqa: E402
import build_compiler as bc  # noqa: E402
from build import render_testfile  # noqa: E402

CASES = {
    # name: (instructions of the packet under test, what the RTL does with it)
    "control_plus_alu": (["jal x1, done", "lui.s x5, 3"],
                         "jal and lui.s both go to EX1 (xbar_4x5_exec_comb.sv:36-38, control is "
                         "scalar_type_enable 0001); the second is dropped"),
    "div_plus_mv_stm": (["div.s x5, x6, x7", "mv.stm m1, x8"],
                        "mask_reg_write routes mv.stm to EX2 with the divider "
                        "(xbar_4x5_exec_comb.sv:39-42); the second is dropped"),
    "three_lane_ops": (["rsum.vi v1, v2, 0, m0", "mul.vs v3, v4, x5, m0", "expi.vi v6, v7, 0, m0"],
                       "three lane ops, two lane issue ports (scheduler_core.sv:408, "
                       "LANE_ISSUE_W); the third is not issued"),
    # controls: the checker and the RTL contract agree on these
    "legal_control": (["addi.s x5, x6, 1", "mul.s x7, x8, x9", "lw.s x10, 0(x11)"], "legal"),
    "illegal_control": (["addi.s x5, x6, 1", "addi.s x7, x8, 1"], "two EX1 instructions; both checkers reject"),
}


def image(ops):
    text = "main:\n" + "\n".join(ops) + "\ndone:\nhalt.s\n"
    instructions, labels = bc.parse_program(text)
    n = len(ops)
    packets = [list(range(n)), [n]]
    encoded = bc.relocate_and_encode(instructions, packets, labels)
    return render_testfile(bc.emit_packet_format(packets, instructions, encoded), "")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (ops, note) in CASES.items():
        path = out / f"{name}.in"
        path.write_text(image(ops))
        rec = pl.audit_image(path)
        rows.append({"case": name, "packet": ops, "compiler_checker_violations": rec["violating_rows"],
                     "compiler_checker_rules": rec["per_rule"], "rtl": note})
        print(json.dumps(rows[-1]))
    (out / "compiler_checker.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
