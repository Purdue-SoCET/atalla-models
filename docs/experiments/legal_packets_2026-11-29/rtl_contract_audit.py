#!/usr/bin/env python3
"""Second opinion on packet legality: atalla-sim's RTL packet contract.

atalla-sim (`src/scheduler/decode2.py::contract_violations`) transcribes what the
RTL's decode 2 / crossbar silently drops or zeroes in a packet.  It is written
against the RTL (`FA26_integration_memory`), independently of the compiler's
`ci/packet_legality.py`, so running both over the same images shows whether
"passes the compiler checker" also means "the RTL contract holds".

Static pass: every packet row of every image, no execution.  The one rule that
needs run-time values ("two SDMAs on one scratchpad") is checked with no
scratchpad ids, i.e. it can only under-report; the compiler packetizer never
puts two SDMAs in a packet anyway.

usage: <any python3> rtl_contract_audit.py <run-dir-or-.in> [...]
Env ATALLA_SIM_ROOT: the atalla-sim checkout (read only).
"""
import collections
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ["ATALLA_SIM_ROOT"])
sys.path[:0] = [str(ROOT / "src")]
from scheduler.core import load_program_text  # noqa: E402
from scheduler.decode1 import decode1  # noqa: E402
from scheduler.decode2 import DecodedPacket, contract_violations  # noqa: E402


def rule_of(msg: str) -> str:
    m = re.match(r"EX(\d) takes one instruction a packet", msg)
    if m:
        return f"EX{m.group(1)} one instruction per packet"
    m = re.match(r"\d+ (scalar|vector|mask) register reads", msg)
    if m:
        return f"{m.group(1)} read ports"
    if "lane ops" in msg:
        return "lane issue ports"
    return re.sub(r"\(x\d+\)", "", msg).strip()


def audit(path: Path):
    instr, _data = load_program_text(path.read_text())
    rows, bad, rules, examples = 0, 0, collections.Counter(), []
    for pc in sorted(instr):
        rows += 1
        pkt = DecodedPacket.from_words(*decode1(instr[pc]))
        found = contract_violations(pkt)
        if found:
            bad += 1
            for r in sorted({rule_of(f) for f in found}):
                rules[r] += 1
            if len(examples) < 2:
                examples.append("pc %#x: %s" % (pc, "; ".join(found)))
    return rows, bad, rules, examples


def main():
    out = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        files = [p] if p.is_file() else sorted((p / "out").glob("*.in")) or sorted(p.glob("*.in"))
        rows = bad = 0
        rules, examples = collections.Counter(), []
        for f in files:
            r, b, ru, ex = audit(f)
            rows += r; bad += b; rules.update(ru); examples += [f"{f.name} {e}" for e in ex]
        rec = dict(path=p.name, images=len(files), rows=rows, violating_rows=bad,
                   per_rule=dict(sorted(rules.items())), examples=examples[:3])
        out.append(rec)
        print(json.dumps(rec))
    return 1 if any(r["violating_rows"] for r in out) else 0


if __name__ == "__main__":
    raise SystemExit(main())
