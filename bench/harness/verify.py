"""``verify``: re-evaluate a run's checks from what is stored on disk.

Two different questions, kept apart:

* **output check** (one per leg): are the leg's values within a tolerance of the
  PyTorch reference (``|actual - expected| <= atol + rtol * |expected|`` per element)?
  It is recomputed from the leg's ``tensors.json`` and the group's reference tensors
  when both exist (``recomputed: true``); otherwise the stored verdict is only shown
  with its source (``recomputed: false``). It also fails when the tensor file is not
  self-consistent (logical values that are not what its raw DRAM region decodes to).
* **cross-check** (one per pair, with ``--targets`` / ``--pair``): did two legs of the
  same program leave bit-identical raw DRAM regions? No tolerance.

A leg can pass the first and fail the second (a difference of a few ulp), which is why
both are printed.

Exit code: 1 when any verdict is ``fail``; 4 when a requested cross-check is
``not_comparable``, or when nothing at all was re-evaluated (only stored verdicts
were shown); 0 otherwise.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import compare, tensors as T, util

EXIT_OK, EXIT_FAIL, EXIT_NOT_CHECKED = 0, 1, 4


def reference_of(leg: dict) -> Path | None:
    gid = leg["summary"].get("run_group")
    if not gid:
        return None
    group = util.read_json(leg["dir"].parent / gid / "group.json") or {}
    rel = (group.get("artifact") or {}).get("reference")
    p = leg["dir"].parent / gid / rel if rel else None
    return p if p is not None and p.is_file() else None


def verify_leg(leg: dict, atol=None, rtol=None) -> dict:
    s = leg["summary"]
    stored = s.get("output_check") or {}
    ref = reference_of(leg)
    row = {"run_id": leg["run_id"], "target": s.get("target"),
           "stored_verdict": stored.get("verdict") or s.get("verdict"), "recomputed": False}
    if leg["tensors_path"] is not None and ref is not None:
        a = atol if atol is not None else stored.get("atol") if stored.get("atol") is not None else 0.01
        r = rtol if rtol is not None else stored.get("rtol") if stored.get("rtol") is not None else 0.03
        actual = T.load(leg["tensors_path"])
        res = T.check_against_reference(actual, T.load(ref), a, r)
        broken = T.inconsistent_nodes(actual)
        verdict, failing = res["verdict"], list(res["failing_nodes"])
        source = f"recomputed from tensors.json against {ref.name} (tolerance vs PyTorch: atol {a}, rtol {r})"
        if res["verdict"] == "not_checked":
            source += f"; nothing compared: {res['reason']}"
        if broken:
            verdict = "fail"
            failing += [n for n in broken if n not in failing]
            source += "; logical values contradict the raw DRAM region for " + ", ".join(broken)
        row.update(verdict=verdict, recomputed=res["verdict"] != "not_checked" or bool(broken), source=source,
                   nodes_total=res["nodes_total"], nodes_passed=res["nodes_total"] - len(failing),
                   failing_nodes=failing)
    else:
        missing = "no tensors.json" if leg["tensors_path"] is None else "no reference tensors in the group"
        row.update(verdict=row["stored_verdict"] or "not_checked",
                   source=f"stored verdict, not re-evaluated ({missing}): "
                          + str(stored.get("source") or "summary.json verdict")
                          + (f" ({stored.get('reason')})" if stored.get("reason") else ""),
                   nodes_total=stored.get("nodes_total"), nodes_passed=stored.get("nodes_passed"),
                   failing_nodes=stored.get("failing_nodes") or [])
    return row


def exit_code(rows: list[dict], recs: list[dict]) -> int:
    if any(r["verdict"] == "fail" for r in rows) or any(c["verdict"] == "fail" for c in recs):
        return EXIT_FAIL
    if any(c["verdict"] == "not_comparable" for c in recs):
        return EXIT_NOT_CHECKED
    if not any(r["recomputed"] for r in rows) and not any(c["verdict"] == "pass" for c in recs):
        return EXIT_NOT_CHECKED
    return EXIT_OK


def verify_dir(d: Path, all_pairs: bool = False, pairs=(), atol=None, rtol=None) -> dict:
    """Rows, cross-check records and exit code for one leg or group directory."""
    d = Path(d)
    legs = compare.group_legs(d) if compare.is_group(d) else [compare.load_leg(d)]
    if not legs:
        raise FileNotFoundError(f"{d.name}: no leg with a summary.json")
    rows = [verify_leg(l, atol, rtol) for l in legs]
    recs = []
    if compare.is_group(d) and pairs:
        recs = compare.cross_check_group(d.parent, util.read_json(d / "group.json"), list(pairs))
    elif all_pairs:
        recs = compare.all_pairs(legs)
    code = exit_code(rows, recs)
    note = None
    if code == EXIT_NOT_CHECKED:
        note = ("a requested cross-check compared nothing" if any(c["verdict"] == "not_comparable" for c in recs)
                else "nothing was re-evaluated: only stored verdicts are shown")
    return {"legs": rows, "cross_checks": recs, "exit_code": code, "note": note}


def main_verify(run: str, out_root: Path, all_pairs: bool = False, pairs=(), atol=None, rtol=None,
                as_json: bool = False) -> int:
    data = verify_dir(compare.resolve(run, out_root), all_pairs, pairs, atol, rtol)
    if as_json:
        print(json.dumps(data, indent=2))
        return data["exit_code"]
    print("output checks (tolerance vs the PyTorch reference):")
    for r in data["legs"]:
        nodes = f" {r['nodes_passed']}/{r['nodes_total']} nodes" if r["nodes_total"] is not None else ""
        line = f"  {r['run_id']}: {r['verdict']}{nodes}  [{r['source']}]"
        if r["failing_nodes"]:
            line += "  failing: " + ", ".join(r["failing_nodes"])
        print(line)
    if data["cross_checks"]:
        print(compare.render_cross_checks(data["cross_checks"]))
    if data["note"]:
        print(f"exit code {data['exit_code']}: {data['note']}")
    return data["exit_code"]
