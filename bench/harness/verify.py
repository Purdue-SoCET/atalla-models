"""``verify``: re-evaluate a run's checks from what is stored on disk.

A thin wrapper over compare.py and tensors.py: per leg, the reference verdict is
recomputed from the leg's ``tensors.json`` and the group's reference tensors when
both exist, else the stored verdict is shown with its source; ``--targets`` /
``--pair`` add the cross-checks. Exit 0 when everything checked passes, 1 on any
fail, 4 when nothing could be checked.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import compare, tensors as T, util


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
    row = {"run_id": leg["run_id"], "target": s.get("target"), "stored_verdict": stored.get("verdict") or s.get("verdict")}
    if leg["tensors_path"] is not None and ref is not None:
        a = atol if atol is not None else stored.get("atol") if stored.get("atol") is not None else 0.01
        r = rtol if rtol is not None else stored.get("rtol") if stored.get("rtol") is not None else 0.03
        res = T.check_against_reference(T.load(leg["tensors_path"]), T.load(ref), a, r)
        row.update(verdict=res["verdict"], source=f"recomputed from tensors.json against {ref.name} "
                   f"(atol {a}, rtol {r})", nodes_total=res["nodes_total"], nodes_passed=res["nodes_passed"],
                   failing_nodes=res["failing_nodes"])
    else:
        row.update(verdict=row["stored_verdict"] or "not_checked",
                   source="stored verdict: " + str(stored.get("source") or "summary.json verdict")
                   + (f" ({stored.get('reason')})" if stored.get("reason") else ""),
                   nodes_total=stored.get("nodes_total"), nodes_passed=stored.get("nodes_passed"),
                   failing_nodes=stored.get("failing_nodes") or [])
    return row


def main_verify(run: str, out_root: Path, all_pairs: bool = False, pairs=(), atol=None, rtol=None,
                as_json: bool = False) -> int:
    d = compare.resolve(run, out_root)
    legs = compare.group_legs(d) if compare.is_group(d) else [compare.load_leg(d)]
    if not legs:
        raise FileNotFoundError(f"{d.name}: no leg with a summary.json")
    rows = [verify_leg(l, atol, rtol) for l in legs]
    recs = []
    if compare.is_group(d) and pairs:
        recs = compare.cross_check_group(d.parent, util.read_json(d / "group.json"), list(pairs))
    elif all_pairs:
        recs = compare.all_pairs(legs)
    if as_json:
        print(json.dumps({"legs": rows, "cross_checks": recs}, indent=2))
    else:
        for r in rows:
            nodes = f" {r['nodes_passed']}/{r['nodes_total']} nodes" if r["nodes_total"] is not None else ""
            line = f"{r['run_id']}: {r['verdict']}{nodes}  [{r['source']}]"
            if r["failing_nodes"]:
                line += "  failing: " + ", ".join(r["failing_nodes"])
            print(line)
        if recs:
            print(compare.render_cross_checks(recs))
    verdicts = [r["verdict"] for r in rows] + [c["verdict"] for c in recs]
    if "fail" in verdicts:
        return 1
    return 0 if "pass" in verdicts else 4
