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

A requested cross-check is never dropped: an unknown pair, or pairs asked of a single
leg, is a usage error (exit 2), and "every pair" of a group with fewer than two legs
exits 4. Legs of the group that were refused or failed are listed with the reason.

Exit code: 1 when any verdict is ``fail``; 4 when a requested cross-check is
``not_comparable`` or could not be formed, when a leg of the group failed, or when
nothing at all was re-evaluated (only stored verdicts were shown); 0 otherwise.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import compare, schema, tensors as T, util
from .orchestrator import PAIRS, UsageError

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
    row = {"run_id": leg["run_id"], "target": schema.infer_leg(s)[1], "elements_compared": None,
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
        passed = res["nodes_passed"]              # 0 when nothing was compared, whatever the node count
        if broken:
            verdict = "fail"
            passed -= sum(1 for n in broken if n not in failing and n not in res["failing_nodes"])
            failing += [n for n in broken if n not in failing]
            source += "; logical values contradict the raw DRAM region for " + ", ".join(broken)
        row.update(verdict=verdict, recomputed=res["verdict"] != "not_checked" or bool(broken), source=source,
                   nodes_total=res["nodes_total"], nodes_passed=max(0, passed),
                   failing_nodes=failing, elements_compared=res["elements_compared"])
    else:
        missing = "no tensors.json" if leg["tensors_path"] is None else "no reference tensors in the group"
        row.update(verdict=row["stored_verdict"] or "not_checked",
                   source=f"stored verdict, not re-evaluated ({missing}): "
                          + str(stored.get("source") or "summary.json verdict")
                          + (f" ({stored.get('reason')})" if stored.get("reason") else ""),
                   nodes_total=stored.get("nodes_total"), nodes_passed=stored.get("nodes_passed"),
                   failing_nodes=stored.get("failing_nodes") or [])
    return row


NO_PAIR = "a cross-check was requested but fewer than two legs of the group ran"


def exit_code(rows: list[dict], recs: list[dict], failed_legs=(), pairs_missing: bool = False) -> int:
    if any(r["verdict"] == "fail" for r in rows) or any(c["verdict"] == "fail" for c in recs):
        return EXIT_FAIL
    if any(c["verdict"] == "not_comparable" for c in recs) or pairs_missing or failed_legs:
        return EXIT_NOT_CHECKED
    if not any(r["recomputed"] for r in rows) and not any(c["verdict"] == "pass" for c in recs):
        return EXIT_NOT_CHECKED
    return EXIT_OK


def verify_dir(d: Path, all_pairs: bool = False, pairs=(), atol=None, rtol=None) -> dict:
    """Rows, cross-check records and exit code for one leg or group directory.

    Raises UsageError (exit 2) for an unknown pair and for pairs asked of a single leg."""
    d = Path(d)
    pairs = list(pairs or [])
    bad = [p for p in pairs if p not in PAIRS]
    if bad:
        raise UsageError(f"unknown cross-check pair(s) {', '.join(bad)}; choose from {', '.join(PAIRS)}")
    is_group = compare.is_group(d)
    if (pairs or all_pairs) and not is_group:
        raise UsageError("pairs name the legs of a group; give a group id")
    group = (util.read_json(d / "group.json") or {}) if is_group else {}
    # legs of the group that did not run: they have no row to re-evaluate, and are never left out silently
    not_ran = [{"target": l.get("target"), "status": l.get("status"), "reason": l.get("reason"),
                "run_id": l.get("run_id")} for l in group.get("legs", []) if l.get("status") != "ran"]
    failed = [l for l in not_ran if l["status"] == "failed"]
    legs = compare.group_legs(d) if is_group else [compare.load_leg(d)]
    if not legs and not not_ran:
        raise FileNotFoundError(f"{d.name}: no leg with a summary.json")
    ran_ids = {l.get("run_id") for l in group.get("legs", []) if l.get("status") == "ran"} if is_group else None
    rows = [verify_leg(l, atol, rtol) for l in legs if ran_ids is None or l["run_id"] in ran_ids]
    recs, pairs_missing = [], False
    if pairs:
        recs = compare.cross_check_group(d.parent, group, pairs)
    elif all_pairs:
        recs = compare.all_pairs([l for l in legs if l["run_id"] in ran_ids])
        pairs_missing = not recs
    code = exit_code(rows, recs, failed, pairs_missing)
    note = None
    if code == EXIT_NOT_CHECKED:
        note = ("a requested cross-check compared nothing" if any(c["verdict"] == "not_comparable" for c in recs)
                else NO_PAIR if pairs_missing
                else "a leg of the group failed: " + ", ".join(str(l["target"]) for l in failed) if failed
                else "nothing was re-evaluated: only stored verdicts are shown")
    return {"legs": rows, "not_ran": not_ran, "cross_checks": recs, "exit_code": code, "note": note}


def main_verify(run: str, out_root: Path, all_pairs: bool = False, pairs=(), atol=None, rtol=None,
                as_json: bool = False) -> int:
    data = verify_dir(compare.resolve(run, out_root), all_pairs, pairs, atol, rtol)
    if as_json:
        print(json.dumps(data, indent=2))
        return data["exit_code"]
    print("output checks (tolerance vs the PyTorch reference):")
    for r in data["legs"]:
        nodes = f" {r['nodes_passed']}/{r['nodes_total']} nodes" if r["nodes_total"] is not None else ""
        if r.get("elements_compared") is not None:
            nodes += f", {r['elements_compared']:,} elements compared"
        line = f"  {r['run_id']}: {r['verdict']}{nodes}  [{r['source']}]"
        if r["failing_nodes"]:
            line += "  failing: " + ", ".join(r["failing_nodes"])
        print(line)
    for l in data["not_ran"]:
        what = "refused as unsupported" if l["status"] == "unsupported" else str(l["status"])
        print(f"  {l['target']}: {what}: {l['reason']}")
    if data["cross_checks"]:
        print(compare.render_cross_checks(data["cross_checks"]))
    if data["note"]:
        print(f"exit code {data['exit_code']}: {data['note']}")
    return data["exit_code"]
