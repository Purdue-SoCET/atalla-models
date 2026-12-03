"""``list runs``: the tracking surface. One row per run directory and per group
directory under an out-root, newest first. No separate index file."""
from __future__ import annotations

from pathlib import Path

from . import schema, util


def row_of(d: Path) -> dict | None:
    group = util.read_json(d / "group.json")
    if group is not None and group.get("schema", "").startswith("atalla-bench-group/"):
        return {"kind": "group", "run_id": d.name, "group_id": d.name, "model": group.get("model"),
                "tag": group.get("tag"), "path": group.get("path"),
                "target": ",".join(l["target"] for l in group.get("legs", [])), "path_inferred": False,
                "leg_status": group.get("status"), "output_verdict": None, "cycles": None,
                "rtl_cycles": None, "dyn_packets": None, "simulator_sha": None,
                "started": group.get("timestamp_utc"),
                "legs": [l["run_id"] for l in group.get("legs", []) if l.get("run_id")],
                "cross_checks": [f"{c['pair']}:{c['verdict']}" for c in group.get("cross_checks", [])]}
    s = util.read_json(d / "summary.json")
    if s is None:
        return None
    # a summary older than schema 1.4 does not record these: inferred in one place, and marked
    path, target, inferred = schema.infer_leg(s)
    tm = (s.get("target_metrics") or {})
    tools = s.get("tools") or {}
    sim = tools.get("rtl" if target == "rtl" else "simulator") or {}
    legacy_ok = s.get("final_cosine") is not None and s.get("run_returncode") in (0, None)
    return {"kind": "run", "run_id": d.name, "group_id": s.get("run_group"), "model": s.get("model"),
            "tag": s.get("tag"), "path": path, "target": target, "path_inferred": inferred,
            "leg_status": s.get("leg_status") or ("ran" if legacy_ok else "failed"),
            "output_verdict": (s.get("output_check") or {}).get("verdict") or s.get("verdict"),
            "cycles": s.get("cycles"), "rtl_cycles": (tm.get("rtl") or {}).get("cycles"),
            "dyn_packets": s.get("dyn_packets"),
            "simulator_sha": sim.get("short_sha") or legacy_sim_sha(s, target),
            "started": s.get("timestamp_utc"), "schema_version": s.get("schema_version", "0")}


def legacy_sim_sha(summary: dict, target) -> str | None:
    """Short simulator SHA of a pre-1.4 summary, from ``provenance``: atalla-sim's when the
    run has cycles (they are the number that depends on it), else the functional simulator's."""
    prov = summary.get("provenance") or {}
    key = "atalla_sim_sha" if "cycle" in str(target) and prov.get("atalla_sim_sha") else "functional_sim_sha"
    return (prov.get(key) or "")[:7] or None


INFERRED_LEGEND = ("* path and target inferred: the summary predates schema 1.4, which records them "
                   "(fsim+cycle = one stand-alone ELF run on both simulators)")


def list_runs(out_root: Path, model=None, path=None, target=None) -> list[dict]:
    rows = []
    for d in (sorted(Path(out_root).iterdir()) if Path(out_root).is_dir() else []):
        if not d.is_dir():
            continue
        r = row_of(d)
        if r is None:
            continue
        if model and r["model"] != model:
            continue
        if path and r["path"] != path:
            continue
        if target and target not in str(r["target"]).replace("+", ",").split(","):
            continue
        rows.append(r)
    rows.sort(key=lambda r: (r.get("started") or "", r["run_id"]), reverse=True)
    return rows


def _n(v) -> str:
    return "-" if v is None else f"{v:,}" if isinstance(v, int) else str(v)


def render(rows: list[dict]) -> str:
    if not rows:
        return "no runs"
    w = max(len(r["run_id"]) for r in rows)
    out = [f"{'run':<{w}}  {'kind':<6}{'path':<6}{'target':<15}{'status':<9}{'verdict':<12}"
           f"{'dyn pkts':>10} {'cycles':>11} {'rtl cycles':>11}  sim sha   group"]
    for r in rows:
        path = _n(r["path"]) + ("*" if r.get("path_inferred") else "")
        out.append(f"{r['run_id']:<{w}}  {r['kind']:<6}{path:<6}{_n(r['target']):<15}"
                   f"{_n(r['leg_status']):<9}{_n(r['output_verdict']):<12}{_n(r['dyn_packets']):>10} "
                   f"{_n(r['cycles']):>11} {_n(r['rtl_cycles']):>11}  {_n(r['simulator_sha']):<9} "
                   f"{_n(r['group_id']) if r['kind'] == 'run' else ' '.join(r.get('cross_checks') or [])}")
    if any(r.get("path_inferred") for r in rows):
        out.append(INFERRED_LEGEND)
    return "\n".join(out)
