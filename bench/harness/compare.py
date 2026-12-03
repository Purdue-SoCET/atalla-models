"""Compare legs: cross-check records (same program, bit-equal values) and side-by-side tables.

A cross-check passes only when both legs ran the same program (equal SHA-256), both
recorded the same set of tensors, and every one is bit-equal. It compares the raw
DRAM halfwords of each tensor region (``dram_bf16``) when both legs recorded them,
else the logical values; a leg whose logical values contradict its own raw region,
or whose region holds unknown (``x``) bytes, fails. The cycle delta between two legs
is reported and never decides the verdict: atalla-sim and the RTL are not expected
to take the same number of cycles.

This is a different question from a leg's *output check*, which asks whether the
values are within a tolerance of the PyTorch reference. A leg can pass its output
check and fail a cross-check (two simulators that differ by an ulp), and the reverse.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import listing, schema, tensors as T, util

METHOD = ("bf16 bit-exact per tensor: raw DRAM halfwords of each tensor region when both legs "
          "recorded them, else logical values")
DIFFERENT_PROGRAMS = "different programs; bit equality not expected"
ORDER = ("fsim", "cycle", "rtl")
PAIRS = ("fsim-cycle", "cycle-rtl", "fsim-rtl")


def resolve(run: str, out_root: Path) -> Path:
    p = Path(run)
    if p.is_dir():
        return p.resolve()
    q = Path(out_root) / run
    if q.is_dir():
        return q.resolve()
    raise FileNotFoundError(f"no run or group named {run!r} (looked in {out_root})")


def is_group(d: Path) -> bool:
    return (d / "group.json").is_file()


def load_leg(d: Path) -> dict:
    s = util.read_json(d / "summary.json")
    if s is None:
        raise FileNotFoundError(f"{d.name} has no summary.json")
    tf = d / "tensors.json"
    return {"run_id": d.name, "dir": d, "summary": s, "tensors_path": tf if tf.is_file() else None}


def leg_cycles(summary: dict) -> int | None:
    """The leg's own cycle count: atalla-sim cycles for a cycle leg, RTL cycles for an RTL leg."""
    t = schema.infer_leg(summary)[1]
    if t == "rtl":
        return ((summary.get("target_metrics") or {}).get("rtl") or {}).get("cycles")
    if t in ("cycle", "fsim+cycle"):
        return summary.get("cycles")
    return None


def compare_tensors(a: dict, b: dict) -> dict:
    """Bit comparison of two tensor files.

    ``equal`` needs the same set of nodes on both sides and every one bit-equal; the
    nodes only one side has are listed (``only_in_a`` / ``only_in_b``), so a pass can
    never rest on a subset. A node with unknown (``x``) bytes on either side is unequal.

    Elements are counted, not only tensors: a tensor is compared only when both lists
    hold at least one element and are of equal length. Otherwise it is unequal and
    listed in ``not_compared`` with the reason, so a pass can never rest on zero
    compared elements. ``tensors_common`` is how many nodes both files list,
    ``tensors_compared`` how many of them were compared element by element (or hold
    unknown bytes), ``elements_compared`` the number of halfwords compared."""
    bn = {t["node"]: t for t in b["tensors"]}
    an = {t["node"] for t in a["tensors"]}
    only_a = [t["node"] for t in a["tensors"] if t["node"] not in bn]
    only_b = [t["node"] for t in b["tensors"] if t["node"] not in an]
    common = compared = equal = elements = 0
    first = None
    unknown, not_compared = [], []
    for ta in a["tensors"]:
        tb = bn.get(ta["node"])
        if tb is None:
            continue
        common += 1
        key = "dram_bf16" if "dram_bf16" in ta and "dram_bf16" in tb else "bf16"
        va, vb = ta.get(key) or [], tb.get(key) or []
        if not va or not vb:
            not_compared.append({"node": ta["node"], "reason": f"no element to compare ({len(va)} vs {len(vb)} in {key})"})
            continue
        if len(va) != len(vb):
            not_compared.append({"node": ta["node"], "reason": f"lengths differ ({len(va)} vs {len(vb)} in {key})"})
            continue
        compared += 1
        if ta.get("unknown_bytes") or tb.get("unknown_bytes"):
            unknown.append(ta["node"])
            continue
        elements += len(va)
        if va == vb:
            equal += 1
            continue
        if first is None:
            idx = next(i for i, (x, y) in enumerate(zip(va, vb)) if x != y)
            first = {"node": ta["node"], "index": idx, "a": va[idx], "b": vb[idx]}
    return {"method": METHOD, "tensors_common": common, "tensors_compared": compared, "tensors_equal": equal,
            "elements_compared": elements, "only_in_a": only_a, "only_in_b": only_b,
            "unknown_value_nodes": unknown, "not_compared": not_compared,
            "equal": (elements > 0 and common == compared == equal and not only_a and not only_b
                      and not not_compared),
            "first_mismatch": first}


def cross_check(a: dict, b: dict, pair: str | None = None) -> dict:
    """One cross-check record for two loaded legs (see :func:`load_leg`)."""
    sa, sb = a["summary"], b["summary"]
    # the target of a pre-1.4 summary is inferred (schema.infer_leg), never printed as None
    pair = pair or f"{schema.infer_leg(sa)[1]}-{schema.infer_leg(sb)[1]}"
    rec = {"pair": pair, "legs": [a["run_id"], b["run_id"]], "program_equal": None, "values": None,
           "cycles": None, "verdict": "not_comparable", "reason": None}
    not_ran = [x["run_id"] for x in (a, b) if x["summary"].get("leg_status") not in (None, "ran")]
    if not_ran:
        rec["reason"] = "leg did not run: " + ", ".join(not_ran)
        return rec
    ha, hb = (sa.get("program") or {}).get("sha256"), (sb.get("program") or {}).get("sha256")
    if ha is None and sa.get("provenance"):
        ha = sa["provenance"].get("elf_sha256")
    if hb is None and sb.get("provenance"):
        hb = sb["provenance"].get("elf_sha256")
    rec["program_equal"] = None if ha is None or hb is None else ha == hb
    ca, cb = leg_cycles(sa), leg_cycles(sb)
    if ca is not None or cb is not None:
        both = ca is not None and cb is not None
        rec["cycles"] = {"a": ca, "b": cb, "delta": cb - ca if both else None,
                         "ratio": round(cb / ca, 6) if both and ca else None}
    if rec["program_equal"] is False:
        rec["reason"] = DIFFERENT_PROGRAMS
        return rec
    if rec["program_equal"] is None:
        rec["reason"] = "a leg has no program SHA-256, so it is not known that both ran the same program"
        return rec
    missing = [x["run_id"] for x in (a, b) if x["tensors_path"] is None]
    if missing:
        why = {"fx": "values are not read back from atalla-sim for FX programs",
               "mlir": "no tensor files for MLIR programs in v1"}.get(schema.infer_leg(sa)[0],
                                                                      "the leg recorded no tensors")
        rec["reason"] = f"no tensors for {', '.join(missing)}: {why}"
        return rec
    fa, fb = T.load(a["tensors_path"]), T.load(b["tensors_path"])
    # a tensor file names the program it was read from: one that names another program does not
    # belong to this leg, whatever its values are
    foreign = [x["run_id"] for x, f, h in ((a, fa, ha), (b, fb, hb))
               if f.get("program_sha256") and f["program_sha256"] != h]
    if foreign:
        rec["verdict"] = "fail"
        rec["reason"] = "; ".join(f"tensors.json of {rid} is of another program" for rid in foreign)
        return rec
    rec["values"] = v = compare_tensors(fa, fb)
    if v["tensors_common"] == 0:
        rec["reason"] = "the two legs have no tensor in common"
        return rec
    # a file whose logical values are not what its own raw region decodes to was altered or
    # mis-decoded: the raw regions may still be equal, but the file cannot be trusted
    broken = {x["run_id"]: T.inconsistent_nodes(f) for x, f in ((a, fa), (b, fb))}
    broken = {k: n for k, n in broken.items() if n}
    v["inconsistent"] = broken
    rec["verdict"] = "pass" if v["equal"] and not broken else "fail"
    if rec["verdict"] == "fail":
        why = []
        m = v["first_mismatch"]
        if m is not None:
            why.append(f"tensor {m['node']} differs at index {m['index']}: 0x{m['a'] or 0:04x} vs 0x{m['b'] or 0:04x}")
        if v["not_compared"]:
            why.append("not compared: " + ", ".join(f"{n['node']} ({n['reason']})" for n in v["not_compared"][:4])
                       + (f" and {len(v['not_compared']) - 4} more" if len(v["not_compared"]) > 4 else ""))
        if v["elements_compared"] == 0:
            why.append("no element was compared")
        if v["unknown_value_nodes"]:
            why.append("unknown 'x' bytes in the region of " + ", ".join(v["unknown_value_nodes"]))
        if v["only_in_a"] or v["only_in_b"]:
            why.append("tensor sets differ: only in %s: %s; only in %s: %s" % (
                a["run_id"], ", ".join(v["only_in_a"]) or "-", b["run_id"], ", ".join(v["only_in_b"]) or "-"))
        for rid, nodes in broken.items():
            why.append(f"{rid}: logical values contradict the raw DRAM region for " + ", ".join(nodes))
        rec["reason"] = "; ".join(why)
    return rec


def cross_check_group(out_root: Path, group: dict, pairs) -> list[dict]:
    """The requested pairs of one group; a leg that did not run makes its pairs not_comparable."""
    by_target = {l["target"]: l for l in group["legs"]}
    out = []
    for pair in pairs:
        if pair not in PAIRS:
            raise ValueError(f"unknown cross-check pair {pair!r}; choose from {', '.join(PAIRS)}")
        ta, tb = pair.split("-")
        la, lb = by_target.get(ta), by_target.get(tb)
        bad = [f"{t} ({(l or {}).get('status', 'not requested')})" for t, l in ((ta, la), (tb, lb))
               if l is None or l.get("status") != "ran" or not l.get("run_id")]
        if bad:
            out.append({"pair": pair, "legs": [(la or {}).get("run_id"), (lb or {}).get("run_id")],
                        "program_equal": None, "values": None, "cycles": None, "verdict": "not_comparable",
                        "reason": "leg did not run: " + ", ".join(bad)})
            continue
        out.append(cross_check(load_leg(Path(out_root) / la["run_id"]), load_leg(Path(out_root) / lb["run_id"]),
                               pair))
    return out


def _n(v) -> str:
    return "-" if v is None else f"{v:,}" if isinstance(v, int) else str(v)


def render_cross_checks(records: list[dict]) -> str:
    if not records:
        return "cross-checks: none requested"
    w = max([len(r["pair"]) for r in records] + [9]) + 2
    out = ["cross-checks:",
           f"  {'pair':<{w}}{'program':<10}{'tensors equal':<15}{'cycles a':>11} {'cycles b':>11} {'delta':>9} "
           f"{'ratio':>7}  verdict"]
    for r in records:
        v, c = r.get("values") or {}, r.get("cycles") or {}
        prog = {True: "equal", False: "differs", None: "unknown"}[r.get("program_equal")]
        teq = f"{v['tensors_equal']}/{v.get('tensors_common', v['tensors_compared'])}" if v else "-"
        ratio = f"{c['ratio']:.3f}" if c.get("ratio") is not None else "-"
        line = (f"  {r['pair']:<{w}}{prog:<10}{teq:<15}{_n(c.get('a')):>11} {_n(c.get('b')):>11} "
                f"{_n(c.get('delta')):>9} {ratio:>7}  {r['verdict']}")
        if r.get("reason"):
            line += f" ({r['reason']})"
        out.append(line)
    out.append("  (the cycle delta is informational; the verdict is bit equality of the same program;")
    out.append("   not_comparable means nothing was compared, which is not a pass)")
    return "\n".join(out)


def leg_row(leg: dict) -> dict:
    s = leg["summary"]
    path, target, inferred = schema.infer_leg(s)
    tools = s.get("tools") or {}
    sim = tools.get("rtl" if target == "rtl" else "simulator") or {}
    return {"run_id": leg["run_id"], "path": path, "target": target, "path_inferred": inferred,
            "status": s.get("leg_status") or "ran",
            "verdict": (s.get("output_check") or {}).get("verdict") or s.get("verdict"),
            "final_cosine": s.get("final_cosine"), "dyn_packets": s.get("dyn_packets"),
            "cycles": s.get("cycles"),
            "rtl_cycles": ((s.get("target_metrics") or {}).get("rtl") or {}).get("cycles"),
            "program_sha256": (s.get("program") or {}).get("sha256") or (s.get("provenance") or {}).get("elf_sha256"),
            "simulator_sha": sim.get("short_sha") or listing.legacy_sim_sha(s, target),
            "opt_level": s.get("opt_level")}


def render_rows(rows: list[dict]) -> str:
    w = max(len(r["run_id"]) for r in rows)
    out = [f"{'run':<{w}}  {'path':<6}{'target':<11}{'status':<8}{'verdict':<12}{'final cos':>10} "
           f"{'dyn pkts':>10} {'cycles':>11} {'rtl cycles':>11}  {'program':<13}{'sim sha':<9}opt"]
    for r in rows:
        cos = f"{r['final_cosine']:.6f}" if r["final_cosine"] is not None else "-"
        path = r["path"] + ("*" if r.get("path_inferred") else "")
        out.append(f"{r['run_id']:<{w}}  {path:<6}{_n(r['target']):<11}{_n(r['status']):<8}"
                   f"{_n(r['verdict']):<12}{cos:>10} {_n(r['dyn_packets']):>10} {_n(r['cycles']):>11} "
                   f"{_n(r['rtl_cycles']):>11}  {(r['program_sha256'] or '-')[:12]:<13}"
                   f"{_n(r['simulator_sha']):<9}{_n(r['opt_level'])}")
    if any(r.get("path_inferred") for r in rows):
        out.append(listing.INFERRED_LEGEND)
    return "\n".join(out)


def group_legs(group_dir: Path) -> list[dict]:
    group = util.read_json(group_dir / "group.json") or {}
    return [load_leg(group_dir.parent / l["run_id"]) for l in group.get("legs", [])
            if l.get("run_id") and (group_dir.parent / l["run_id"] / "summary.json").is_file()]


def all_pairs(legs: list[dict]) -> list[dict]:
    """Every pair of the given legs, in simulator order within a group."""
    def key(leg):
        t = schema.infer_leg(leg["summary"])[1]
        return ORDER.index(t) if t in ORDER else len(ORDER)
    out = []
    for i, a in enumerate(legs):
        for b in legs[i + 1:]:
            x, y = (a, b) if key(a) <= key(b) else (b, a)
            out.append(cross_check(x, y))
    return out


def compare_group(group_dir: Path, pairs=None) -> dict:
    """Legs table and cross-check records of one group (all pairs unless ``pairs`` is given)."""
    group_dir = Path(group_dir)
    group = util.read_json(group_dir / "group.json")
    if group is None:
        raise FileNotFoundError(f"{group_dir} has no group.json")
    legs = group_legs(group_dir)
    recs = cross_check_group(group_dir.parent, group, pairs) if pairs else all_pairs(legs)
    return {"group_id": group["group_id"], "legs": [leg_row(l) for l in legs], "cross_checks": recs}


def compare_dirs(dirs) -> dict:
    """Side-by-side rows and every pairwise cross-check of the given leg / group directories."""
    legs: list[dict] = []
    for d in dirs:
        d = Path(d)
        legs += group_legs(d) if is_group(d) else [load_leg(d)]
    if not legs:
        raise FileNotFoundError("nothing to compare: no leg with a summary.json")
    return {"legs": [leg_row(l) for l in legs], "cross_checks": all_pairs(legs)}


def main_compare(runs: list[str], out_root: Path, as_json: bool = False, strict: bool = False) -> int:
    data = compare_dirs([resolve(r, out_root) for r in runs])
    recs = data["cross_checks"]
    if as_json:
        print(json.dumps(data, indent=2))
    else:
        print(render_rows(data["legs"]))
        print()
        print(render_cross_checks(recs) if recs else "one leg: nothing to cross-check")
    if any(r["verdict"] == "fail" for r in recs):
        return 1
    if strict and any(r["verdict"] == "not_comparable" for r in recs):
        return 4
    return 0
