#!/usr/bin/env python3
"""Per-shape schedule comparison and whole-model estimate for the GEMM shape study
(docs/gemm_schedule_cycle_study.md section 10).

Inputs, all under <programs dir>/.. unless given:
  <programs dir>/summary.json   from cycle_sim/analyze_matrix.py (one row per atalla-sim run)
  <programs dir>/*/packetizers.json   from cycle_sim/fsim_packetizers.py (optional)
  --census census.json          from cycle_sim/gemm_census.py
  --shapes shapes file          class / origin of each shape (cycle_sim/shapes_2026-11-29.txt)

Writes next to summary.json:
  shapes.json / shapes.md   one row per shape: cycles of each schedule (O0, three machine
                            configs), the measured-fastest schedule, what `auto` resolves to
                            in the tree now (gemm.auto_schedule) and what the programs were
                            generated with, auto's regret, O2 cycles with correctness, packet
                            legality of the three images
  models.json / models.md   ESTIMATE: per-model GEMM cycles = sum over census nodes of the
                            standalone program's cycles for that node's shape

usage: python cycle_sim/analyze_shapes.py <programs dir> --census <census.json> [--shapes FILE]
"""
import argparse
import importlib
import importlib.util
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KROOT = ROOT / "atalla-graph" / "kernels"
REAL = ("baseline", "double_buffer", "weight_stationary")
SHORT = {"baseline": "base", "double_buffer": "db", "weight_stationary": "ws"}
TIE_PCT = 1.0     # schedules within this many percent of the fastest count as tied


def load_gemm():
    name = "_atalla_emit_kernels"
    spec = importlib.util.spec_from_file_location(
        name, KROOT / "__init__.py", submodule_search_locations=[str(KROOT)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return importlib.import_module(f"{name}.gemm")


def auto_byte_rule(gemm, M, N, K):
    """auto_schedule() as it was until 2026-11-29 (compares DMA bytes); kept here so the
    tables can show the rule before and after the cycle calibration."""
    if -(-M // 32) <= 1:
        return "double_buffer"
    ws, db = gemm.gemm_traffic(M, N, K, "weight_stationary"), gemm.gemm_traffic(M, N, K, "double_buffer")
    if ws["bytes_loaded"] + ws["bytes_written"] <= db["bytes_loaded"] + db["bytes_written"]:
        return "weight_stationary"
    return "double_buffer"


def key(shape):
    return tuple(int(v) for v in shape.split("x"))


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def fit_auto_model(out, cfg="default"):
    """Least-squares fit of cycles(double_buffer) - cycles(weight_stationary) to the two
    terms auto_schedule() weighs: weight-tile pushes weight_stationary saves and C-tile
    DRAM round trips it adds.  Returns the four constants and the per-shape residuals."""
    import numpy as np
    X, y, names = [], [], []
    for e in out:
        d = e[cfg]
        if "best" not in d:
            continue
        Mt, Nt, Kt = (int(v) for v in e["tiles"].split("x"))
        tm, tn = min(32, e["M"]), min(32, e["N"])
        a, b = (Mt - 1) * Nt * Kt, Mt * Nt * (Kt - 1)
        X.append([a, a * (32 - tn), -b, -b * tm])
        y.append(d["cycles"]["double_buffer"] - d["cycles"]["weight_stationary"])
        names.append(e["shape"])
    X, y = np.array(X, float), np.array(y, float)
    co = np.linalg.lstsq(X, y, rcond=None)[0]
    pred = X @ co
    return dict(
        config=cfg, shapes=len(names),
        model="cycles(db) - cycles(ws) = pushes_saved*(push + push_pad_row*(32-tile_n)) "
              "- c_trips_added*(c_trip + c_trip_row*tile_m); pushes_saved=(Mt-1)*Nt*Kt, c_trips_added=Mt*Nt*(Kt-1)",
        push=round(float(co[0]), 1), push_pad_row=round(float(co[1]), 2),
        c_trip=round(float(co[2]), 1), c_trip_row=round(float(co[3]), 2),
        max_abs_residual_cycles=round(float(np.abs(pred - y).max()), 1),
        sign_agrees=int(sum(1 for p, m in zip(pred, y) if (p > 0) == (m > 0) or abs(m) < 1)),
        rows=[dict(shape=n, pushes_saved=int(x[0]), c_trips_added=int(-x[2]), measured_db_minus_ws=int(m),
                   fitted=round(float(p), 1)) for n, x, m, p in zip(names, X, y, pred)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("programs")
    ap.add_argument("--census")
    ap.add_argument("--shapes", default=str(ROOT / "cycle_sim" / "shapes_2026-11-29.txt"))
    a = ap.parse_args()
    root = Path(a.programs)
    gemm = load_gemm()
    rows = json.loads((root / "summary.json").read_text())
    origin = {}
    for ln in Path(a.shapes).read_text().splitlines():
        if ln.strip() and not ln.lstrip().startswith("#"):
            p = ln.split(None, 2)
            origin[p[0]] = dict(cls=p[1], where=p[2] if len(p) > 2 else "")
    cyc = defaultdict(dict)            # (shape, opt, config) -> schedule -> row
    for r in rows:
        cyc[(r["shape"], r["opt"], r["config"])][r["schedule"]] = r
    pk = {}
    for d in root.iterdir():
        if (d / "packetizers.json").exists():
            j = json.loads((d / "packetizers.json").read_text())
            pk[(j["shape"], j["schedule"])] = j

    out = []
    for shape in sorted({r["shape"] for r in rows}, key=key):
        M, N, K = key(shape)
        Mt, Nt, Kt = -(-M // 32), -(-N // 32), -(-K // 32)
        e = OrderedDict(shape=shape, M=M, N=N, K=K, tiles=f"{Mt}x{Nt}x{Kt}", **origin.get(shape, dict(cls="?", where="")))
        e["auto_now"] = gemm.auto_schedule(M, N, K)
        e["auto_before"] = auto_byte_rule(gemm, M, N, K)
        for cfg in ("default", "rtl_like", "warm"):
            c = cyc.get((shape, "O0", cfg), {})
            ok = {s: c[s]["cycles"] for s in REAL if s in c and c[s]["output_correct"] and c[s]["cycles"]}
            wrong = [s for s in list(REAL) + ["auto"] if s in c and not c[s]["output_correct"]]
            ce = OrderedDict(cycles={s: (c[s]["cycles"] if s in c else None) for s in list(REAL) + ["auto"]},
                             wrong_output=wrong)
            if "auto" in c:
                ce["auto_program_resolved_to"] = c["auto"].get("resolved_schedule")
            if len(ok) == len(REAL):
                best = min(ok, key=ok.get)
                ce["best"] = best
                ce["tied_with_best"] = sorted(s for s in ok if s != best and pct(ok[s], ok[best]) <= TIE_PCT)
                ce["saving_best_vs_baseline_pct"] = round(-pct(ok[best], ok["baseline"]), 2)
                ce["delta_pct"] = {s: round(pct(ok[s], ok["baseline"]), 2) for s in REAL}
                ce["auto_now_cycles"] = ok[e["auto_now"]]
                ce["auto_now_regret_pct"] = round(pct(ok[e["auto_now"]], ok[best]), 2)
                ce["auto_now_is_best"] = e["auto_now"] == best or e["auto_now"] in ce["tied_with_best"]
                ce["saving_auto_now_vs_baseline_pct"] = round(-pct(ok[e["auto_now"]], ok["baseline"]), 2)
                ce["auto_before_cycles"] = ok[e["auto_before"]]
                ce["auto_before_regret_pct"] = round(pct(ok[e["auto_before"]], ok[best]), 2)
                ce["auto_before_is_best"] = e["auto_before"] == best or e["auto_before"] in ce["tied_with_best"]
                if "auto" in c and c["auto"]["cycles"] and c["auto"]["output_correct"]:
                    ce["auto_program_cycles"] = c["auto"]["cycles"]
                    ce["auto_program_vs_resolved_pct"] = round(
                        pct(c["auto"]["cycles"], ok[c["auto"].get("resolved_schedule", e["auto_now"])]), 3)
            e[cfg] = ce
        c2 = cyc.get((shape, "O2", "default"), {})
        e["O2_default"] = {s: dict(cycles=c2[s]["cycles"], correct=c2[s]["output_correct"],
                                   cos=c2[s].get("cos_vs_numpy")) for s in list(REAL) + ["auto"] if s in c2}
        d0 = cyc.get((shape, "O0", "default"), {})
        e["counts_default"] = {s: dict(packets=d0[s]["packets"], lw_vi=d0[s]["lw_vi"], sdma_load=d0[s]["sdma_load"],
                                       sdma_store=d0[s]["sdma_store"], dram_scpad_bytes=d0[s]["dram_scpad_bytes"],
                                       traffic_model_bytes=d0[s]["model_bytes"])
                               for s in REAL if s in d0 and d0[s]["cycles"]}
        e["packets"] = {}
        for s in REAL:
            j = pk.get((shape, s))
            if j:
                e["packets"][s] = dict(
                    legacy_legal=j["legacy"].get("legal"), legacy_violating_rows=j["legacy"].get("violating_rows"),
                    legacy_rows=j["legacy"].get("packet_rows"), legacy_dyn_packets=j["legacy"].get("dyn_packets"),
                    legacy_correct=j["legacy"].get("output_correct"),
                    compiler_legal=j["compiler"].get("legal"), compiler_rows=j["compiler"].get("packet_rows"),
                    compiler_dyn_packets=j["compiler"].get("dyn_packets"),
                    compiler_correct=j["compiler"].get("output_correct"),
                    bit_identical=j.get("bit_identical_legacy_vs_compiler"),
                    atalla_sim_image_legal=(j.get("atalla_sim_O0_image") or {}).get("legal"))
        out.append(e)
    (root / "shapes.json").write_text(json.dumps(out, indent=1) + "\n")
    fits = {cfg: fit_auto_model(out, cfg) for cfg in ("default", "rtl_like", "warm")}
    (root / "auto_fit.json").write_text(json.dumps(fits, indent=1) + "\n")
    for cfg, ft in fits.items():
        print(f"fit[{cfg}]: push {ft['push']} + {ft['push_pad_row']}/pad row, C trip {ft['c_trip']} + "
              f"{ft['c_trip_row']}/row; max |residual| {ft['max_abs_residual_cycles']} cycles over {ft['shapes']} shapes")

    def f(n):
        return "n/a" if n is None else f"{n:,}"

    L = ["# GEMM schedule cycles per shape (atalla-sim, -O0)", "",
         "Generated by `cycle_sim/analyze_shapes.py`. Cycles are from the `default` machine config unless a column says",
         "otherwise. `best` = fewest cycles among the three schedules with correct output; schedules within "
         f"{TIE_PCT}% of it are listed as ties. `auto` = what `gemm.auto_schedule()` returns in this tree; `auto before` =",
         "the DMA-byte rule it replaced. `regret` = cycles of the picked schedule over the fastest one. `auto run` = cycles",
         "of the separately compiled and simulated `auto` program (same C as the schedule it resolves to).", "",
         "| shape MxNxK | tiles | class | baseline | double_buffer | weight_stationary | best (saving vs baseline) | "
         "auto before (regret) | auto now (regret) | auto run | best rtl_like | best warm |",
         "|---|---|---|---:|---:|---:|---|---|---|---:|---|---|"]
    for e in out:
        d = e["default"]
        if "best" not in d:
            L.append(f"| {e['shape']} | {e['tiles']} | {e['cls']} | " + " | ".join(f(d['cycles'][s]) for s in REAL) +
                     f" | incomplete (wrong output: {', '.join(d['wrong_output']) or 'none'}) | {e['auto_before']} | "
                     f"{e['auto_now']} | | | |")
            continue
        cells = []
        for s in REAL:
            dl = "" if s == "baseline" else f" ({d['delta_pct'][s]:+.1f}%)"
            cells.append(f"{d['cycles'][s]:,}{dl}")
        tie = f"; tie: {', '.join(d['tied_with_best'])}" if d["tied_with_best"] else ""
        L.append(f"| {e['shape']} | {e['tiles']} | {e['cls']} | {' | '.join(cells)} | "
                 f"{d['best']} (-{d['saving_best_vs_baseline_pct']:.1f}%){tie} | "
                 f"{SHORT[e['auto_before']]} ({d['auto_before_regret_pct']:+.1f}%) | "
                 f"{SHORT[e['auto_now']]} ({d['auto_now_regret_pct']:+.1f}%) | {f(d.get('auto_program_cycles'))} | "
                 f"{e['rtl_like'].get('best', 'n/a')} | {e['warm'].get('best', 'n/a')} |")
    L += ["", "## -O2 (atalla-sim's own flags), default config: cycles with correctness", "",
          "| shape | baseline | double_buffer | weight_stationary |", "|---|---|---|---|"]
    for e in out:
        o = e["O2_default"]
        L.append(f"| {e['shape']} | " + " | ".join(
            (f"{o[s]['cycles']:,} ({'correct' if o[s]['correct'] else 'WRONG'})" if s in o and o[s]["cycles"] else
             ("FAILED" if s in o else "not run")) for s in REAL) + " |")
    L += ["", "## Packet legality (compiler `ci/packet_legality.audit_image`) and functional-sim dynamic packets", "",
          "`legacy` = `ATALLA_PACKETIZER` unset (this branch's default, functional sim `schedule_program`); `compiler` = "
          "`ATALLA_PACKETIZER=compiler`; `atalla-sim image` = the `-O0 -p` image the cycle numbers above come from.", "",
          "| shape | schedule | legacy: violating / rows | legacy dyn pkts | compiler: violating / rows | compiler dyn pkts | "
          "outputs bit-identical | atalla-sim image legal |", "|---|---|---:|---:|---:|---:|---|---|"]
    for e in out:
        for s in REAL:
            p = e["packets"].get(s)
            if not p:
                continue
            L.append(f"| {e['shape']} | {s} | {p['legacy_violating_rows']} / {p['legacy_rows']} | {f(p['legacy_dyn_packets'])} | "
                     f"{0 if p['compiler_legal'] else 'VIOLATIONS'} / {p['compiler_rows']} | {f(p['compiler_dyn_packets'])} | "
                     f"{'yes' if p['bit_identical'] else 'NO'} | "
                     f"{ {True: 'yes', False: 'NO', None: 'n/a'}[p['atalla_sim_image_legal']] } |")
    (root / "shapes.md").write_text("\n".join(L) + "\n")

    if a.census:
        census = json.loads(Path(a.census).read_text())
        by = {e["shape"]: e for e in out}
        models = OrderedDict()
        for label, c in census["graph_models"].items():
            tot = defaultdict(int)
            nodes = []
            complete = True
            for r in c["gemm"]:
                if r.get("fused"):
                    continue
                e = by.get(f"{r['M']}x{r['N']}x{r['K']}")
                if not e or "best" not in e["default"]:
                    complete = False
                    continue
                cy = e["default"]["cycles"]
                best = e["default"]["best"]
                for s in REAL:
                    tot[s] += cy[s]
                tot["auto_now"] += cy[e["auto_now"]]
                tot["auto_before"] += cy[e["auto_before"]]
                tot["best_per_shape"] += cy[best]
                nodes.append(dict(node=r["node"], shape=e["shape"], role=r["role"], baseline=cy["baseline"],
                                  best=best, best_cycles=cy[best], auto_now=e["auto_now"], auto_now_cycles=cy[e["auto_now"]],
                                  auto_before=e["auto_before"], auto_before_cycles=cy[e["auto_before"]]))
            run = c.get("run") or {}
            models[label] = dict(
                estimate=True, complete=complete, gemm_nodes=len(nodes), cycles=dict(tot),
                change_vs_baseline_pct={k: round(pct(v, tot["baseline"]), 2) for k, v in tot.items() if k != "baseline"}
                if tot["baseline"] else {},
                gemm_share_of_dyn_packets=run.get("gemm_share_of_dyn_packets"), nodes=nodes)
        (root / "models.json").write_text(json.dumps(models, indent=1) + "\n")
        L = ["# ESTIMATE: per-model GEMM cycles by schedule", "",
             "Not a measurement of a model run. Each GEMM node of the census is charged the cycles of the standalone",
             "atalla-sim program of its shape (-O0, `default` config, seed-42 random inputs), summed per model. Non-GEMM",
             "nodes are not included (no cycle numbers for them on this path), so the percentages are changes in GEMM",
             "cycles only; `GEMM share of dyn pkts` (functional sim, baseline schedule) indicates how much of the model",
             "that is. Each standalone program also carries its own start-up and halt drain.", "",
             "| model | GEMM nodes | GEMM share of dyn pkts | baseline | double_buffer | weight_stationary | auto before | "
             "auto now | best per shape |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, m in models.items():
            t, ch = m["cycles"], m["change_vs_baseline_pct"]
            if not t:
                continue
            sh = f"{100 * m['gemm_share_of_dyn_packets']:.1f}%" if m["gemm_share_of_dyn_packets"] else ""
            L.append(f"| {label}{'' if m['complete'] else ' (incomplete)'} | {m['gemm_nodes']} | {sh} | {t['baseline']:,} | " +
                     " | ".join(f"{t[k]:,} ({ch[k]:+.1f}%)" for k in
                                ("double_buffer", "weight_stationary", "auto_before", "auto_now", "best_per_shape")) + " |")
        (root / "models.md").write_text("\n".join(L) + "\n")
    print((root / "shapes.md").read_text().split("## -O2")[0])
    if a.census:
        print((root / "models.md").read_text())


if __name__ == "__main__":
    main()
