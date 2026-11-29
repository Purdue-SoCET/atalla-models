#!/usr/bin/env python
"""Write the README table for a directory of inference-stack runs.

    python bench/inference/build_inference_readme.py \
        --baselines docs/baselines-inference-2026-11-29 \
        [--legacy-run docs/baselines/alexnet_small__scale0.01-chained__20261104-1458] \
        [--rtl-repo <atalla checkout> --rtl-rev 40b7fcd9]

Every number is read from the run directories' summary.json; nothing is typed
by hand. With --rtl-repo the sha256 of the ELFs checked into the RTL repo
(tb/elf/alexnet_small/*.elf at --rtl-rev) is compared with the ELF each run
built. Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import subprocess
from pathlib import Path

RTL_ELFS = ("tb/elf/alexnet_small/alexnet_small.elf", "tb/elf/alexnet_small/shapes_triangle.elf")


def n(v, fmt="{:,}"):
    return "n/a" if v is None else fmt.format(v)


def pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def yn(v):
    return "n/a" if v is None else ("yes" if v else "NO")


def label(s):
    out = f"{s['model']} / {s['tag']}"
    return out


def rtl_hashes(repo, rev):
    out = {}
    for path in RTL_ELFS:
        r = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{path}"], capture_output=True)
        if r.returncode == 0:
            out[hashlib.sha256(r.stdout).hexdigest()] = path
    return out


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def build(baselines: Path, legacy: Path | None, rtl_repo: Path | None, rtl_rev: str) -> str:
    runs = [json.loads(p.read_text()) for p in sorted(baselines.glob("*/summary.json"))]
    runs.sort(key=lambda s: (s.get("cycles") or 0))
    rtl = rtl_hashes(rtl_repo, rtl_rev) if rtl_repo else {}
    md = ["# Inference-stack baselines (atalla-inference ELF on functional sim + atalla-sim)", "",
          f"Generated {_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')} by "
          "`bench/inference/build_inference_readme.py` from `*/summary.json` in this directory. "
          "What the columns mean, how the runs were produced and how they relate to RTL and to the "
          "legacy per-node numbers: `docs/inference_stack_benchmarks.md`.", ""]
    if not runs:
        return "\n".join(md + ["No runs."]) + "\n"

    p0 = runs[0]["provenance"]
    md += ["## Stack under test", ""]
    rows = []
    for key, name in (("atalla_inference", "atalla-inference"), ("atalla_kernels", "atalla-kernels"),
                      ("compiler", "aihw-ppci-compiler"), ("functional_sim", "atalla-functional-sim"),
                      ("atalla_sim", "atalla-sim"), ("datasets", "atalla-training-datasets"),
                      ("atalla_models", "atalla-models (this harness)")):
        shas = sorted({(s["provenance"]["repos"].get(key) or {}).get("sha") or "n/a" for s in runs})
        info = p0["repos"].get(key) or {}
        rows.append([name, ", ".join(f"`{x[:10]}`" for x in shas), info.get("describe") or "",
                     yn(not any((s["provenance"]["repos"].get(key) or {}).get("dirty") for s in runs)),
                     yn(info.get("matches_pin")) if "matches_pin" in info else "n/a"])
    md += table(["Repo", "SHA (all runs)", "git describe", "Clean tree", "Equals atalla-inference gitlink"], rows)
    cfg = p0.get("atalla_sim_config") or {}
    ic, dc = cfg.get("icache") or {}, cfg.get("dcache") or {}
    md += ["", f"atalla-sim configuration (same for all runs): version {cfg.get('atalla_sim_version')}, "
               f"{cfg.get('isa_fingerprint')}; `build_atalla_platform` defaults plus "
               f"`{cfg.get('platform_kwargs_passed_by_atalla_inference')}`; "
               f"icache {n(ic.get('size_bytes'))} B ({ic.get('lines')} x {ic.get('line_bytes')} B lines, "
               f"{ic.get('mapping')}, {ic.get('starts')} start); dcache {n(dc.get('size_bytes'))} B "
               f"{dc.get('ways')}-way; DRAM model: {cfg.get('dram_model')}, {cfg.get('dram_burst_bytes')} B bursts, "
               f"AXI bus: {yn(cfg.get('axi_bus'))}; {cfg.get('systolic_array')} array "
               f"{cfg.get('systolic_array_size')}x{cfg.get('systolic_array_size')}, {cfg.get('lane_count')} lanes, "
               f"{cfg.get('scratchpads')} scratchpads; native extension: {cfg.get('native_extension')}. "
               f"Compiler: -O{p0.get('compiler_opt_level')} through {p0.get('compiler_policy')}.", ""]

    md += ["## Headline table", ""]
    rows = []
    for s in runs:
        st, a = s["inference_stack"], s["inference_stack"]["accuracy"]
        sha = s["provenance"].get("elf_sha256") or ""
        rows.append([label(s), n(s.get("scale"), "{}"), f"{a['layers_passed']}/{a['layers_total']}",
                     n(s.get("final_cosine"), "{:.6f}"), n(a.get("max_abs_error_any_layer"), "{:.4g}"),
                     yn(a.get("bit_exact_functional_vs_cycle_all_layers")),
                     n(s.get("cycles")), n(s.get("stalls")), n(s.get("dyn_packets")),
                     n(s.get("dyn_packets_non_nop")), n(s.get("retired_instructions")),
                     n(s.get("sched_packets")), n(s.get("flops")), n(s.get("bytes_total")),
                     f"`{sha[:16]}`", rtl.get(sha, "no") if rtl else "not checked", s["run_id"]])
    md += table(["Model / tag", "Scale", "Layers within atol/rtol of PyTorch", "Final cosine",
                 "Max abs err (any layer)", "fsim == atalla-sim, bit-exact, all layers",
                 "**Cycles** (atalla-sim)", "Stall cycles", "Dyn packets (fsim, incl. NOP packets)",
                 "Non-NOP packets (fsim = atalla-sim issued)", "Retired instrs", "Static packets (ELF)",
                 "FLOPs (fsim counted)", "SDMA bytes (fsim)", "ELF sha256", "Same bytes as RTL repo ELF",
                 "Run id"], rows)

    md += ["", "## Where the cycles go (atalla-sim PerfMonitor; shares of total cycles, sum to 100%)", ""]
    rows = []
    for s in runs:
        c = s["inference_stack"]["cycle_accurate"]["cycle_shares"]
        w = c["stall_hazard_waiting_on"]
        rows.append([label(s), n(s["cycles"]), pct(c["issue"]), pct(c["frontend_icache_miss"]),
                     pct(c["frontend_refill_after_flush"]), pct(c["stall_register_hazard"]),
                     ", ".join(f"{k} {pct(v)}" for k, v in list(w.items())[:3]),
                     pct(c["stall_other"]), pct(c["halt_drain"])])
    md += table(["Model / tag", "Cycles", "Packet issued", "icache miss (frontend:icache)",
                 "Refill after flush (frontend:refill)", "Register-hazard stall", "...waiting on (top 3)",
                 "Other stalls", "Halt drain"], rows)

    md += ["", "## Unit utilisation (busy cycles / total cycles; units overlap, columns do not sum to 100%)", ""]
    rows = []
    for s in runs:
        ca = s["inference_stack"]["cycle_accurate"]
        u = ca["unit_utilisation"]
        rows.append([label(s), pct(u["systolic_array"]), pct(u["gsau"]), pct(u["vector_lanes"]),
                     " / ".join(pct(v) for v in u["vector_load_store"].values()) or "0",
                     " / ".join(f"{k} {pct(v)}" for k, v in u["scalar_execute"].items()) or "0",
                     pct(u["scalar_lsu"]), pct(u["dcache"]),
                     " / ".join(pct(v) for v in u["sdma"].values()) or "0", pct(u["dram_channel"]),
                     n(ca["work"]["array_mac_utilization"], "{:.4%}"),
                     n(ca["memory"]["icache"]["fills"]), n(ca["issue"]["flushes"])])
    md += table(["Model / tag", "Systolic array", "GSAU", "Vector lanes", "VLSU0 / VLSU1 ...", "Scalar EX units",
                 "Scalar LSU", "dcache", "SDMA per scratchpad", "DRAM channel", "Array MAC utilisation",
                 "icache line fills", "Flushes"], rows)

    md += ["", "## Instruction mix (ops issued on atalla-sim, by executing unit)", ""]
    rows = []
    for s in runs:
        ca = s["inference_stack"]["cycle_accurate"]
        g, tot = ca["instruction_mix_by_unit"], ca["issue"]["ops"] or 1
        rows.append([label(s), n(tot)] + [f"{n(g[k])} ({pct(g[k] / tot)})" for k in
                                         ("scalar", "scalar_mem", "branch", "vector", "vector_mem", "systolic", "sdma")]
                    + [pct(ca["issue"]["slot_utilization"])])
    md += table(["Model / tag", "Ops", "Scalar ALU/BF16/convert", "Scalar load/store", "Branch", "Vector lanes",
                 "Vector reg load/store", "Systolic (gemm + lw.vi)", "SDMA", "Slot fill of issued packets"], rows)

    md += ["", "## Cycles by function (atalla-sim Profiler rolled up by ELF function symbol; top 8)", ""]
    for s in runs:
        fs = s["inference_stack"]["cycle_accurate"]["cycles_by_function"] or []
        md += [f"**{label(s)}**: " + "; ".join(f"`{f['function']}` {n(f['cycles'])} ({pct(f['share'])})"
                                             for f in fs[:8]), ""]

    md += ["## Per-layer attribution", "",
           "One row per kernel call of `run_graph`. Cycles are charged to the call in flight "
           "(see `docs/inference_stack_benchmarks.md` for the rule and its boundary effects). "
           "Accuracy is the atalla-sim result against the BF16 PyTorch graph, tolerance atol/rtol as in "
           "atalla-inference `verify_model.py`.", ""]
    for s in runs:
        st = s["inference_stack"]
        non = st["attribution"]["cycle_accurate_non_layer"]
        md += [f"### {label(s)} ({n(s['cycles'])} cycles)", ""]
        rows = []
        for r in s["layers"]:
            cs = r.get("cycle_shares") or {}
            u = r.get("unit_utilisation") or {}
            top = list((r.get("cycles_by_function") or {}).items())[:2]
            rows.append([r["call_index"], r["node"], r["abi_symbol"], "x".join(map(str, r["shape"] or [])),
                         n(r["cycles"]), pct(r["cycle_share"]), pct(cs.get("issue")),
                         pct(cs.get("frontend_icache_miss")), pct(cs.get("frontend_refill_after_flush")),
                         pct(cs.get("stall_register_hazard")), pct(u.get("systolic_array")),
                         n(r["ca_packets_issued"]), n(r["dyn_packets"]), n(r["retired_instructions"]),
                         n(r["flops"]), n(r["bytes_loaded"]), n(r["cos_sim"], "{:.6f}"),
                         n(r["max_abs_error"], "{:.4g}"), yn(r["passed"]),
                         yn(r["bit_exact_functional_vs_cycle"]),
                         ", ".join(f"`{k}` {pct(v / r['cycles'])}" for k, v in top) if r.get("cycles") else "n/a"])
        g, h = non.get("glue") or {}, non.get("halt_drain") or {}
        rows.append(["-", "(run_graph / main / boot glue)", "", "", n(g.get("cycles")),
                     pct((g.get("cycles") or 0) / s["cycles"])] + [""] * 15)
        rows.append(["-", "(halt drain)", "", "", n(h.get("cycles")),
                     pct((h.get("cycles") or 0) / s["cycles"])] + [""] * 15)
        md += table(["#", "Node", "Kernel", "Out shape", "Cycles", "Share", "Issue", "icache miss", "Refill",
                     "Hazard stall", "Array busy", "Pkts issued (atalla-sim)", "Dyn pkts (fsim)", "Retired (fsim)",
                     "FLOPs (fsim)", "SDMA bytes loaded (fsim)", "Cosine", "Max abs", "Within tol",
                     "fsim == atalla-sim", "Top functions"], rows)
        if st.get("inference"):
            for backend, inf in st["inference"].items():
                md += ["", f"`inference.json` ({backend}): class `{inf.get('class')}`, confidence "
                           f"{inf.get('confidence'):.4f}, logits {inf.get('logits')}, "
                           f"packets {n(inf.get('packets'))}, cycles {n(inf.get('cycles'))}."]
        md += [""]

    if legacy is not None:
        L = json.loads((legacy / "summary.json").read_text())
        match = [s for s in runs if s["model"] == L["model"] and s.get("scale") == L.get("scale")]
        if match:
            S = match[0]
            lp, sp = L["provenance"], S["provenance"]
            md += [f"## Legacy per-node atalla-models vs atalla-inference ELF: {L['model']} @ scale {L['scale']}", "",
                   f"Legacy: `{legacy.name}` (atalla-models `{lp['atalla_models_sha'][:10]}`, compiler "
                   f"`{lp['compiler_sha'][:10]}`, functional sim `{lp['functional_sim_sha'][:10]}`; one standalone "
                   f"program per FX node, host Python between nodes). ELF: `{S['run_id']}` (compiler "
                   f"`{sp['compiler_sha'][:10]}`, functional sim `{sp['functional_sim_sha'][:10]}`, one linked program). "
                   "Same model class, seed 42, same node names. Why the columns differ is explained in "
                   "`docs/inference_stack_benchmarks.md`, section 7.", ""]

            def ratio(a, b):
                return "n/a" if not a or b is None else f"{b / a:.2f}x"

            rows = []
            for name, key in (("Final cosine vs PyTorch", "final_cosine"), ("Max abs error, final output", "max_abs_error"),
                              ("Static packets", "sched_packets"), ("Static slot fill", "static_fill"),
                              ("Dynamic packets", "dyn_packets"), ("Retired instructions", "retired_instructions"),
                              ("Dynamic slot fill", "dynamic_fill"), ("SDMA bytes loaded", "bytes_loaded"),
                              ("SDMA bytes written", "bytes_written"), ("FLOPs", "flops"),
                              ("FLOPs matmul", "flops_matmul"), ("FLOPs vector", "flops_vector"),
                              ("FLOPs scalar", "flops_scalar"), ("Arithmetic intensity (FLOP/B)", "arithmetic_intensity"),
                              ("Retired: branch_control", "dyn_retired_branch_control"),
                              ("Retired: sdma", "dyn_retired_sdma"), ("Retired: scalar_mem", "dyn_retired_scalar_mem"),
                              ("Retired: scalar_alu", "dyn_retired_scalar_alu"),
                              ("Retired: vector_mem", "dyn_retired_vector_mem"),
                              ("Retired: vector_alu", "dyn_retired_vector_alu"),
                              ("Retired: gemm_systolic", "dyn_retired_gemm_systolic"),
                              ("Retired: move_convert", "dyn_retired_move_convert"),
                              ("Layers run on the simulator", "emulated_layer_count"),
                              ("Passthrough nodes (host PyTorch)", "coverage_passthrough"),
                              ("Cycles", "cycles")):
                a, b = L.get(key), S.get(key)
                def f(v):
                    if v is None:
                        return "n/a"
                    if isinstance(v, float) and not v.is_integer():
                        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.6g}"
                    return f"{int(v):,}"

                no_ratio = ("final_cosine", "emulated_layer_count", "coverage_passthrough")
                rows.append([name, f(a), f(b),
                             ratio(a, b) if isinstance(a, (int, float)) and isinstance(b, (int, float))
                             and key not in no_ratio else ""])
            rows.insert(5, ["Dynamic packets excluding all-NOP packets", "not recorded",
                            n(S.get("dyn_packets_non_nop")), ""])
            md += table(["Metric (functional sim unless noted)", "Legacy per-node (atalla-models)",
                         "atalla-inference ELF", "ELF / legacy"], rows)
            md += ["", "Per layer (matched by FX node name):", ""]
            by = {r["node"]: r for r in S["layers"]}
            rows = []
            for r in L["layers"]:
                e = by.pop(r["node"], {})
                rows.append([r["node"], r["op"], n(r.get("dyn_packets")), n(e.get("dyn_packets")),
                             n(e.get("dyn_packets_non_nop")), ratio(r.get("dyn_packets"), e.get("dyn_packets_non_nop")),
                             n(r.get("retired_instructions")), n(e.get("retired_instructions")),
                             ratio(r.get("retired_instructions"), e.get("retired_instructions")),
                             n(r.get("bytes_loaded")), n(e.get("bytes_loaded")),
                             n(r.get("flops"), "{:,.0f}"), n(e.get("flops")), n(e.get("cycles"))])
            for node, e in by.items():
                rows.append([node, e["op"], "passthrough (host)", n(e.get("dyn_packets")),
                             n(e.get("dyn_packets_non_nop")), "", "n/a", n(e.get("retired_instructions")), "",
                             "n/a", n(e.get("bytes_loaded")), "n/a", n(e.get("flops")), n(e.get("cycles"))])
            md += table(["Node", "Op", "Legacy dyn pkts", "ELF dyn pkts", "ELF non-NOP pkts", "non-NOP / legacy",
                         "Legacy retired", "ELF retired", "ELF / legacy", "Legacy bytes loaded", "ELF bytes loaded",
                         "Legacy FLOPs (analytic)", "ELF FLOPs (counted)", "ELF cycles (atalla-sim)"], rows)
            md += [""]

    md += ["## Runs", ""]
    for s in runs:
        cfgp = baselines / s["run_id"] / "config.json"
        c = json.loads(cfgp.read_text()) if cfgp.is_file() else {}
        md += [f"- `{s['run_id']}`: `{c.get('harness_command')}` (rc={c.get('returncode')}, "
               f"{c.get('elapsed_s')} s wall; atalla-sim {s['inference_stack']['cycle_accurate']['elapsed_s']} s, "
               f"functional {s['inference_stack']['functional']['elapsed_s']} s)"]
        for note in s.get("notes") or []:
            md += [f"  - note: {note}"]
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baselines", type=Path, required=True)
    p.add_argument("--legacy-run", type=Path, default=None)
    p.add_argument("--rtl-repo", type=Path, default=None)
    p.add_argument("--rtl-rev", default="40b7fcd9")
    p.add_argument("--readme", type=Path, default=None)
    a = p.parse_args(argv)
    text = build(a.baselines, a.legacy_run, a.rtl_repo, a.rtl_rev)
    out = a.readme or a.baselines / "README.md"
    out.write_text(text)
    print(f"wrote {out} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
