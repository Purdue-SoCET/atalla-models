#!/usr/bin/env python
"""Build one atalla-inference ELF, run it on both simulators, dump raw artifacts.

This script runs in a Python that has the inference stack's dependencies
(torch, numpy; pillow for anything that imports atalla-inference's
``inference.py``). ``run_inference_benchmark.py`` launches it as a subprocess;
it can also be run by hand. It imports the other teams' code unmodified:

    atalla-inference   build_model.build / verify_model.verify (cycle-accurate,
                       writes numerical_report.json) / inference.run_functional_elf
                       (the four-scratchpad functional path) / inference.infer
                       (trained checkpoint + image, writes inference.json)
    atalla-sim         scheduler.elf.load_elf, atalla.atalla_platform
    functional sim     src.functional_sim via atalla-inference's functional_fourpad

and adds read-only observers so the numbers can be attributed per layer:

* cycle-accurate: ``build_atalla_platform`` is wrapped to pass ``profile=True``
  (atalla-sim's own PerfMonitor + per-packet Profiler) and to attach a
  ``LayerObserver`` that charges every cycle to the kernel call in flight.
* functional: ``Memory.read_instr`` is wrapped to see each fetched packet
  address, and the ``ExecuteUnit``'s PerfMetrics are snapshotted at call
  boundaries.

A "layer" is one kernel call of ``run_graph`` in ``graph_schedule.c``: it
starts when the first packet outside ``run_graph``/``main`` is issued after a
packet inside them, and ends when control is back in ``run_graph``. The
sequence of entered functions is checked against the calls parsed from
``graph_schedule.c``; on any mismatch the attribution is marked invalid.
Packets of ``run_graph`` / ``main`` / the boot stub are reported as "glue".

Nothing here changes simulator state; ``sb_runner_meta.json`` records the
cycle and packet counts so they can be compared with un-instrumented runs.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform as _platform
import shutil
import sys
import time
import traceback
from bisect import bisect_right
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sb_ingest  # noqa: E402  (pure stdlib)

GLUE_FUNCS = ("run_graph", "main")
BOOT = "(boot stub)"
GLUE, HALT = "glue", "halt_drain"


# --------------------------------------------------------------------------- #
# layer tracking shared by both simulators
# --------------------------------------------------------------------------- #
class FuncTable:
    def __init__(self, program):
        funcs = sorted((s.addr, s.name) for s in program.symbols if s.kind == "function")
        self.addrs = [a for a, _ in funcs]
        self.names = [n for _, n in funcs]
        self.code = list(program.code)
        self._cache: dict[int, str] = {}

    def __call__(self, pc: int) -> str:
        name = self._cache.get(pc)
        if name is None:
            i = bisect_right(self.addrs, pc) - 1
            inside = any(lo <= pc < hi for lo, hi in self.code)
            name = self.names[i] if (i >= 0 and inside) else BOOT
            self._cache[pc] = name
        return name


class LayerTracker:
    """State machine over the stream of executed packet addresses."""

    def __init__(self, func_of, snapshot):
        self.func_of = func_of
        self.snapshot = snapshot            # () -> dict of cumulative counters
        self.cur = GLUE                     # GLUE or a layer index
        self.n = -1
        self.entered: list[str] = []
        self.segments: list[tuple] = [(GLUE, snapshot())]

    def on_packet(self, pc: int) -> str:
        f = self.func_of(pc)
        glue = f in GLUE_FUNCS or f == BOOT
        if self.cur == GLUE:
            if not glue:
                self.n += 1
                self.cur = self.n
                self.entered.append(f)
                self.segments.append((self.cur, self.snapshot()))
        elif glue:
            self.cur = GLUE
            self.segments.append((GLUE, self.snapshot()))
        return f

    def deltas(self) -> dict:
        """Counter deltas per segment key (GLUE segments are summed)."""
        segs = self.segments + [(None, self.snapshot())]
        out: dict = {}
        for (key, a), (_, b) in zip(segs, segs[1:]):
            d = out.setdefault(key, Counter())
            for k, v in b.items():
                if isinstance(v, dict):
                    sub = d.setdefault(k, Counter()) if not isinstance(d.get(k), Counter) else d[k]
                    if not isinstance(d.get(k), Counter):
                        d[k] = sub
                    for kk, vv in v.items():
                        sub[kk] += vv - a.get(k, {}).get(kk, 0)
                elif isinstance(v, (int, float)):
                    d[k] += v - a.get(k, 0)
        return out


def _plain(d):
    if isinstance(d, (Counter, dict)):
        return {str(k): _plain(v) for k, v in d.items()}
    return d


def check_sequence(entered, calls):
    want = [c["abi_symbol"] for c in calls]
    if entered == want:
        return True, None
    return False, "entered %d functions %s; graph_schedule.c has %d calls %s" % (
        len(entered), entered[:40], len(want), want[:40])


# --------------------------------------------------------------------------- #
# cycle-accurate instrumentation
# --------------------------------------------------------------------------- #
class CycleCapture:
    """Wraps atalla.atalla_platform.build_atalla_platform."""

    def __init__(self):
        self.platform = None
        self.kwargs = None
        self.tracker = None
        self.cycles = {}      # key -> Counter(bucket)
        self.busy = {}        # key -> Counter(unit)
        self.funcs = {}       # key -> Counter(function)
        self.program = None

    def install(self):
        import atalla.atalla_platform as ap
        from atalla.sysarr_tpu_system import PHASE_HARNESS
        from base.clocked_object import Clocked
        original = ap.build_atalla_platform
        cap = self
        cap.original = original

        class LayerObserver(Clocked):
            def __init__(self, plat):
                super().__init__()
                self.p = plat
                self._tick = -1

            def tick(self, time=None):
                cycle = self._consume_tick(time, attr_name="_tick")
                if cycle is None:
                    return
                bucket = self.p.perf.last_bucket
                if bucket is None:
                    return
                core = self.p.core
                if bucket.startswith("halt"):
                    key, fn = HALT, "(halt)"
                else:
                    # same packet choice as atalla/profile.py Profiler.tick
                    if bucket == "issue" and core.d2ex is not None:
                        pc = core.d2ex.pc
                    elif bucket.startswith("stall") and core.d1d2.valid:
                        pc = core.d1d2.pc
                    else:
                        pc = core.pc
                    key, fn = cap.tracker.cur, cap.func_of(pc)
                cap.cycles.setdefault(key, Counter())[bucket] += 1
                cap.funcs.setdefault(key, Counter())[fn] += 1
                b = cap.busy.setdefault(key, Counter())
                for u in cap.last_busy:
                    b[u] += 1

        def build(program, data=None, **kw):
            kw = dict(kw)
            cap.kwargs = {k: v for k, v in kw.items() if k not in ("init_sregs", "describe_pc")}
            kw["profile"] = True
            plat = original(program, data, **kw)
            cap.platform = plat
            cap.func_of = FuncTable(cap.program)
            cap.last_busy = []
            perf, core = plat.perf, plat.core

            def snapshot():
                vs = core.vector
                snap = dict(mix=dict(perf.mix), packets=perf.packets,
                            slots_filled=perf.slots_filled, flushes=core.flushes,
                            icache_fills=core.icache.fills,
                            icache_wait_cycles=core.icache.iwait_cycles,
                            mac_ops=plat.sa.metrics.get("mac_ops", 0),
                            lane_ops=vs.stats["lane_ops"] if vs else 0)
                dram = 0
                if plat.axi is None:
                    for port in (plat.ports or {}).values():
                        dram += port.stats["read_bytes"] + port.stats["write_bytes"]
                    for b in plat.backends:
                        dram += b.get_stats()["issued_bursts"] * b.dram_burst_bytes
                else:
                    bb = plat.axi.params.beat_bytes
                    for port in plat.axi.ports:
                        dram += (port.stats["read_beats"] + port.stats["write_beats"]) * bb
                snap["dram_bytes"] = dram
                return snap

            cap.tracker = LayerTracker(cap.func_of, snapshot)
            count_packet, busy_units = perf._count_packet, perf._busy_units

            def counted(pkt):
                # called by PerfMonitor once per issued packet, before it is tallied
                cap.tracker.on_packet(core.d2ex.pc)
                return count_packet(pkt)

            def busy(core_, cycle):
                cap.last_busy = busy_units(core_, cycle)
                return cap.last_busy

            perf._count_packet, perf._busy_units = counted, busy
            plat.root.add_child(LayerObserver(plat), phase=PHASE_HARNESS)
            return plat

        ap.build_atalla_platform = build

    def attribution(self, calls) -> dict:
        ok, reason = check_sequence(self.tracker.entered, calls)
        deltas = self.tracker.deltas()
        total = sum(sum(c.values()) for c in self.cycles.values())
        if total != self.platform.perf.cycles:
            ok, reason = False, "observer saw %d cycles, PerfMonitor %d" % (
                total, self.platform.perf.cycles)

        def seg(key):
            d = deltas.get(key, {})
            return {"cycles": sum(self.cycles.get(key, {}).values()),
                    "buckets": _plain(dict(self.cycles.get(key, Counter()).most_common())),
                    "busy": _plain(dict(self.busy.get(key, Counter()).most_common())),
                    "functions": _plain(dict(self.funcs.get(key, Counter()).most_common())),
                    "mix": {k: v for k, v in _plain(d.get("mix", {})).items() if v},
                    "packets": d.get("packets", 0), "slots_filled": d.get("slots_filled", 0),
                    "flushes": d.get("flushes", 0), "icache_fills": d.get("icache_fills", 0),
                    "icache_wait_cycles": d.get("icache_wait_cycles", 0),
                    "mac_ops": d.get("mac_ops", 0), "lane_ops": d.get("lane_ops", 0),
                    "dram_bytes": d.get("dram_bytes", 0)}

        layers = []
        for i, name in enumerate(self.tracker.entered):
            row = seg(i)
            row.update(index=i, entered_function=name)
            layers.append(row)
        halt = {"cycles": sum(self.cycles.get(HALT, {}).values()),
                "buckets": _plain(self.cycles.get(HALT, {})),
                "busy": _plain(self.busy.get(HALT, {}))}
        return {"valid": ok, "reason": reason, "entered": self.tracker.entered,
                "layers": layers, "glue": seg(GLUE), "halt_drain": halt,
                "total_cycles": total}

    def sim_config(self, sim_root: Path) -> dict:
        from atalla import config as sim_config, version as sim_version
        from scheduler import icache
        plat = self.platform
        sig = inspect.signature(self.original)
        defaults = {k: p.default for k, p in sig.parameters.items()
                    if p.default is not inspect.Parameter.empty
                    and isinstance(p.default, (int, float, str, bool, type(None)))}
        used = dict(defaults)
        used.update({k: v for k, v in (self.kwargs or {}).items()
                     if isinstance(v, (int, float, str, bool, type(None)))})
        dc = plat.core.dcache
        dcfg = getattr(dc, "config", None) or getattr(dc, "cfg", None)
        cfg = {
            "atalla_sim_version": sim_version.package_version(),
            "isa_fingerprint": sim_version.isa_fingerprint(),
            "platform_builder": "atalla.atalla_platform.build_atalla_platform",
            "platform_kwargs_passed_by_atalla_inference": {
                k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v))
                for k, v in (self.kwargs or {}).items()},
            "platform_kwargs_effective": used,
            "icache": {"lines": icache.LINES, "line_bytes": icache.LINE_BYTES,
                       "size_bytes": icache.LINES * icache.LINE_BYTES,
                       "mapping": "direct-mapped", "starts": "warm" if used.get("warm_icache") else "cold"},
            "dcache": {k: getattr(dcfg, k) for k in
                       ("size_bytes", "ways", "line_bytes", "mshrs") if dcfg is not None and hasattr(dcfg, k)},
            "dram_model": ("ramulator" if plat.dram_channel is not None and plat.axi is not None
                           and type(plat.dram_channel).__name__ == "RamulatorDRAM"
                           else "fixed latency, %s cycles" % used.get("dram_latency")),
            "dram_burst_bytes": plat.backends[0].dram_burst_bytes if plat.backends else None,
            "axi_bus": plat.axi is not None,
            "systolic_array": used.get("systolic_array"),
            "systolic_array_size": plat.sa.size,
            "lane_count": used.get("lane_count"),
            "vector_len": plat.vc.vector_len,
            "scratchpads": len(plat.backends),
            "default_config_file": sim_config.DEFAULT,
            "default_config": sim_config.defaults(),
            "native_extension": "not built (pure Python models)"
            if not list((sim_root / "src" / "native").glob("*.so")) else "built",
        }
        return cfg


# --------------------------------------------------------------------------- #
# functional instrumentation
# --------------------------------------------------------------------------- #
class FunctionalCapture:
    def __init__(self):
        self.tracker = None
        self.eu = None
        self.program = None
        self.funcs = {}

    def install(self, functional_root: Path):
        sys.path.insert(0, str(functional_root))
        from src.misc import memory as fmem
        from src.components import execute as fexec
        cap = self
        read_instr = fmem.Memory.read_instr
        eu_init = fexec.ExecuteUnit.__init__

        def init(self, *a, **kw):
            eu_init(self, *a, **kw)
            cap.eu = self

        def patched(self, addr):
            if getattr(self, "executing", False):
                if cap.tracker is None:
                    cap.func_of = FuncTable(cap.program)
                    cap.tracker = LayerTracker(
                        cap.func_of, lambda: {k: v for k, v in cap.eu.perf_metrics.metrics.items()
                                              if isinstance(v, (int, float))})
                fn = cap.tracker.on_packet(addr)
                cap.funcs.setdefault(cap.tracker.cur, Counter())[fn] += 1
            return read_instr(self, addr)

        fexec.ExecuteUnit.__init__ = init
        fmem.Memory.read_instr = patched

    def reset(self, program):
        self.tracker, self.eu, self.program, self.funcs = None, None, program, {}

    def attribution(self, calls) -> dict:
        ok, reason = check_sequence(self.tracker.entered, calls)
        deltas = self.tracker.deltas()
        keep = lambda d: {k: (int(v) if float(v).is_integer() else v)  # noqa: E731
                          for k, v in d.items() if not k.startswith(("packets_static", "packet_slots_total",
                                                                     "packet_slots_filled", "arithmetic", "packet_slot_util"))}
        layers = [{"index": i, "entered_function": name,
                   "perf_delta": keep(deltas.get(i, {})),
                   "functions": _plain(dict(self.funcs.get(i, Counter()).most_common()))}
                  for i, name in enumerate(self.tracker.entered)]
        return {"valid": ok, "reason": reason, "entered": self.tracker.entered, "layers": layers,
                "glue": {"perf_delta": keep(deltas.get(GLUE, {})),
                         "functions": _plain(self.funcs.get(GLUE, {}))}}


# --------------------------------------------------------------------------- #
# per-layer accuracy (same procedure as atalla-inference verify_model.verify)
# --------------------------------------------------------------------------- #
def expected_values(graph, x) -> dict:
    """PyTorch bfloat16 output of every node of the traced graph, as float32 arrays."""
    import torch
    expected = {}

    class Capture(torch.fx.Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            if isinstance(value, torch.Tensor):
                expected[node.name] = value.detach().float().numpy()
            return value

    with torch.no_grad():
        Capture(graph).run(x.bfloat16())
    return expected


def checked_bindings(graph, out_dir: Path):
    """(binding, tensor_manifest entry) of every node whose DRAM output is compared:
    the kernel_manifest bindings that are not folded into a consumer and are stored
    in the tile layout. Needs only the build directory, no simulator."""
    from scripts.generate_schedule import _detect_scaled_args
    folded = _detect_scaled_args(graph)
    tensors = json.loads((out_dir / "tensor_manifest.json").read_text())
    manifest = json.loads((out_dir / "kernel_manifest.json").read_text())
    nodes = {n.name: n for n in graph.graph.nodes}
    for binding in manifest["bindings"]:
        name = binding["node"]
        if nodes[name] in folded:
            continue
        info = tensors[name]
        if info["storage_layout"] != 0:
            continue
        yield binding, info


def compare_layers(graph, x, out_dir: Path, memory, atol, rtol, read_tensor):
    import numpy as np
    from validation_metrics import compare_cosine_max_mean
    checked = list(checked_bindings(graph, out_dir))
    expected = expected_values(graph, x)
    results, actuals = [], {}
    for binding, info in checked:
        name = binding["node"]
        actual = read_tensor(memory, info)
        reference = expected[name]
        cosine, max_error, mean_error = compare_cosine_max_mean(actual, reference)
        a, r = actual.ravel().astype(np.float64), reference.ravel().astype(np.float64)
        rn, rm = float(np.linalg.norm(r)), float(np.max(np.abs(r)))
        results.append(dict(
            node=name, operation=binding["operation"],
            passed=bool(np.allclose(actual, reference, atol=atol, rtol=rtol, equal_nan=True)),
            cosine_similarity=cosine, max_abs=max_error, mean_abs=mean_error,
            rel_l2=float(np.linalg.norm(a - r) / rn) if rn > 0 else None,
            rel_max=float(np.max(np.abs(a - r)) / rm) if rm > 0 else None,
            elems=int(actual.size), finite=bool(np.isfinite(actual).all())))
        actuals[name] = actual
    return results, actuals


# --------------------------------------------------------------------------- #
# tensor files (--dump-tensors): format "atalla-tensors/1", see bench/harness/tensors.py
# --------------------------------------------------------------------------- #
TENSOR_FORMAT = "atalla-tensors/1"
TILE, TILE_BYTES = 32, 2048          # one 32x32 tile of bf16 halfwords


def bf16_bits(array) -> list:
    """bf16 bit patterns (the top 16 bits of each float32) in logical C order."""
    import numpy as np
    return (np.ascontiguousarray(array, dtype=np.float32).view(np.uint32) >> 16).ravel().tolist()


def tile_region_bytes(shape) -> int:
    """DRAM bytes a tensor occupies in atalla-inference's tile layout (verify_model.read_tensor)."""
    logical = tuple(int(v) for v in shape)
    full = (1, logical[0]) if len(logical) == 1 else logical
    height, width = full[-2:]
    planes = 1
    for v in full[:-2]:
        planes *= v
    return planes * -(-height // TILE) * -(-width // TILE) * TILE_BYTES


def read_dram_halfwords(memory, address: int, nbytes: int) -> list:
    """Raw little-endian halfwords of DRAM [address, address + nbytes), in storage order
    (same two memory interfaces as atalla-inference verify_model.read_tensor)."""
    import numpy as np
    if hasattr(memory, "dram"):
        raw = memory.dram.read(address, nbytes)
    else:
        raw = b"".join(int(memory.read_data(a)).to_bytes(4, "little")
                       for a in range(address, address + nbytes, 4))
    return np.frombuffer(bytes(raw[:nbytes]), dtype="<u2").tolist()


def tensor_file(program_sha256, source: str, tensors: list) -> dict:
    return {"format": TENSOR_FORMAT, "program_sha256": program_sha256, "layout": "tile32-bf16",
            "source": source, "output": tensors[-1]["node"] if tensors else None, "tensors": tensors}


def reference_tensors(graph, x, out_dir: Path) -> list:
    """Expected PyTorch bf16 value, DRAM address and shape of every checked node.
    Needs the build directory (tensor_manifest.json, kernel_manifest.json) only."""
    checked = list(checked_bindings(graph, out_dir))
    expected = expected_values(graph, x)
    return [{"node": b["node"], "operation": b["operation"], "address": int(info["address"]),
             "shape": [int(v) for v in info["shape"]], "bf16": bf16_bits(expected[b["node"]])}
            for b, info in checked]


def actual_tensors(graph, out_dir: Path, memory, actuals: dict) -> list:
    """What a simulator left in DRAM for every checked node: logical bf16 values and
    the raw halfwords of the tensor's DRAM region (``dram_bf16``, layout independent)."""
    out = []
    for b, info in checked_bindings(graph, out_dir):
        if b["node"] not in actuals:
            continue
        out.append({"node": b["node"], "operation": b["operation"], "address": int(info["address"]),
                    "shape": [int(v) for v in info["shape"]], "bf16": bf16_bits(actuals[b["node"]]),
                    "dram_bf16": read_dram_halfwords(memory, int(info["address"]),
                                                     tile_region_bytes(info["shape"]))})
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")


def profile_rollup(plat, func_of, top=40) -> dict:
    rows = plat.profile.report()
    by = {}
    for r in rows:
        name = "(halt drain)" if r["pc"] < 0 else func_of(r["pc"])
        d = by.setdefault(name, {"function": name, "cycles": 0, "issued": 0, "packets": 0,
                                 "waits": Counter()})
        d["cycles"] += r["cycles"]
        d["issued"] += r["issued"]
        d["packets"] += 1
        d["waits"].update(r["waits"])
    total = sum(d["cycles"] for d in by.values()) or 1
    out = sorted(by.values(), key=lambda d: -d["cycles"])
    for d in out:
        d["share"] = d["cycles"] / total
        d["waits"] = dict(d["waits"].most_common())
    return {"total_cycles": total, "static_packets_executed": len(rows), "by_function": out,
            "top_packets": [dict(r, function=func_of(r["pc"]) if r["pc"] >= 0 else "(halt drain)")
                            for r in rows[:top]]}


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--inference-root", type=Path, required=True)
    ap_.add_argument("--sim-root", type=Path, required=True)
    ap_.add_argument("--functional-root", type=Path, required=True)
    ap_.add_argument("--model", default=None,
                     help="a name from the atalla-inference checkout's MODEL_NAMES (checked after import)")
    ap_.add_argument("--weights", type=Path, default=None, help="trained checkpoint (uses inference.py)")
    ap_.add_argument("--image", type=Path, default=None)
    ap_.add_argument("--scale", type=float, default=0.01)
    ap_.add_argument("--seed", type=int, default=42)
    ap_.add_argument("--atol", type=float, default=0.01)
    ap_.add_argument("--rtol", type=float, default=0.03)
    ap_.add_argument("--limit", type=int, default=20_000_000)
    ap_.add_argument("--backends", default="cycle-accurate,functional",
                     help="comma list of cycle-accurate, functional; or `none` to build only")
    ap_.add_argument("--dump-tensors", action="store_true",
                     help="write raw/sb_reference_tensors.json (PyTorch bf16 expected values with DRAM "
                          "address and shape) and raw/sb_tensors.<backend>.json (what each simulator "
                          "left in DRAM), format atalla-tensors/1")
    ap_.add_argument("--work-dir", type=Path, required=True, help="build directory (ELF, objects, sim dumps)")
    ap_.add_argument("--raw-dir", type=Path, required=True, help="small artifacts to ingest")
    a = ap_.parse_args(argv)
    if (a.model is None) == (a.weights is None):
        ap_.error("give exactly one of --model or --weights")
    if a.weights is not None and a.image is None:
        ap_.error("--weights needs --image")
    backends = [b for b in a.backends.split(",") if b]
    if backends == ["none"]:
        backends = []
    unknown = [b for b in backends if b not in ("cycle-accurate", "functional")]
    if unknown:
        ap_.error("unknown backend(s) %s: choose from cycle-accurate, functional, or `none` alone"
                  % ", ".join(unknown))
    if not backends and a.model is None:
        ap_.error("--backends none (build only) needs --model")
    inf_root, sim_root, fn_root = (p.resolve() for p in (a.inference_root, a.sim_root, a.functional_root))
    work, raw = a.work_dir.resolve(), a.raw_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(sim_root / "src"))
    sys.path.insert(0, str(inf_root))
    import numpy as np
    import torch
    import build_model          # atalla-inference; puts its compiler + atalla-graph on sys.path
    import verify_model
    import ppci
    from scheduler.elf import load_elf
    if a.model is not None and a.model not in build_model.MODEL_NAMES:
        print("unknown model %r: this atalla-inference checkout lists %s"
              % (a.model, ", ".join(build_model.MODEL_NAMES)), file=sys.stderr)
        return 2

    meta: dict = {
        "versions": {"python": _platform.python_version(), "python_exe": sys.executable,
                     "torch": torch.__version__, "numpy": np.__version__},
        "ppci_file": ppci.__file__,
        "compiler_opt_level": inspect.signature(build_model.compile_c).parameters["opt_level"].default,
        "compiler_policy": "atalla-inference compile_kernels.py: ppci api atalla_c_to_ir -> optimize(level) -> "
                           "ir_to_object(packetize=True); callee-save x9,x11,x18-x27; CFG CleanPass omitted for "
                           "conv_2d_nchw_fchw.c, pooling_nchw_max.c, layout.c, graph_tiles.c",
        "argv": sys.argv[1:], "timings": {}, "notes": [], "errors": [],
        "atol": a.atol, "rtol": a.rtol, "limit": a.limit, "backends": backends,
    }
    ccap, fcap = CycleCapture(), FunctionalCapture()
    ccap.install()
    reports: dict = {}
    memories: dict = {}

    def finish_build(out_dir: Path):
        elf = out_dir / "output.elf"
        program = load_elf(elf)
        calls = sb_ingest.parse_schedule_calls((out_dir / "graph_schedule.c").read_text())
        return elf, program, calls

    # ------------------------------------------------------------------ model
    if a.model is not None:
        out_dir = work / "build"
        t0 = time.monotonic()
        elf = build_model.build(a.model, out_dir, a.seed, a.scale)
        meta["timings"]["build_s"] = round(time.monotonic() - t0, 3)
        elf, program, calls = finish_build(out_dir)
        ccap.program = program
        meta.update(elf_sha256=sha256(elf), elf_bytes=elf.stat().st_size)
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        model, x = build_model.load_model(a.model, a.scale)
        graph = build_model.build_graph(model, x)
        meta["model_class"] = type(model).__name__
        meta["input_shape"] = list(x.shape)

        if "cycle-accurate" in backends:
            t0 = time.monotonic()
            try:
                # atalla-inference's own verifier: rebuilds the ELF into out_dir (same
                # inputs, checked below), runs atalla-sim, writes numerical_report.json
                up = verify_model.verify(a.model, out_dir, sim_root, a.seed, a.scale, a.limit,
                                         a.atol, a.rtol, "cycle-accurate", fn_root)
                reports["upstream"] = up
                if sha256(elf) != meta["elf_sha256"]:
                    meta["errors"].append("ELF changed between build_model.build and verify_model.verify")
                memories["cycle-accurate"] = ccap.platform
            except Exception:  # noqa: BLE001
                meta["errors"].append("cycle-accurate: " + traceback.format_exc())
            meta["timings"]["cycle_accurate_s"] = round(time.monotonic() - t0, 3)

        if "functional" in backends:
            t0 = time.monotonic()
            try:
                import inference        # atalla-inference (imports train.py -> needs pillow)
                fcap.install(fn_root)
                fcap.reset(program)
                memory, packets = inference.run_functional_elf(elf, out_dir, a.limit, sim_root, fn_root)
                memories["functional"] = memory
                meta["functional_packets"] = packets
            except Exception:  # noqa: BLE001
                meta["errors"].append("functional: " + traceback.format_exc())
            meta["timings"]["functional_s"] = round(time.monotonic() - t0, 3)
        build_dirs = {b: out_dir for b in memories}
        read_tensor = verify_model.read_tensor

    # ------------------------------------------------------------ checkpoint
    else:
        import inference
        from train import CUSTOM_PREPROCESSING, load_image
        fcap.install(fn_root)
        captured = {}
        run_fn, run_ca = inference.run_functional_elf, inference.run_cycle_elf

        def wrap_fn(elf_, out_dir_, *rest):
            program_ = load_elf(elf_)
            fcap.reset(program_)
            memory_, n = run_fn(elf_, out_dir_, *rest)
            captured["functional"] = memory_
            return memory_, n

        def wrap_ca(elf_, *rest):
            ccap.program = load_elf(elf_)
            plat_, n = run_ca(elf_, *rest)
            captured["cycle-accurate"] = plat_
            return plat_, n

        inference.run_functional_elf, inference.run_cycle_elf = wrap_fn, wrap_ca
        build_dirs, results = {}, {}
        for backend in backends:
            t0 = time.monotonic()
            try:
                res = inference.infer(a.weights.resolve(), a.image.resolve(), work / ("build-" + backend),
                                      a.limit, sim_root, fn_root, backend)
                results[backend] = res
                build_dirs[backend] = Path(res["elf"]).parent
                memories[backend] = captured[backend]
                shutil.copyfile(build_dirs[backend] / "inference.json", raw / f"inference.{backend}.json")
            except BaseException:  # noqa: BLE001  (inference.py turns errors into SystemExit in main only)
                meta["errors"].append(backend + ": " + traceback.format_exc())
            key = "cycle_accurate_s" if backend == "cycle-accurate" else "functional_s"
            meta["timings"][key] = round(time.monotonic() - t0, 3)
        if not build_dirs:
            dump(raw / "sb_runner_meta.json", meta)
            print("\n".join(meta["errors"]), file=sys.stderr)
            return 1
        shas = {b: sha256(d / "output.elf") for b, d in build_dirs.items()}
        if len(set(shas.values())) != 1:
            meta["errors"].append("the two backends built different ELFs: %s" % shas)
        out_dir = build_dirs.get("cycle-accurate") or next(iter(build_dirs.values()))
        elf, program, calls = finish_build(out_dir)
        meta.update(elf_sha256=sha256(elf), elf_bytes=elf.stat().st_size, elf_sha256_by_backend=shas)
        md: dict = {}
        model, classes, scale, preprocessing = inference.load_checkpoint(a.weights.resolve(), md)
        any_res = next(iter(results.values()))
        x = load_image(Path(any_res["prepared_image"]), CUSTOM_PREPROCESSING).unsqueeze(0)
        graph = build_model.build_graph(model, x)
        meta.update(model_class=type(model).__name__, input_shape=list(x.shape), checkpoint_scale=scale,
                    classes=classes, preprocessing=preprocessing)
        read_tensor = inference.read_tensor

    # ---------------------------------------------------- reports + raw files
    for name in ("kernel_manifest.json", "tensor_manifest.json", "numerical_report.json"):
        if (out_dir / name).is_file():
            shutil.copyfile(out_dir / name, raw / name)
    dump(raw / "sb_schedule_calls.json", calls)
    if a.dump_tensors:
        try:
            ref = reference_tensors(graph, x, out_dir)
            (raw / "sb_reference_tensors.json").write_text(json.dumps(tensor_file(
                meta.get("elf_sha256"), "PyTorch bfloat16 activations of the traced graph (torch.fx "
                "Interpreter), atalla-inference build %s seed %s" % (a.model or "checkpoint", a.seed), ref)) + "\n")
        except Exception:  # noqa: BLE001
            meta["errors"].append("reference tensors: " + traceback.format_exc())
    attribution = {"method": "kernel call in flight, from issued/fetched packet addresses; "
                             "see bench/inference/sb_stack_runner.py"}
    actual = {}
    for backend, memory in memories.items():
        try:
            res, actual[backend] = compare_layers(graph, x, build_dirs[backend], memory,
                                                  a.atol, a.rtol, read_tensor)
        except Exception:  # noqa: BLE001
            meta["errors"].append("compare " + backend + ": " + traceback.format_exc())
            continue
        reports[backend] = dict(backend=backend, atol=a.atol, rtol=a.rtol,
                                passed=bool(res) and all(r["passed"] for r in res), results=res,
                                elf_sha256=sha256(build_dirs[backend] / "output.elf"))
        if a.dump_tensors:
            try:
                (raw / f"sb_tensors.{backend}.json").write_text(json.dumps(tensor_file(
                    reports[backend]["elf_sha256"], "DRAM after the run on the %s simulator" % backend,
                    actual_tensors(graph, build_dirs[backend], memory, actual[backend]))) + "\n")
            except Exception:  # noqa: BLE001
                meta["errors"].append("tensor dump " + backend + ": " + traceback.format_exc())

    if "cycle-accurate" in memories:
        plat = memories["cycle-accurate"]
        rep = reports.get("cycle-accurate")
        if rep is not None:
            rep["cycles"] = plat.cycle
            up = reports.get("upstream")
            if up is not None:
                same = [(u["node"], u["passed"], u["cosine_similarity"], u["max_abs"], u["mean_abs"])
                        for u in up["results"]] == \
                       [(r["node"], r["passed"], r["cosine_similarity"], r["max_abs"], r["mean_abs"])
                        for r in rep["results"]]
                rep["matches_upstream_numerical_report"] = bool(same and up["cycles"] == plat.cycle)
            dump(raw / "sb_cycle_report.json", rep)
        perf = plat.perf.report()
        meta["atalla_sim_config"] = ccap.sim_config(sim_root)
        meta["cycles"] = plat.cycle
        meta["perf_monitor_cycles"] = perf["cycles"]
        dump(raw / "atalla_sim_perf.json", perf)
        dump(raw / "atalla_sim_profile.json", profile_rollup(plat, ccap.func_of))
        attribution["cycle_accurate"] = ccap.attribution(calls)
    if "functional" in memories:
        rep = reports.get("functional")
        fdir = build_dirs["functional"]
        if (fdir / "functional_perf.out").is_file():
            shutil.copyfile(fdir / "functional_perf.out", raw / "functional_perf.out")
        if rep is not None:
            rep["packets"] = getattr(memories["functional"], "packets", None)
            if "cycle-accurate" in actual and "functional" in actual:
                every = True
                for r in rep["results"]:
                    fa, ca = actual["functional"][r["node"]], actual["cycle-accurate"].get(r["node"])
                    same = ca is not None and fa.shape == ca.shape and \
                        bool(np.array_equal(fa.view(np.uint32), ca.view(np.uint32)))
                    r["bit_exact_vs_cycle_accurate"] = same
                    every = every and same
                rep["bit_exact_vs_cycle_accurate_all"] = every
            dump(raw / "sb_functional_report.json", rep)
        meta["functional_packets"] = getattr(memories["functional"], "packets", None)
        meta["functional_sim_config"] = {
            "runner": "atalla-inference inference.run_functional_elf",
            "scratchpads": 4, "slots_per_bank": 32,
            "adapter": "atalla-inference functional_fourpad.fourpad_run (load-time source patch of "
                       "src.functional_sim.run for SP2/SP3; the simulator checkout is not modified)"}
        attribution["functional"] = fcap.attribution(calls)
    dump(raw / "sb_layer_attribution.json", attribution)
    dump(raw / "sb_runner_meta.json", meta)

    for k in ("cycles", "functional_packets", "elf_sha256"):
        print(f"{k}: {meta.get(k)}")
    for b in ("cycle_accurate", "functional"):
        if b in attribution:
            print(f"layer attribution {b}: valid={attribution[b]['valid']} {attribution[b]['reason'] or ''}")
    for backend, rep in reports.items():
        if backend != "upstream":
            print(f"{backend}: {'PASS' if rep['passed'] else 'FAIL'} "
                  f"{sum(r['passed'] for r in rep['results'])}/{len(rep['results'])} layers")
    if meta["errors"]:
        print("\n".join(meta["errors"]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
