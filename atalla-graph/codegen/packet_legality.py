"""Packetizer choice and packet-legality audit for emitted ``.in`` images.

Single source of truth
----------------------
*Packing* is done by the compiler's packetizer
(``aihw-ppci-compiler/ppci/arch/atalla/packetizer.py``, reached through
``functional_sim/build_compiler.compile_packetized_asm``); *checking* is done by
the compiler's own CI checker (``aihw-ppci-compiler/ci/packet_legality.py``,
which decodes every packet row and applies the functional simulator's
``src/misc/packet_checker.py`` port model).  This module re-implements neither:
it selects the packetizer, calls the checker, and turns the checker's findings
into the per-rule counts the harness records.  A compiler pin bump therefore
carries rule changes automatically; ``rule_set()['fingerprint']`` changes with
them and ``tests/kernels/test_packet_legality.py`` trips until
``packet_rules_pin.json`` is refreshed (``python -m codegen.packet_legality
--write-pin``).

On top of the compiler's checker this module applies three *shared-unit* limits
(``RTL_SHARED_UNITS``) that the RTL has and the checker at a9f5d529 does not:
scalar ALU and control share execute unit EX1, ``mv.stm`` shares EX2 with the
divider, and all lane ops share two lane issue ports.  They reuse the checker's
own opcode -> unit tables, so they add no second opcode model; the upstream fix
is proposed in ``docs/proposals/compiler_packet_legality_rtl_shared_units.md``.

Rules, with RTL citations, are written down in ``docs/packet_legality.md``.

The top half of this file (choice, parsing, summarising, verdict) is pure
Python and imports neither the compiler nor the simulator, so CI can test it
without the ITaP submodules.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import types
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

# --------------------------------------------------------------------------- #
# Packetizer choice (pure)
# --------------------------------------------------------------------------- #
PACKETIZER_ENV = "ATALLA_PACKETIZER"
#: ``compiler``          the compiler's packetizer, rows exactly as it emits them
#:                       (latency-stall rows kept).  DEFAULT.
#: ``compiler-compact``  same packets with the all-NOP latency-stall rows removed
#:                       (the RTL scoreboard stalls on the dependency instead;
#:                       docs/packet_legality.md section 5).  Opt-in experiment.
#: ``legacy``            functional_sim ``schedule_program``.  Not RTL-legal.
PACKETIZERS = ("compiler", "compiler-compact", "legacy")
DEFAULT_PACKETIZER = "compiler"
#: Packetizers whose images must pass the legality audit (strict verdict).
LEGAL_PACKETIZERS = frozenset({"compiler", "compiler-compact"})

LEGALITY_SCHEMA = 1
MAX_EXAMPLES = 5

#: Issue resources the RTL shares between several of the compiler checker's
#: functional units (atalla ``FA26_integration_memory`` @ 40b7fcd9):
#:   rtl:EX1    scalar ALU *and* control (jal, jalr, branches) are one execute
#:              unit: ``xbar_4x5_exec_comb.sv:34-38`` routes scalar_type_enable
#:              0000/0001 to EX1 and ``:104-109`` keeps only the first slot.
#:   rtl:EX2    ``mv.stm`` (mask_reg_write) goes to EX2 with the divider and the
#:              BF16 conversions (``xbar_4x5_exec_comb.sv:39-42``).
#:   rtl:lanes  every vector op that is not GSAU, VLSU or a move takes one of
#:              ``LANE_ISSUE_W`` = 2 lane issue ports (``scheduler_core.sv:403-408``).
#: (rule key, checker functional units that share the resource, per-packet limit)
RTL_SHARED_UNITS = (
    ("rtl:EX1", ("ALU.S", "CONTROL"), 1),
    ("rtl:EX2", ("DIV.S", "WBSTOM"), 1),
    ("rtl:lanes", ("ALU.V", "MULT.V", "EXP.V", "SQRT.V", "SHIFT"), 2),
)


def packetizer_choice(env: Optional[dict] = None) -> str:
    """Packetizer selected by ``ATALLA_PACKETIZER`` (unset/empty = ``compiler``)."""
    v = (os.environ if env is None else env).get(PACKETIZER_ENV, "").strip().lower()
    if not v:
        return DEFAULT_PACKETIZER
    if v not in PACKETIZERS:
        raise ValueError(f"{PACKETIZER_ENV}={v!r}: expected one of {', '.join(PACKETIZERS)}")
    return v


# --------------------------------------------------------------------------- #
# Checker output -> rule keys (pure)
# --------------------------------------------------------------------------- #
# ci/packet_legality.py reports one string per violating row:
#   "<path>: packet 0x<addr>: <mnemonics>: <reason>[, <reason>...]"
# with reasons "<UNIT> slots <n> > <limit>", "<scalar|vector|mask> ports <n> > <limit>",
# "operation exclusion rule", or the whole tail "no resource model for <mnemonics>".
_VIOLATION_RE = re.compile(r"^(?P<path>.*): packet 0x(?P<addr>[0-9a-fA-F]+): (?P<body>.*)$")
_FU_RE = re.compile(r"^(?P<unit>\S+) slots (?P<n>\d+) > (?P<limit>\d+)$")
_PORT_RE = re.compile(r"^(?P<kind>scalar|vector|mask) ports (?P<n>\d+) > (?P<limit>\d+)$")
_UNMODELLED = "no resource model for "
_EXCLUSION = "operation exclusion rule"


def classify_violation(message: str) -> dict:
    """Split one checker message into address, mnemonics and rule keys.

    Rule keys: ``fu:<UNIT>`` (functional-unit slots), ``ports:<kind>``
    (register-file read ports), ``rtl:EX1`` / ``rtl:EX2`` / ``rtl:lanes`` (this
    module's shared-unit limits), ``exclusion``, ``unmodelled`` (an opcode with no
    resource model: fails closed), ``unparsed`` (the checker's message format
    changed; the pin-bump tripwire test fails on this).
    """
    m = _VIOLATION_RE.match(message)
    if not m:
        return {"address": None, "mnemonics": [], "rules": ["unparsed"], "message": message}
    body = m.group("body")
    out = {"address": int(m.group("addr"), 16), "message": f"packet 0x{m.group('addr')}: {body}"}
    if body.startswith(_UNMODELLED):
        out["mnemonics"] = [s.strip() for s in body[len(_UNMODELLED):].split(",")]
        out["rules"] = ["unmodelled"]
        return out
    mnems, sep, reasons = body.rpartition(": ")
    if not sep:
        return {**out, "mnemonics": [], "rules": ["unparsed"]}
    out["mnemonics"] = [s.strip() for s in mnems.split(",")]
    rules = []
    for reason in (r.strip() for r in reasons.split(",")):
        fu, port = _FU_RE.match(reason), _PORT_RE.match(reason)
        if fu:
            unit = fu.group("unit")
            rules.append(unit if unit.startswith("rtl:") else f"fu:{unit}")
        elif port:
            rules.append(f"ports:{port.group('kind')}")
        elif reason == _EXCLUSION:
            rules.append("exclusion")
        else:
            rules.append("unparsed")
    out["rules"] = rules
    return out


def summarize_violations(rows_checked: int, messages: Iterable[str]) -> dict:
    """Per-image legality record from the checker's ``(rows, messages)``."""
    per_rule: Counter = Counter()
    examples: List[str] = []
    n = 0
    for msg in messages:
        n += 1
        c = classify_violation(msg)
        for rule in sorted(set(c["rules"])):
            per_rule[rule] += 1
        if len(examples) < MAX_EXAMPLES:
            examples.append(c["message"])
    return {
        "rows_checked": int(rows_checked),
        "violating_rows": n,
        "per_rule": dict(sorted(per_rule.items())),
        "examples": examples,
    }


def merge_legality(records: Iterable[Optional[dict]], packetizer: str,
                   checker: Optional[dict] = None) -> dict:
    """Run-level ``packet_legality`` block from per-image records.

    ``rtl_legal`` is true only when every emulated image was audited, none has a
    violating row, and the packetizer is one of ``LEGAL_PACKETIZERS``.  ``legacy``
    is never stamped legal, also when a small image happens to pass the audit:
    it is not a packetizer the RTL toolchain uses and makes no such guarantee.
    """
    records = list(records)
    done = [r for r in records if r]
    per_rule: Counter = Counter()
    examples: List[str] = []
    for r in done:
        per_rule.update(r.get("per_rule") or {})
        for e in r.get("examples") or []:
            if len(examples) < MAX_EXAMPLES:
                examples.append(e)
    rows = sum(int(r.get("rows_checked", 0)) for r in done)
    bad = sum(int(r.get("violating_rows", 0)) for r in done)
    checked = bool(records) and len(done) == len(records)
    return {
        "schema": LEGALITY_SCHEMA,
        "packetizer": packetizer,
        "checked": checked,
        "images": len(records),
        "images_checked": len(done),
        "images_with_violations": sum(1 for r in done if r.get("violating_rows")),
        "rows_checked": rows,
        "violating_rows": bad,
        "per_rule": dict(sorted(per_rule.items())),
        "examples": examples,
        "rtl_legal": bool(checked and bad == 0 and packetizer in LEGAL_PACKETIZERS),
        "checker": checker,
    }


def legality_fail_reasons(block: Optional[dict]) -> List[str]:
    """Strict-verdict reasons for a run's ``packet_legality`` block.

    A run on a legal packetizer (the default) fails when any row violates a rule
    or when an image could not be audited.  ``legacy`` is an explicit opt-in to
    non-RTL-legal packets, so it adds no reason; it is stamped instead
    (``rtl_legal: false``).  No images at all (nothing ran on the emulator) is
    not a legality failure.
    """
    if not block or block.get("packetizer") not in LEGAL_PACKETIZERS:
        return []
    if not block.get("images"):
        return []
    reasons = []
    if block.get("violating_rows"):
        rules = ", ".join(f"{k} x{v}" for k, v in (block.get("per_rule") or {}).items())
        reasons.append(
            f"packet legality: {block['violating_rows']} of {block['rows_checked']} packet rows "
            f"violate the RTL packet rules (packetizer={block['packetizer']}; {rules})")
    if not block.get("checked"):
        reasons.append(
            f"packet legality: only {block.get('images_checked', 0)} of {block['images']} "
            "images were audited")
    return reasons


def gate_label(block: Optional[dict]) -> str:
    """What the PASS/FAIL line may say about packets for this run.

    Only a run on a legal packetizer is held to the packet rules, so only such a
    run may print ``legal packets`` next to its thresholds.  An explicit
    ``legacy`` run passes on accuracy alone and must not read as legal.
    """
    pk = (block or {}).get("packetizer")
    if pk in LEGAL_PACKETIZERS:
        return "legal packets"
    return f"packets NOT RTL-legal, {PACKETIZER_ENV}={pk} opt-in"


# --------------------------------------------------------------------------- #
# Toolchain-backed half: the compiler's checker and packetizer
# --------------------------------------------------------------------------- #
_HERE = Path(__file__).resolve()
_MODELS_ROOT = _HERE.parents[2]
PIN_FILE = _HERE.with_name("packet_rules_pin.json")


_ROOTS: Dict[str, Path] = {}


def configure(compiler=None, sim=None) -> None:
    """Pin the checkouts to use (``c_emitter`` passes the ones it resolved)."""
    if compiler and (Path(compiler) / "atalla_cc").exists():
        _ROOTS["compiler"] = Path(compiler).resolve()
    if sim and (Path(sim) / "build_compiler.py").exists():
        _ROOTS["sim"] = Path(sim).resolve()


def compiler_root() -> Path:
    if "compiler" in _ROOTS:
        return _ROOTS["compiler"]
    p = Path(os.environ.get("ATALLA_COMPILER_PATH", ""))
    if (p / "atalla_cc").exists():
        return p.resolve()
    for cand in (_MODELS_ROOT / "aihw-ppci-compiler", _MODELS_ROOT.parent / "aihw-ppci-compiler"):
        if (cand / "atalla_cc").exists():
            return cand.resolve()
    raise RuntimeError("aihw-ppci-compiler not found (set ATALLA_COMPILER_PATH)")


def sim_root() -> Path:
    if "sim" in _ROOTS:
        return _ROOTS["sim"]
    p = Path(os.environ.get("ATALLA_SIM_PATH", ""))
    if (p / "build_compiler.py").exists():
        return p.resolve()
    for cand in (_MODELS_ROOT / "functional_sim", _MODELS_ROOT.parent / "functional_sim"):
        if (cand / "build_compiler.py").exists():
            return cand.resolve()
    raise RuntimeError("functional_sim not found (set ATALLA_SIM_PATH)")


def use_in_tree_ppci(root: Optional[Path] = None) -> Path:
    """Make the in-process ``ppci`` import resolve to the pinned compiler.

    ``compile_packetized_asm`` imports ``ppci.arch.atalla.packetizer`` in this
    process.  A venv with an editable ppci from another checkout would silently
    packetize with that checkout's rules, so pin the import and fail loudly on a
    mismatch.
    """
    root = (root or compiler_root()).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import ppci  # noqa: PLC0415
    got = Path(ppci.__file__).resolve().parent.parent
    if got != root:
        raise RuntimeError(
            f"the packetizer needs ppci from {root} but it was already imported from {got}; "
            f"run with PYTHONPATH={root}")
    return root


_CHECKER = None


def load_checker():
    """Import the compiler's ``ci.packet_legality`` against the pinned simulator.

    The checker does ``from functional_sim.src... import``, i.e. it expects a
    package called ``functional_sim``.  The simulator checkout in use may have
    any directory name (``ATALLA_SIM_PATH``), so the package is aliased to it.
    """
    global _CHECKER
    if _CHECKER is not None:
        return _CHECKER
    comp, sim = compiler_root(), sim_root()
    pkg = sys.modules.get("functional_sim")
    if pkg is None or [str(Path(p).resolve()) for p in getattr(pkg, "__path__", [])] != [str(sim)]:
        if pkg is not None:
            raise RuntimeError(
                f"functional_sim is already imported from {list(getattr(pkg, '__path__', []))}, "
                f"not from {sim}")
        pkg = types.ModuleType("functional_sim")
        pkg.__path__ = [str(sim)]
        sys.modules["functional_sim"] = pkg
    if str(comp) not in sys.path:
        sys.path.insert(0, str(comp))
    import ci.packet_legality as mod  # noqa: PLC0415
    if Path(mod.__file__).resolve() != comp / "ci" / "packet_legality.py":
        raise RuntimeError(f"ci.packet_legality resolved to {mod.__file__}, not under {comp}")
    _CHECKER = mod
    return mod


def _git_sha(path: Path) -> Optional[str]:
    import subprocess  # noqa: PLC0415
    try:
        r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def rule_set() -> dict:
    """The rule tables in force, read from the compiler and simulator modules.

    ``fingerprint`` is a SHA-256 over the checker's tables (opcode -> resource
    family, resource -> unit and port demand, unit limits, port limits) and the
    packetizer's tables (opcode -> unit, read-port demand and limits, lane and
    VLSU limits, latencies).  It does not depend on paths or commit ids, so the
    same rules give the same fingerprint at any pin.
    """
    chk = load_checker()
    use_in_tree_ppci()
    from ppci.arch.atalla import packetizer as pk  # noqa: PLC0415
    from ppci.arch.atalla.latency import latency  # noqa: PLC0415

    def unit(row):
        return {"fu": row["fu"], "sr": row["sr_ports"], "vr": row["vr_ports"],
                "mr": row["mr_ports"], "excl": sorted(x for x in row["excl"] if x)}

    checker = {
        "opcodes": dict(sorted(chk.OPCODES.items())),
        "families": dict(sorted(chk.FAMILIES.items())),
        "instructions": {k: unit(v) for k, v in sorted(chk.INSTRUCTIONS.items())},
        "fu_limits": dict(sorted(chk.FU_LIMITS.items())),
        "port_limits": {label: limit for label, _key, limit in chk.PORTS},
    }
    packetizer = {
        "op_to_fu": dict(sorted(pk.OP_TO_FU.items())),
        "read_port_usage": {k: dict(sorted(v.items())) for k, v in sorted(pk.READ_PORT_USAGE.items())},
        "read_port_limits": dict(sorted(pk.READ_PORT_LIMITS.items())),
        "scalar_fus": sorted(pk.SCALAR_FUS),
        "vec_lane_fus": sorted(pk.VEC_LANE_FUS),
        "mem_touch_fus": sorted(pk.MEM_TOUCH_FUS),
        "max_vec_lanes": pk.MAX_VEC_LANES,
        "max_vlsu": pk.MAX_VLSU,
        "latency": dict(sorted(latency.items())),
    }
    harness = {"rtl_shared_units": [[key, list(units), limit] for key, units, limit in RTL_SHARED_UNITS]}
    blob = json.dumps({"checker": checker, "packetizer": packetizer, "harness": harness}, sort_keys=True)
    return {
        "fingerprint": "sha256:" + hashlib.sha256(blob.encode()).hexdigest(),
        "checker": checker,
        "packetizer": packetizer,
        "harness": harness,
    }


def checker_info() -> dict:
    """Small provenance block recorded with every run."""
    rs = rule_set()
    return {
        "name": "aihw-ppci-compiler ci/packet_legality.py (functional_sim src/misc/packet_checker.py) "
                "+ codegen/packet_legality.py RTL_SHARED_UNITS",
        "rtl_shared_units": rs["harness"]["rtl_shared_units"],
        "compiler_sha": _git_sha(compiler_root()),
        "functional_sim_sha": _git_sha(sim_root()),
        "rule_fingerprint": rs["fingerprint"],
        "fu_limits": rs["checker"]["fu_limits"],
        "port_limits": rs["checker"]["port_limits"],
    }


def shared_unit_violations(path) -> Dict[int, List[str]]:
    """``{packet address: [reason, ...]}`` for rows over an ``RTL_SHARED_UNITS`` limit.

    Decoding and the opcode -> functional-unit mapping are the compiler
    checker's (``decode_packet``, ``OPCODES`` / ``FAMILIES`` / ``INSTRUCTIONS``);
    only the grouping of units into one RTL resource is added here.  Opcodes the
    checker has no model for are left to its own ``no resource model`` finding.
    """
    chk = load_checker()
    out: Dict[int, List[str]] = {}
    image = chk.memory.Memory(str(path))
    for address, packet in sorted(image.instr_mem.items()):
        demand: Counter = Counter()
        for ins in chk.decode.decode_packet(packet):
            if ins["mnemonic"] == "nop.s":
                continue
            res = chk.OPCODES.get(ins["mnemonic"], chk.FAMILIES.get(ins["type"]))
            if res in chk.INSTRUCTIONS:
                demand[chk.INSTRUCTIONS[res]["fu"]] += 1
        for key, units, limit in RTL_SHARED_UNITS:
            n = sum(demand[u] for u in units)
            if n > limit:
                out.setdefault(address, []).append(f"{key} slots {n} > {limit}")
    return out


def audit_image(path) -> dict:
    """Audit one ``.in`` image: the compiler's checker plus ``RTL_SHARED_UNITS``."""
    chk = load_checker()
    path = Path(path)
    rows, messages = chk.audit_image(path)
    extra = shared_unit_violations(path)
    if extra:
        by_addr, order = {}, []
        for msg in messages:
            m = _VIOLATION_RE.match(msg)
            key = int(m.group("addr"), 16) if m else msg
            by_addr[key] = msg
            order.append(key)
        image = chk.memory.Memory(str(path))
        for address, reasons in extra.items():
            if address in by_addr:
                if _UNMODELLED not in by_addr[address]:
                    by_addr[address] += ", " + ", ".join(reasons)
                continue
            mnems = [i["mnemonic"] for i in chk.decode.decode_packet(image.instr_mem[address])
                     if i["mnemonic"] != "nop.s"]
            by_addr[address] = f"{path}: packet 0x{address:x}: {', '.join(mnems)}: {', '.join(reasons)}"
            order.append(address)
        messages = [by_addr[k] for k in sorted(order, key=lambda k: (not isinstance(k, int), k))]
    return summarize_violations(rows, messages)


def audit_instr_text(instr_text: str) -> dict:
    """Audit the instruction section of an image that is still in memory."""
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(instr_text.rstrip("\n") + "\n.data\n")
        tmp = f.name
    try:
        rec = audit_image(tmp)
    finally:
        os.unlink(tmp)
    return rec


# --------------------------------------------------------------------------- #
# Pin-bump tripwire data
# --------------------------------------------------------------------------- #
def pin_record() -> dict:
    rs = rule_set()
    return {
        "_comment": "Rule set the harness was last reviewed against. Refresh with "
                    "`python -m codegen.packet_legality --write-pin` (from atalla-graph/) after "
                    "reading the compiler diff and updating docs/packet_legality.md.",
        "compiler_sha": _git_sha(compiler_root()),
        "functional_sim_sha": _git_sha(sim_root()),
        "rule_fingerprint": rs["fingerprint"],
        "fu_limits": rs["checker"]["fu_limits"],
        "port_limits": rs["checker"]["port_limits"],
        "rtl_shared_units": rs["harness"]["rtl_shared_units"],
        "packetizer_read_port_limits": rs["packetizer"]["read_port_limits"],
        "packetizer_max_vec_lanes": rs["packetizer"]["max_vec_lanes"],
        "packetizer_max_vlsu": rs["packetizer"]["max_vlsu"],
        "n_checker_opcodes": len(rs["checker"]["opcodes"]),
        "n_packetizer_opcodes": len(rs["packetizer"]["op_to_fu"]),
    }


def main(argv=None) -> int:
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser(description="Audit .in images with the compiler's packet checker.")
    ap.add_argument("images", nargs="*", help=".in files or run directories (their out/*.in)")
    ap.add_argument("--write-pin", action="store_true", help=f"rewrite {PIN_FILE.name}")
    ap.add_argument("--rules", action="store_true", help="print the rule tables as JSON")
    ap.add_argument("--json", action="store_true", help="print one JSON record per argument")
    a = ap.parse_args(argv)
    if a.write_pin:
        PIN_FILE.write_text(json.dumps(pin_record(), indent=2, sort_keys=True) + "\n")
        print(f"wrote {PIN_FILE}")
    if a.rules:
        print(json.dumps(rule_set(), indent=2, sort_keys=True))
    bad = 0
    for arg in a.images:
        p = Path(arg)
        files = [p] if p.is_file() else sorted((p / "out").glob("*.in")) or sorted(p.glob("*.in"))
        block = merge_legality([audit_image(f) for f in files], "unknown")
        bad += block["violating_rows"]
        if a.json:
            print(json.dumps({"path": str(p), **block}))
        else:
            print(f"{p}: {block['images']} images, {block['rows_checked']} rows, "
                  f"{block['violating_rows']} violating; per rule {block['per_rule']}")
            for e in block["examples"][:2]:
                print(f"    e.g. {e}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
