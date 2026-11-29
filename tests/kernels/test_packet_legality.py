#!/usr/bin/env python3
"""Packet legality on the pinned toolchain (compiler + functional simulator).

1. Negative tests: the audit catches deliberately illegal packets (two scalar-ALU
   instructions in one packet; five scalar register reads in one packet; and the
   three RTL shared-unit cases the compiler's checker alone accepts: control +
   ALU on EX1, div + mv.stm on EX2, three lane ops), and an image scheduled by
   the legacy packetizer.  A checker that returned "0
   violations" for everything would fail here.
2. Pin-bump tripwire: the compiler's rule tables and the API this repository
   calls must match ``atalla-graph/codegen/packet_rules_pin.json``.  A submodule
   bump that changes a limit, adds an opcode, or renames/reshapes a function
   fails this test until someone reads the diff, updates
   ``docs/packet_legality.md`` and refreshes the pin
   (``cd atalla-graph && python -m codegen.packet_legality --write-pin``).
3. The three packetizers compute the same GEMM bit-for-bit; ``compiler`` and
   ``compiler-compact`` are legal, ``legacy`` is not; ``compiler-compact`` is
   exactly the ``compiler`` image without its all-NOP rows.

Toolchain paths: ``ATALLA_COMPILER_PATH`` / ``ATALLA_SIM_PATH`` override the
in-repo submodules (``tests/kernels/_paths.py``).

    ~/.venvs/atalla/bin/python -m pytest tests/kernels/test_packet_legality.py -q
"""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import REPO_PPCI as _REPO_PPCI, SIM_ROOT as _SIM_ROOT, MODELS_ROOT as _MODELS_ROOT  # noqa: E402

_ENV = {**os.environ, "ATALLA_COMPILER_PATH": str(_REPO_PPCI), "ATALLA_SIM_PATH": str(_SIM_ROOT),
        "PYTHONPATH": str(_REPO_PPCI)}
_ENV.pop("ATALLA_PACKETIZER", None)


def _child(code: str, *argv: str, env: dict | None = None) -> str:
    """Run a snippet with the toolchain import paths run_graph sets up."""
    prelude = ("import os, sys, json\n"
               f"sys.path.append({str(_MODELS_ROOT)!r})\n"
               "import run_graph\n"
               "from codegen import c_emitter as ce, packet_legality as pl\n"
               "import build_compiler as bc\n")
    res = subprocess.run([sys.executable, "-c", prelude + code, *argv], capture_output=True,
                         text=True, env=env or _ENV, cwd=str(_MODELS_ROOT))
    assert res.returncode == 0, f"child failed:\n{res.stdout[-2000:]}\n{res.stderr[-4000:]}"
    return res.stdout.strip().splitlines()[-1]


# --------------------------------------------------------------------------- #
# 1. negative tests
# --------------------------------------------------------------------------- #
_HAND_PACKED = r"""
def image(*ops):
    lines = ["main:", *ops, *["nop.s"] * (4 - len(ops)), "halt.s", "nop.s", "nop.s", "nop.s"]
    text, _ = bc.compile_prepacked_asm("\n".join(lines) + "\n")
    return text.split("\n.data")[0]

def placed(*ops):
    # one hand-placed packet: no packetizer and no prepacked validation in the way
    instructions, labels = bc.parse_program("main:\n" + "\n".join(ops) + "\ndone:\nhalt.s\n")
    packets = [list(range(len(ops))), [len(ops)]]
    encoded = bc.relocate_and_encode(instructions, packets, labels)
    return bc.emit_packet_format(packets, instructions, encoded)

def compiler_only(text):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(text + "\n.data\n")
    return len(pl.load_checker().audit_image(__import__("pathlib").Path(f.name))[1])

gaps = {"control_plus_alu": placed("jal x1, done", "lui.s x5, 3"),
        "div_plus_mv_stm":  placed("div.s x5, x6, x7", "mv.stm m1, x8"),
        "three_lane_ops":   placed("rsum.vi v1, v2, 0, m0", "mul.vs v3, v4, x5, m0", "expi.vi v6, v7, 0, m0"),
        "two_lane_ops":     placed("rsum.vi v1, v2, 0, m0", "mul.vs v3, v4, x5, m0")}
out = {
    **{k: pl.audit_instr_text(v) for k, v in gaps.items()},
    "compiler_only": {k: compiler_only(v) for k, v in gaps.items()},
    "legal":      pl.audit_instr_text(image("addi.s x12, x13, 1", "mul.s x15, x16, x17", "lw.s x18, 0(x19)")),
    "two_alu":    pl.audit_instr_text(image("addi.s x12, x13, 1", "addi.s x14, x15, 1")),
    "five_reads": pl.audit_instr_text(image("add.s x12, x13, x14", "mul.s x15, x16, x17", "lw.s x18, 0(x19)")),
    "two_vec":    pl.audit_instr_text(image("add.vv v1, v2, v3, m0, 0", "sub.vv v4, v5, v6, m0, 0")),
}
print(json.dumps(out))
"""


def test_checker_catches_deliberately_illegal_packets():
    out = json.loads(_child(_HAND_PACKED))
    assert out["legal"]["violating_rows"] == 0 and out["legal"]["rows_checked"] >= 2

    two_alu = out["two_alu"]
    assert two_alu["violating_rows"] == 1, two_alu
    assert two_alu["per_rule"] == {"fu:ALU.S": 1, "rtl:EX1": 1}, two_alu
    assert "addi.s, addi.s" in two_alu["examples"][0]

    five = out["five_reads"]
    assert five["violating_rows"] == 1 and five["per_rule"] == {"ports:scalar": 1}, five

    two_vec = out["two_vec"]
    assert two_vec["violating_rows"] == 1 and two_vec["per_rule"] == {"fu:ALU.V": 1}, two_vec

    for name, rec in out.items():                 # the checker's wording is still understood
        if name != "compiler_only":
            assert "unparsed" not in rec["per_rule"], rec


def test_rtl_shared_units_close_the_gaps_in_the_compiler_checker():
    """Packets the RTL would mangle that ci/packet_legality.py (a9f5d529) accepts.

    If ``compiler_only`` starts reporting them, the compiler adopted the rules
    (docs/proposals/compiler_packet_legality_rtl_shared_units.md): drop
    RTL_SHARED_UNITS and this test.
    """
    out = json.loads(_child(_HAND_PACKED))
    assert out["control_plus_alu"]["per_rule"] == {"rtl:EX1": 1}
    assert out["div_plus_mv_stm"]["per_rule"] == {"rtl:EX2": 1}
    assert out["three_lane_ops"]["per_rule"] == {"rtl:lanes": 1}
    assert out["two_lane_ops"]["violating_rows"] == 0            # two lane ops are allowed
    assert out["compiler_only"] == {"control_plus_alu": 0, "div_plus_mv_stm": 0,
                                    "three_lane_ops": 0, "two_lane_ops": 0}, out["compiler_only"]


_ILLEGAL_RUN = r"""
# A run that claims the default packetizer but ships legacy-scheduled images:
# the audit, not the label, has to fail it.
real = ce.assemble_asm
ce.assemble_asm = lambda raw_s, packetizer=None: real(raw_s, "legacy")[:2] + ("compiler",)
td = sys.argv[1]
sys.argv = ["run_graph.py", "--model", "basic", "--mode", "validate", "--seed", "42", "--quiet",
            "--out-dir", td + "/out", "--metrics-json", td + "/m.json"]
try:
    run_graph.main()
    rc = 0
except SystemExit as e:
    rc = e.code if isinstance(e.code, int) else 1
m = json.load(open(td + "/m.json"))
print(json.dumps({"rc": rc, "verdict": m["verdict"], "strict_pass": m["strict_pass"],
                  "reasons": m["strict_fail_reasons"], "legality": m["packet_legality"],
                  "cos": m["end_to_end"]["cos_sim"]}))
"""


def test_default_run_with_an_illegal_packet_fails_the_strict_verdict():
    with tempfile.TemporaryDirectory() as td:
        out = json.loads(_child(_ILLEGAL_RUN, td))
    assert out["cos"] > 0.999                     # numerically fine: only the packets are wrong
    assert out["rc"] == 1 and out["verdict"] == "fail" and out["strict_pass"] is False, out
    assert any(r.startswith("packet legality:") for r in out["reasons"]), out["reasons"]
    leg = out["legality"]
    assert leg["packetizer"] == "compiler" and leg["rtl_legal"] is False
    assert leg["violating_rows"] > 0 and set(leg["per_rule"]) == {"fu:ALU.S", "rtl:EX1"}


def test_explicit_legacy_run_passes_accuracy_but_is_stamped_not_legal():
    code = _ILLEGAL_RUN.replace(
        'ce.assemble_asm = lambda raw_s, packetizer=None: real(raw_s, "legacy")[:2] + ("compiler",)', "")
    with tempfile.TemporaryDirectory() as td:
        out = json.loads(_child(code, td, env={**_ENV, "ATALLA_PACKETIZER": "legacy"}))
    assert out["rc"] == 0 and out["verdict"] == "pass", out
    leg = out["legality"]
    assert leg["packetizer"] == "legacy" and leg["rtl_legal"] is False and leg["violating_rows"] > 0


_UNMAPPED = r"""
# Independent pairs that need the same RTL unit, given to the compiler's packetizer.
pairs = {"add.s + slt.s":   ["add.s x5, x6, x7", "slt.s x9, x10, x11"],
         "addi.s + slti.s": ["addi.s x5, x6, 1", "slti.s x9, x10, 3"],
         "add.bf + slt.bf": ["add.bf x5, x6, x7", "slt.bf x9, x10, x11"],
         "div.s + mv.stm":  ["div.s x5, x6, x7", "mv.stm m1, x8"],
         "add.s + sub.s":   ["add.s x5, x6, x7", "sub.s x9, x10, x11"]}      # control: mapped, split
out = {}
for name, ops in pairs.items():
    text, packets, _ = ce.assemble_asm("main:\n" + "\n".join(ops) + "\nhalt.s\n", "compiler")
    out[name] = {"co_issued": any(len(p) > 1 for p in packets),
                 "audit": pl.audit_instr_text(text.split("\n.data")[0])}
print(json.dumps(out))
"""

# Opcodes with no OP_TO_FU entry in ppci/arch/atalla/packetizer.py at a9f5d529: the
# packetizer does not apply "one instruction per scalar unit" to them
# (docs/proposals/compiler_packetizer_unmapped_scalar_units.md).
KNOWN_PACKETIZER_GAPS = {"add.s + slt.s", "addi.s + slti.s", "add.bf + slt.bf", "div.s + mv.stm"}


def test_audit_catches_illegal_packets_from_the_compiler_packetizer_itself():
    """"Scheduled by the compiler" is not a proof of legality; the per-run audit is.

    The pinned packetizer co-issues the pairs in KNOWN_PACKETIZER_GAPS.  None of
    the seven benchmark models hits that (their audits are clean), but a kernel
    change could, and then the strict verdict has to fail.  Whatever the
    packetizer does, a co-issued pair must be flagged and a split pair must not.
    """
    out = json.loads(_child(_UNMAPPED))
    for name, rec in out.items():
        if rec["co_issued"]:
            assert rec["audit"]["violating_rows"] == 1, (name, rec)
        else:
            assert rec["audit"]["violating_rows"] == 0, (name, rec)
    assert not out["add.s + sub.s"]["co_issued"]
    open_gaps = {name for name, rec in out.items() if rec["co_issued"]}
    assert open_gaps == KNOWN_PACKETIZER_GAPS, (
        f"compiler packetizer gaps changed: now {sorted(open_gaps)}, reviewed {sorted(KNOWN_PACKETIZER_GAPS)}. "
        "If upstream fixed them, update KNOWN_PACKETIZER_GAPS, docs/packet_legality.md section 6 and "
        "docs/proposals/compiler_packetizer_unmapped_scalar_units.md.")
    assert out["div.s + mv.stm"]["audit"]["per_rule"] == {"rtl:EX2": 1}     # only RTL_SHARED_UNITS sees it


# --------------------------------------------------------------------------- #
# 2. pin-bump tripwire
# --------------------------------------------------------------------------- #
_API = r"""
import inspect
chk = pl.load_checker()
pl.use_in_tree_ppci()
from ppci.arch.atalla import packetizer as pk
from ppci.arch.atalla.latency import latency
sig = lambda f: list(inspect.signature(f).parameters)
print(json.dumps({
    "pin": pl.pin_record(),
    "audit_image": sig(chk.audit_image),
    "checker_attrs": [a for a in ("OPCODES", "FAMILIES", "INSTRUCTIONS", "FU_LIMITS", "PORTS") if hasattr(chk, a)],
    "checker_modules": [a for a in ("decode", "memory", "packet_checker") if hasattr(chk, a)],
    "decode_packet": sig(chk.decode.decode_packet)[:1],
    "is_valid_packet": sig(chk.packet_checker.is_valid_packet),
    "packetize": sig(pk.packetize),
    "operation_fields": list(pk.Operation.__dataclass_fields__),
    "packetizer_attrs": [a for a in ("OP_TO_FU", "READ_PORT_USAGE", "READ_PORT_LIMITS", "SCALAR_FUS",
                                     "VEC_LANE_FUS", "MEM_TOUCH_FUS", "MAX_VEC_LANES", "MAX_VLSU")
                         if hasattr(pk, a)],
    "latency_is_dict": isinstance(latency, dict),
    "compile_packetized_asm": sig(bc.compile_packetized_asm),
    "compile_asm": sig(bc.compile_asm),
    "bc_attrs": [a for a in ("relocate_and_encode", "emit_packet_format", "_validate_prepacked",
                             "schedule_assembly", "compile_prepacked_asm") if hasattr(bc, a)],
    "checker_file": chk.__file__, "ppci_file": pk.__file__,
}))
"""


@pytest.fixture(scope="module")
def api():
    return json.loads(_child(_API))


def test_tripwire_api_shape(api):
    """Everything the harness calls in the compiler and simulator still exists with the same shape."""
    assert api["audit_image"] == ["path"]
    assert api["checker_attrs"] == ["OPCODES", "FAMILIES", "INSTRUCTIONS", "FU_LIMITS", "PORTS"]
    assert api["checker_modules"] == ["decode", "memory", "packet_checker"]
    assert api["decode_packet"] == ["packet"]
    assert api["is_valid_packet"] == ["packet", "instrs", "fu_limits", "sr_limit", "vr_limit", "mr_limit"]
    assert api["packetize"] == ["infos", "labels", "width"]
    assert api["operation_fields"] == ["mnemonic", "reads", "writes", "is_control", "mem_key"]
    assert len(api["packetizer_attrs"]) == 8, api["packetizer_attrs"]
    assert api["latency_is_dict"]
    assert api["compile_packetized_asm"] == ["in_data", "metrics"]
    assert api["compile_asm"][0] == "in_data"
    assert len(api["bc_attrs"]) == 5, api["bc_attrs"]
    # ...and comes from the pinned checkouts, not from an editable install elsewhere.
    assert Path(api["checker_file"]).resolve().is_relative_to(_REPO_PPCI.resolve())
    assert Path(api["ppci_file"]).resolve().is_relative_to(_REPO_PPCI.resolve())


def test_tripwire_rule_set_matches_the_reviewed_pin(api):
    """The rule tables in force are the ones docs/packet_legality.md describes."""
    pin_file = _MODELS_ROOT / "codegen" / "packet_rules_pin.json"
    want = json.loads(pin_file.read_text())
    got = api["pin"]
    keys = ("fu_limits", "port_limits", "rtl_shared_units", "packetizer_read_port_limits", "packetizer_max_vec_lanes",
            "packetizer_max_vlsu", "n_checker_opcodes", "n_packetizer_opcodes", "rule_fingerprint")
    diff = {k: (want.get(k), got.get(k)) for k in keys if want.get(k) != got.get(k)}
    assert not diff, (
        "The compiler/simulator packet rules changed since they were last reviewed "
        f"(reviewed at compiler {str(want.get('compiler_sha'))[:8]}, functional_sim "
        f"{str(want.get('functional_sim_sha'))[:8]}; now {str(got.get('compiler_sha'))[:8]} / "
        f"{str(got.get('functional_sim_sha'))[:8]}).\n"
        f"Changed (reviewed, now): {json.dumps(diff, indent=2)}\n"
        "Read the compiler diff of ci/packet_legality.py, ppci/arch/atalla/packetizer.py and "
        "latency.py and functional_sim/src/misc/packet_checker.py, update docs/packet_legality.md, "
        "rebaseline if packet counts moved, then refresh the pin:\n"
        "    cd atalla-graph && python -m codegen.packet_legality --write-pin")


def test_tripwire_limits_the_docs_quote(api):
    """Numbers stated in docs/packet_legality.md and on the design-review slide."""
    pin = api["pin"]
    assert pin["port_limits"] == {"scalar": 4, "vector": 4, "mask": 2}
    assert pin["packetizer_read_port_limits"] == {"scalar_reads": 4, "vector_reads": 4, "mask_reads": 2}
    for unit in ("ALU.S", "MEM.S", "CONTROL", "MULT.S", "DIV.S", "BF16.S", "ALU.V", "MULT.V",
                 "EXP.V", "GEMM", "SDMA"):
        assert pin["fu_limits"][unit] == 1, unit
    assert pin["fu_limits"]["VEC_MEM"] == 2
    assert pin["packetizer_max_vec_lanes"] == 2


# --------------------------------------------------------------------------- #
# 3. the three packetizers on one GEMM
# --------------------------------------------------------------------------- #
_GEMM = r"""
import numpy as np
M, N, K = 40, 20, 100
rng = np.random.default_rng(42)
A = rng.standard_normal((M, K)).astype(np.float32)
W = (rng.standard_normal((K, N)) * 0.2).astype(np.float32)
ks = ce._gemm_k_stride(K)
A_GMEM = 0x1000
W_GMEM = A_GMEM + ce._align_data(M * ks * 2)
C_GMEM = W_GMEM + ce._align_data(N * ks * 2)
Z_GMEM = C_GMEM + M * N * 2
out = {}
for pk_name in pl.PACKETIZERS:
    os.environ["ATALLA_PACKETIZER"] = pk_name
    img = ce.DRAMWriter()
    ce._write_gemm_params(img, A_GMEM, W_GMEM, C_GMEM, M, N, K, Z_GMEM)
    ce._write_matrix(img, A_GMEM, ce._padded_gemm_a(A, K), M, ks)
    ce._write_gemm_rhs_weight(img, W_GMEM, W)
    ce._write_zeros(img, C_GMEM, M * N)
    ce._write_zeros(img, Z_GMEM, ce.TILE)
    em = ce.LayerEmission()
    em.c_source = ce._gemm_c(M, N, K, schedule="baseline")
    em.dram = img
    work = os.path.join(sys.argv[1], pk_name)
    os.makedirs(work, exist_ok=True)
    # one .s for all three, so only the packing differs
    if "raw" not in out:
        out["raw"] = ce.compile_c(em.c_source, work, "gemm")
    text, packets, used = ce.assemble_asm(out["raw"])
    em.instr_text = text.split("\n.data")[0].strip()
    em.c_source = ""
    in_path = os.path.join(work, "gemm.in")
    open(in_path, "w").write(ce.render_in_file(em))
    mem, _eu = run_graph._run_emulator(in_path, work, "gemm")
    C = run_graph._read_bf16(mem, C_GMEM, M * N)
    rows = [l.split("#")[0].split(":", 1)[1].split() for l in em.instr_text.splitlines() if ":" in l]
    out[pk_name] = {"used": used, "packets": len(packets), "empty": sum(not p for p in packets),
                    "audit": pl.audit_image(in_path), "C": C.view(np.uint32).tolist(), "rows": rows,
                    "cos": float(np.dot(C, (A @ W).ravel()) / (np.linalg.norm(C) * np.linalg.norm(A @ W)))}
del out["raw"]
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def gemm():
    with tempfile.TemporaryDirectory() as td:
        return json.loads(_child(_GEMM, td))


def test_packetizers_agree_bit_for_bit(gemm):
    assert set(gemm) == {"compiler", "compiler-compact", "legacy"}
    for name, rec in gemm.items():
        assert rec["used"] == name and rec["cos"] >= 0.999, (name, rec["cos"])
    assert gemm["compiler"]["C"] == gemm["legacy"]["C"] == gemm["compiler-compact"]["C"], \
        "a packetizer changed the numerical result"


def test_compiler_packets_are_legal_and_legacy_packets_are_not(gemm):
    for name in ("compiler", "compiler-compact"):
        audit = gemm[name]["audit"]
        assert audit["violating_rows"] == 0 and audit["rows_checked"] == gemm[name]["packets"], (name, audit)
    legacy = gemm["legacy"]["audit"]
    assert legacy["violating_rows"] > 0, "the legacy packetizer became legal: retire the opt-in?"
    assert set(legacy["per_rule"]) <= {"fu:ALU.S", "ports:scalar", "rtl:EX1"}, legacy["per_rule"]


def test_compact_is_the_compiler_image_without_its_stall_rows(gemm):
    full, compact = gemm["compiler"], gemm["compiler-compact"]
    assert full["empty"] > 0 and compact["empty"] == 0
    assert compact["packets"] == full["packets"] - full["empty"]

    def opcodes(rows):          # low 7 bits of each 40-bit slot word; branch offsets differ, opcodes do not
        return [[int(w, 16) & 0x7F for w in row] for row in rows]

    nop_row = [int(w, 16) & 0x7F for w in next(r for r in full["rows"] if len(set(r)) == 1)]
    kept = [r for r in opcodes(full["rows"]) if r != nop_row]
    assert kept == opcodes(compact["rows"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
