"""Packetizer choice, checker-message parsing and the legality verdict.

Pure Python: imports neither the compiler nor the functional simulator, so this
file runs in CI (``.github/workflows/tests.yml``, job ``pure-python``).  The
toolchain-backed half (the audit itself, all seven models, the pin-bump
tripwire) is ``tests/kernels/test_packet_legality.py`` and
``atalla-graph/tests/test_packet_legality_models.py``.

    python -m pytest atalla-graph/tests/test_packet_legality_nosim.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

GRAPH_DIR = Path(__file__).resolve().parents[1]
if str(GRAPH_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH_DIR))

from codegen import packet_legality as pl  # noqa: E402


# -- packetizer choice ---------------------------------------------------------
def test_default_packetizer_is_the_compiler():
    assert pl.DEFAULT_PACKETIZER == "compiler"
    assert pl.packetizer_choice({}) == "compiler"
    assert pl.packetizer_choice({pl.PACKETIZER_ENV: ""}) == "compiler"
    assert pl.packetizer_choice({pl.PACKETIZER_ENV: " Compiler "}) == "compiler"


def test_legacy_is_opt_in_only_and_never_a_legal_packetizer():
    assert pl.packetizer_choice({pl.PACKETIZER_ENV: "legacy"}) == "legacy"
    assert "legacy" not in pl.LEGAL_PACKETIZERS
    assert pl.DEFAULT_PACKETIZER in pl.LEGAL_PACKETIZERS


def test_unknown_packetizer_is_rejected():
    with pytest.raises(ValueError, match="ATALLA_PACKETIZER"):
        pl.packetizer_choice({pl.PACKETIZER_ENV: "bogus"})


# -- checker message -> rule keys ---------------------------------------------
# Verbatim outputs of aihw-ppci-compiler a9f5d529 ci/packet_legality.py.
MSG_FU = "/tmp/x/add.in: packet 0x28: lui.s, muli.s, addi.s, addi.s: ALU.S slots 3 > 1"
MSG_PORT = "/tmp/test.in: packet 0x0: add.s, mul.s, lw.s: scalar ports 5 > 4"
MSG_BOTH = "/tmp/t.in: packet 0x14: add.s, add.s, add.s: ALU.S slots 3 > 1, scalar ports 6 > 4"
MSG_EXCL = "/tmp/t.in: packet 0x14: halt.s, jal: operation exclusion rule"
MSG_UNMODELLED = "/tmp/t.in: packet 0x3c: no resource model for foo.s, bar.vv"
# The harness's shared-unit findings use the same sentence shape.
MSG_EX1 = "/tmp/t.in: packet 0x0: jal, lui.s: rtl:EX1 slots 2 > 1"
MSG_ALU_EX1 = "/tmp/t.in: packet 0x28: addi.s, addi.s: ALU.S slots 2 > 1, rtl:EX1 slots 2 > 1"
MSG_LANES = "/tmp/t.in: packet 0x0: rsum.vi, mul.vs, expi.vi: rtl:lanes slots 3 > 2"


def test_classify_functional_unit_violation():
    c = pl.classify_violation(MSG_FU)
    assert c["address"] == 0x28
    assert c["mnemonics"] == ["lui.s", "muli.s", "addi.s", "addi.s"]
    assert c["rules"] == ["fu:ALU.S"]
    assert c["message"].startswith("packet 0x28: ")          # the temp path is dropped


def test_classify_port_combined_exclusion_unmodelled():
    assert pl.classify_violation(MSG_PORT)["rules"] == ["ports:scalar"]
    assert pl.classify_violation(MSG_BOTH)["rules"] == ["fu:ALU.S", "ports:scalar"]
    assert pl.classify_violation(MSG_EXCL)["rules"] == ["exclusion"]
    c = pl.classify_violation(MSG_UNMODELLED)
    assert c["rules"] == ["unmodelled"] and c["mnemonics"] == ["foo.s", "bar.vv"]


def test_classify_rtl_shared_unit_findings():
    assert pl.classify_violation(MSG_EX1)["rules"] == ["rtl:EX1"]
    assert pl.classify_violation(MSG_ALU_EX1)["rules"] == ["fu:ALU.S", "rtl:EX1"]
    assert pl.classify_violation(MSG_LANES)["rules"] == ["rtl:lanes"]
    assert [k for k, _u, _l in pl.RTL_SHARED_UNITS] == ["rtl:EX1", "rtl:EX2", "rtl:lanes"]
    assert dict((k, l) for k, _u, l in pl.RTL_SHARED_UNITS) == {"rtl:EX1": 1, "rtl:EX2": 1, "rtl:lanes": 2}


def test_unknown_message_shapes_are_counted_not_dropped():
    assert pl.classify_violation("something new")["rules"] == ["unparsed"]
    assert pl.classify_violation("/t.in: packet 0x0: add.s: a brand new reason")["rules"] == ["unparsed"]
    # e.g. if the compiler adopts shared limits with its own wording, we must notice
    assert pl.classify_violation(
        "/t.in: packet 0x0: jal, lui.s: EX1 (ALU.S + CONTROL) slots 2 > 1")["rules"] == ["unparsed"]
    rec = pl.summarize_violations(4, ["something new"])
    assert rec["violating_rows"] == 1 and rec["per_rule"] == {"unparsed": 1}


def test_summarize_counts_rows_per_rule_once():
    rec = pl.summarize_violations(100, [MSG_FU, MSG_BOTH, MSG_PORT])
    assert rec["rows_checked"] == 100 and rec["violating_rows"] == 3
    assert rec["per_rule"] == {"fu:ALU.S": 2, "ports:scalar": 2}
    assert len(rec["examples"]) == 3
    assert len(pl.summarize_violations(9, [MSG_FU] * 9)["examples"]) == pl.MAX_EXAMPLES


# -- run-level block and verdict ----------------------------------------------
CLEAN = {"rows_checked": 50, "violating_rows": 0, "per_rule": {}, "examples": []}
DIRTY = pl.summarize_violations(40, [MSG_FU, MSG_PORT])


def test_merge_clean_compiler_run_is_rtl_legal():
    b = pl.merge_legality([CLEAN, CLEAN], "compiler", checker={"rule_fingerprint": "sha256:x"})
    assert (b["images"], b["rows_checked"], b["violating_rows"]) == (2, 100, 0)
    assert b["checked"] and b["rtl_legal"] and b["schema"] == pl.LEGALITY_SCHEMA
    assert pl.legality_fail_reasons(b) == []
    json.dumps(b)


def test_any_violation_fails_a_default_run():
    b = pl.merge_legality([CLEAN, DIRTY], "compiler")
    assert not b["rtl_legal"]
    assert (b["violating_rows"], b["images_with_violations"]) == (2, 1)
    assert b["per_rule"] == {"fu:ALU.S": 1, "ports:scalar": 1}
    (reason,) = pl.legality_fail_reasons(b)
    assert "2 of 90 packet rows" in reason and "fu:ALU.S x1" in reason and "packetizer=compiler" in reason


def test_unaudited_image_fails_a_default_run():
    b = pl.merge_legality([CLEAN, None], "compiler")
    assert not b["checked"] and not b["rtl_legal"]
    (reason,) = pl.legality_fail_reasons(b)
    assert "only 1 of 2 images were audited" in reason


def test_legacy_is_stamped_not_legal_and_adds_no_strict_reason():
    b = pl.merge_legality([DIRTY], "legacy")
    assert b["rtl_legal"] is False and pl.legality_fail_reasons(b) == []
    # A legacy image that happens to pass the audit is still not stamped legal.
    assert pl.merge_legality([CLEAN], "legacy")["rtl_legal"] is False


def test_no_emulated_image_is_not_a_legality_failure_nor_legal():
    b = pl.merge_legality([], "compiler")
    assert b["images"] == 0 and b["rtl_legal"] is False and b["checked"] is False
    assert pl.legality_fail_reasons(b) == []
    assert pl.legality_fail_reasons(None) == []


def test_compact_variant_is_held_to_the_same_gate():
    assert pl.legality_fail_reasons(pl.merge_legality([DIRTY], "compiler-compact"))
    assert pl.merge_legality([CLEAN], "compiler-compact")["rtl_legal"] is True


def test_pass_line_says_legal_packets_only_for_a_legal_packetizer():
    """An explicit legacy run passes on accuracy; its PASS line must not read 'legal packets'."""
    assert pl.gate_label({"packetizer": "compiler"}) == "legal packets"
    assert pl.gate_label({"packetizer": "compiler-compact"}) == "legal packets"
    for block in ({"packetizer": "legacy"}, {"packetizer": "mixed"}, {}, None):
        label = pl.gate_label(block)
        assert "NOT RTL-legal" in label and label != "legal packets", label
