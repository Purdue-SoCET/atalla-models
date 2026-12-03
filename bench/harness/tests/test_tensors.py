from __future__ import annotations

import json
import math

import pytest

from bench.harness import tensors as T


def test_bf16_round_trip_and_known_patterns():
    assert T.bits_to_float(0x3F80) == 1.0 and T.bits_to_float(0xC000) == -2.0 and T.bits_to_float(0) == 0.0
    assert T.float_to_bits(1.0) == 0x3F80 and T.float_to_bits(-2.0) == 0xC000
    assert math.isnan(T.bits_to_float(0x7FC0)) and math.isinf(T.bits_to_float(0x7F80))
    for bits in (0x0001, 0x3F81, 0x4049, 0xBF00, 0x7F7F):
        assert T.float_to_bits(T.bits_to_float(bits)) == bits


def test_tolerance_rule_with_nan_and_inf():
    one, near, far = T.float_to_bits(1.0), T.float_to_bits(1.03125), T.float_to_bits(1.5)
    assert T.within_tolerance(one, one, 0.0, 0.0)
    assert T.within_tolerance(near, one, 0.01, 0.03)           # |a-e| = 0.03125 <= 0.01 + 0.03*1
    assert not T.within_tolerance(far, one, 0.01, 0.03)
    assert not T.within_tolerance(near, one, 0.0, 0.03)        # 0.03125 > 0.03
    nan, inf, ninf = 0x7FC0, 0x7F80, 0xFF80
    assert T.within_tolerance(nan, nan, 0.0, 0.0)              # NaN matches NaN
    assert not T.within_tolerance(nan, one, 1e9, 1e9) and not T.within_tolerance(one, nan, 1e9, 1e9)
    assert T.within_tolerance(inf, inf, 0.0, 0.0)
    assert not T.within_tolerance(inf, ninf, 1e9, 1e9) and not T.within_tolerance(inf, one, 1e9, 1e9)
    # the tolerance scales with the expected value, not the actual one
    assert T.within_tolerance(T.float_to_bits(103.0), T.float_to_bits(100.0), 0.0, 0.03)
    assert not T.within_tolerance(T.float_to_bits(100.0), T.float_to_bits(96.0), 0.0, 0.03)


def test_dump_parser_on_a_synthetic_dump(tmp_path):
    p = tmp_path / "x.dump"
    p.write_text("@00000000\n30 01 00 20 00 31 00 00\n00 00 31 00 00 00 00 31\n"
                 "@00080000\n80 3f 00 40 40 40 80 40\n00 00\n")
    mem = T.read_system_tb_dump(p)
    assert mem.nbytes == 26
    assert mem.read(0, 4) == bytes([0x30, 0x01, 0x00, 0x20]) and mem.read(8, 3) == bytes([0, 0, 0x31])
    assert T.read_flat(mem, 0x80000, 4) == [0x3F80, 0x4000, 0x4040, 0x4080]
    assert [T.bits_to_float(v) for v in T.read_flat(mem, 0x80000, 4)] == [1.0, 2.0, 3.0, 4.0]
    with pytest.raises(KeyError):
        mem.read(0x80000, 11)                                   # runs past the dumped range
    with pytest.raises(KeyError):
        mem.read(0x1000, 1)
    bad = tmp_path / "bad.dump"
    bad.write_text("00 11\n")
    with pytest.raises(ValueError):
        T.read_system_tb_dump(bad)


@pytest.mark.parametrize("shape", [(1, 32), (32, 32), (5,), (3, 40, 33), (2, 2, 7, 70), (64, 64)])
def test_tile32_write_read_round_trip(shape):
    n = 1
    for v in shape:
        n *= v
    values = [(i * 7 + 3) & 0xFFFF for i in range(n)]
    raw = T.write_tile32(values, shape)
    assert len(raw) == T.tile32_bytes(shape) and len(raw) % T.TILE_BYTES == 0
    mem = T.Memory([(0x80000, raw)])
    assert T.read_tile32(mem, 0x80000, shape) == values
    logical, dram = T.read_tensor(mem, "tile32-bf16", 0x80000, shape)
    assert logical == values and len(dram) == len(raw) // 2


def test_tile32_layout_is_row_major_inside_a_32_wide_tile():
    # a 2 x 40 tensor needs two tiles; element (1, 3) is at halfword 1*32+3 of tile 0,
    # element (0, 35) at halfword 0*32+3 of tile 1
    shape = (2, 40)
    values = list(range(80))
    raw = T.write_tile32(values, shape)
    hw = T.halfwords(raw)
    assert T.tile32_bytes(shape) == 2 * 2048
    assert hw[1 * 32 + 3] == values[1 * 40 + 3] and hw[1024 + 0 * 32 + 3] == values[0 * 40 + 35]
    assert T.tile32_bytes((5,)) == 2048 and T.tile32_bytes((3, 40, 33)) == 3 * 2 * 2 * 2048


def test_flat_reader_and_file_checks(tmp_path):
    mem = T.Memory.from_halfwords(0x100, [1, 2, 3, 0xFFFF])
    assert T.read_flat(mem, 0x102, 3) == [2, 3, 0xFFFF]
    ref = T.tensor_file("s" * 64, "flat-bf16", "test", [
        {"node": "a", "operation": "add", "address": 0x100, "shape": [2], "bf16": [T.float_to_bits(1.0), T.float_to_bits(2.0)]},
        {"node": "b", "operation": "mul", "address": 0x104, "shape": [2], "bf16": [T.float_to_bits(3.0), T.float_to_bits(4.0)]}])
    assert ref["output"] == "b" and ref["format"] == "atalla-tensors/1"
    good = T.Memory.from_halfwords(0x100, [T.float_to_bits(v) for v in (1.0, 2.0, 3.0, 4.0)])
    actual = T.from_memory(good, ref, "unit test")
    assert T.layout_disagreements(actual) == []
    res = T.check_against_reference(actual, ref, 0.01, 0.03)
    assert (res["verdict"], res["nodes_total"], res["nodes_passed"], res["failing_nodes"]) == ("pass", 2, 2, [])
    assert res["final_cosine"] == pytest.approx(1.0)
    off = T.Memory.from_halfwords(0x100, [T.float_to_bits(v) for v in (1.0, 2.0, 3.0, 9.0)])
    res = T.check_against_reference(T.from_memory(off, ref, "unit test"), ref, 0.01, 0.03)
    assert res["verdict"] == "fail" and res["failing_nodes"] == ["b"] and res["nodes_passed"] == 1
    assert res["per_node"][1]["elements_outside"] == 1 and res["per_node"][1]["max_abs"] == 5.0
    # a node the leg does not have fails, it is not skipped
    partial = dict(actual, tensors=actual["tensors"][:1])
    assert T.check_against_reference(partial, ref, 0.01, 0.03)["failing_nodes"] == ["b"]
    p = tmp_path / "t.json"
    p.write_text(json.dumps(ref))
    assert T.load(p)["layout"] == "flat-bf16"
    p.write_text(json.dumps({**ref, "format": "other"}))
    with pytest.raises(ValueError):
        T.load(p)
    broken = json.loads(json.dumps(actual))
    broken["tensors"][0]["bf16"][0] ^= 1
    assert T.layout_disagreements(broken) == ["a"]


def test_unknown_digits_in_a_dump_are_counted_not_read_as_zero(tmp_path):
    p = tmp_path / "x.dump"
    p.write_text("@00080000\n80 3f xx xx 40 40 80 40\n00 00 XX 00 zz 00 00 00\n@00090000\n01 02\n")
    mem = T.read_system_tb_dump(p)
    assert mem.nbytes == 18 and mem.unknown == [0x80002, 0x80003, 0x8000A, 0x8000C]
    assert mem.read(0x80000, 4) == bytes([0x80, 0x3F, 0, 0])            # they read as 0 ...
    assert mem.unknown_in(0x80000, 8) == 2 and mem.unknown_in(0x80008, 8) == 2      # ... and are counted
    assert mem.unknown_in(0x80004, 4) == 0 and mem.unknown_in(0x90000, 2) == 0
    ref = T.tensor_file("s", "flat-bf16", "ref", [
        {"node": "a", "operation": "x", "address": 0x80000, "shape": [4], "bf16": [0x3F80, 0, 0x4040, 0x4080]},
        {"node": "b", "operation": "x", "address": 0x90000, "shape": [1], "bf16": [0x0201]}])
    actual = T.from_memory(mem, ref, "dump")
    assert T.unknown_bytes(actual) == {"a": 2} and "unknown_bytes" not in actual["tensors"][1]
    # the reference expects exactly 0.0 where the dump has xx: it must still fail
    res = T.check_against_reference(actual, ref, 0.01, 0.03)
    assert res["verdict"] == "fail" and res["failing_nodes"] == ["a"] and res["nodes_passed"] == 1
    assert "unknown 'x' bytes in the dump: a 2" in res["reason"]
    clean = tmp_path / "clean.dump"
    clean.write_text("@00080000\n80 3f 00 00 40 40 80 40\n@00090000\n01 02\n")
    ok = T.check_against_reference(T.from_memory(T.read_system_tb_dump(clean), ref, "dump"), ref, 0.01, 0.03)
    assert ok["verdict"] == "pass" and ok["reason"] is None and T.read_system_tb_dump(clean).unknown == []


def test_a_reference_without_tensors_checks_nothing():
    ref = T.tensor_file("s", "flat-bf16", "ref", [])
    actual = T.tensor_file("s", "flat-bf16", "leg", [
        {"node": "a", "operation": "x", "address": 0, "shape": [1], "bf16": [1], "dram_bf16": [1]}])
    res = T.check_against_reference(actual, ref, 0.01, 0.03)
    assert res["verdict"] == "not_checked" and res["reason"] == "the reference lists no tensor"
    assert (res["nodes_total"], res["nodes_passed"], res["failing_nodes"]) == (0, 0, [])


def test_a_file_whose_logical_values_contradict_its_raw_region_is_detected():
    t = {"node": "a", "operation": "x", "address": 0x100, "shape": [2], "bf16": [5, 6], "dram_bf16": [5, 6]}
    good = T.tensor_file("s", "flat-bf16", "leg", [dict(t)])
    assert T.inconsistent_nodes(good) == []
    edited = T.tensor_file("s", "flat-bf16", "leg", [{**t, "bf16": [5, 7]}])
    assert T.inconsistent_nodes(edited) == ["a"]
    no_raw = T.tensor_file("s", "flat-bf16", "leg", [{k: v for k, v in t.items() if k != "dram_bf16"}])
    assert T.inconsistent_nodes(no_raw) == []          # nothing to contradict


def test_an_output_check_pass_never_rests_on_zero_compared_elements():
    one, two = T.float_to_bits(1.0), T.float_to_bits(2.0)

    def tfile(values, shapes=None):
        return T.tensor_file("s", "flat-bf16", "t", [
            {"node": n, "operation": "op", "address": 0, "shape": (shapes or {}).get(n, [len(v)]), "bf16": list(v)}
            for n, v in values.items()])

    actual = tfile({"a": [one, two], "b": [one]})
    res = T.check_against_reference(actual, tfile({"a": [one, two], "b": [one]}), 0.01, 0.03)
    assert res["verdict"] == "pass" and res["elements_compared"] == 3
    assert [r["elements_compared"] for r in res["per_node"]] == [2, 1]
    # a reference whose every list is empty compares nothing: not_checked, with the reason, never 2/2
    res = T.check_against_reference(tfile({"a": [], "b": []}), tfile({"a": [], "b": []}), 0.01, 0.03)
    assert res["verdict"] == "not_checked" and res["elements_compared"] == 0 and res["nodes_passed"] == 0
    assert res["nodes_total"] == 2 and "no element was compared" in res["reason"]
    assert all(r["passed"] is False for r in res["per_node"])
    res = T.check_against_reference(actual, tfile({"a": [], "b": []}), 0.01, 0.03)
    assert res["verdict"] == "not_checked"
    # one empty reference tensor among good ones: that node fails, the check is a fail
    res = T.check_against_reference(actual, tfile({"a": [one, two], "b": []}), 0.01, 0.03)
    assert res["verdict"] == "fail" and res["failing_nodes"] == ["b"] and res["elements_compared"] == 2
    assert "b (the reference holds no element)" in res["reason"]
    # a reference that holds fewer elements than its shape says is not trusted for that node
    res = T.check_against_reference(tfile({"a": [one]}), tfile({"a": [one]}, shapes={"a": [2, 2]}), 0.01, 0.03)
    assert res["verdict"] == "not_checked" and "its shape says 4" in res["per_node"][0]["reason"]
    # the leg's list is empty while the reference is not: a fail, as any size difference is
    res = T.check_against_reference(tfile({"a": [], "b": [one]}), tfile({"a": [one, two], "b": [one]}), 0.01, 0.03)
    assert res["verdict"] == "fail" and res["failing_nodes"] == ["a"] and res["elements_compared"] == 1
