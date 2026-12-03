"""Tensor files (``atalla-tensors/1``), bf16 helpers, RTL dump reader, tolerance rule.

Stdlib only.

File format::

    {"format": "atalla-tensors/1", "program_sha256": str|null,
     "layout": "tile32-bf16" | "flat-bf16", "source": str, "output": str|null,
     "tensors": [{"node", "operation", "address", "shape", "bf16": [u16, ...],
                  "dram_bf16": [u16, ...] (optional), "unknown_bytes": int (optional)}]}

``bf16`` holds the logical values in C order. ``dram_bf16`` (optional) holds the raw
halfwords of the tensor's DRAM region ``[address, address + bytes)`` in storage order,
so two legs can be compared without knowing the layout. ``unknown_bytes`` (RTL dumps
only) counts the bytes of that region the simulator printed as ``x``: they are stored
as 0 in the lists, and a tensor that has any fails every check and every comparison.

``tile32-bf16`` is atalla-inference's layout: per plane, per 32x32 block of the last
two dimensions, one full 32x32 tile of little-endian bf16 halfwords (2048 bytes); a
1-D tensor of n values is stored as one 1 x n plane.
"""
from __future__ import annotations

import bisect
import json
import math
import struct
from pathlib import Path

FORMAT = "atalla-tensors/1"
LAYOUTS = ("tile32-bf16", "flat-bf16")
TILE, TILE_BYTES = 32, 2048


# --------------------------------------------------------------------------- #
# bf16
# --------------------------------------------------------------------------- #
def bits_to_float(bits: int) -> float:
    """The float a bf16 bit pattern stands for (bf16 = top 16 bits of an IEEE float32)."""
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def float_to_bits(value: float) -> int:
    """bf16 bit pattern by truncating the float32 encoding (exact for bf16 values)."""
    return struct.unpack("<I", struct.pack("<f", value))[0] >> 16


def within_tolerance(actual_bits: int, expected_bits: int, atol: float, rtol: float) -> bool:
    """``|a - e| <= atol + rtol * |e|``; NaN matches NaN; equal values (infinities) match."""
    a, e = bits_to_float(actual_bits), bits_to_float(expected_bits)
    if math.isnan(a) or math.isnan(e):
        return math.isnan(a) and math.isnan(e)
    if a == e:
        return True
    if math.isinf(a) or math.isinf(e):
        return False
    return abs(a - e) <= atol + rtol * abs(e)


def cosine(a_bits, b_bits) -> float | None:
    a, b = [bits_to_float(v) for v in a_bits], [bits_to_float(v) for v in b_bits]
    if len(a) != len(b) or not a or any(math.isnan(v) or math.isinf(v) for v in a + b):
        return None
    na, nb = math.sqrt(sum(v * v for v in a)), math.sqrt(sum(v * v for v in b))
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


# --------------------------------------------------------------------------- #
# memory images
# --------------------------------------------------------------------------- #
class Memory:
    """Byte memory made of ``(base address, bytes)`` segments. ``unknown`` holds the
    addresses whose value the source did not know (``x`` digits of an RTL dump);
    those bytes read as 0 and :meth:`unknown_in` counts them."""

    def __init__(self, segments=None, unknown=None):
        self.segments: list[tuple[int, bytearray]] = sorted(
            ((int(a), bytearray(b)) for a, b in (segments or [])), key=lambda s: s[0])
        self.unknown: list[int] = sorted(unknown or [])

    @property
    def nbytes(self) -> int:
        return sum(len(b) for _, b in self.segments)

    def unknown_in(self, address: int, n: int) -> int:
        """How many bytes of ``[address, address + n)`` are unknown."""
        if not self.unknown:
            return 0
        return bisect.bisect_left(self.unknown, address + n) - bisect.bisect_left(self.unknown, address)

    def read(self, address: int, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            at = address + len(out)
            for base, data in self.segments:
                if base <= at < base + len(data):
                    take = min(n - len(out), base + len(data) - at)
                    out += data[at - base:at - base + take]
                    break
            else:
                raise KeyError(f"address 0x{at:x} is not in the memory image")
        return bytes(out)

    @classmethod
    def from_halfwords(cls, address: int, halfwords) -> "Memory":
        return cls([(address, b"".join(int(h).to_bytes(2, "little") for h in halfwords))])


def read_system_tb_dump(path) -> Memory:
    """The RTL testbench's memory dump: ``@<hex address>`` lines, each followed by
    lines of hex bytes (8 per line) that continue from that address."""
    segments: list[tuple[int, bytearray]] = []
    unknown: list[int] = []
    cur, base = None, 0
    with open(path, "r", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("//"):
                continue
            if line.startswith("@"):
                cur, base = bytearray(), int(line[1:], 16)
                segments.append((base, cur))
                continue
            if cur is None:
                raise ValueError(f"{path}: data before the first @address line")
            digits = line.replace(" ", "")
            if "x" in digits or "X" in digits or "z" in digits or "Z" in digits:
                # an undriven byte: keep the position (it reads as 0) so no check can pass on it
                for i in range(0, len(digits) - 1, 2):
                    pair = digits[i:i + 2]
                    if any(c in "xXzZ" for c in pair):
                        unknown.append(base + len(cur))
                        cur.append(0)
                    else:
                        cur.append(int(pair, 16))
            else:
                cur += bytes.fromhex(digits)
    return Memory(segments, unknown)


def halfwords(raw: bytes) -> list[int]:
    return [raw[i] | (raw[i + 1] << 8) for i in range(0, len(raw) - 1, 2)]


def _tile_dims(shape) -> tuple[int, int, int]:
    logical = tuple(int(v) for v in shape)
    full = (1, logical[0]) if len(logical) == 1 else logical if logical else (1, 1)
    height, width = full[-2:]
    planes = 1
    for v in full[:-2]:
        planes *= v
    return planes, height, width


def tile32_bytes(shape) -> int:
    planes, height, width = _tile_dims(shape)
    return planes * -(-height // TILE) * -(-width // TILE) * TILE_BYTES


def read_tile32(mem: Memory, address: int, shape) -> list[int]:
    """Logical bf16 bit patterns (C order) of a tensor stored in the tile32 layout."""
    planes, height, width = _tile_dims(shape)
    out = [0] * (planes * height * width)
    at = address
    for plane in range(planes):
        for y in range(0, height, TILE):
            for x in range(0, width, TILE):
                raw = mem.read(at, TILE_BYTES)
                for i in range(min(TILE, height - y)):
                    row = (plane * height + y + i) * width + x
                    for j in range(min(TILE, width - x)):
                        off = (i * TILE + j) * 2
                        out[row + j] = raw[off] | (raw[off + 1] << 8)
                at += TILE_BYTES
    return out


def write_tile32(values, shape) -> bytes:
    """Inverse of :func:`read_tile32` (padding is zero)."""
    planes, height, width = _tile_dims(shape)
    if len(values) != planes * height * width:
        raise ValueError("value count does not match the shape")
    out = bytearray()
    for plane in range(planes):
        for y in range(0, height, TILE):
            for x in range(0, width, TILE):
                tile = bytearray(TILE_BYTES)
                for i in range(min(TILE, height - y)):
                    row = (plane * height + y + i) * width + x
                    for j in range(min(TILE, width - x)):
                        tile[(i * TILE + j) * 2:(i * TILE + j) * 2 + 2] = int(values[row + j]).to_bytes(2, "little")
                out += tile
    return bytes(out)


def read_flat(mem: Memory, address: int, n: int) -> list[int]:
    """``n`` consecutive little-endian bf16 halfwords."""
    return halfwords(mem.read(address, 2 * n))


def region_bytes(layout: str, shape) -> int:
    """Bytes of the DRAM region one tensor occupies."""
    if layout == "tile32-bf16":
        return tile32_bytes(shape)
    n = 1
    for v in shape:
        n *= int(v)
    return 2 * n


def read_tensor(mem: Memory, layout: str, address: int, shape) -> tuple[list[int], list[int]]:
    """(logical bf16 values, raw DRAM halfwords of the region) for one tensor."""
    if layout == "tile32-bf16":
        return read_tile32(mem, address, shape), halfwords(mem.read(address, tile32_bytes(shape)))
    if layout == "flat-bf16":
        n = 1
        for v in shape:
            n *= int(v)
        flat = read_flat(mem, address, n)
        return flat, list(flat)
    raise ValueError(f"unknown tensor layout {layout!r}")


# --------------------------------------------------------------------------- #
# files and checks
# --------------------------------------------------------------------------- #
def load(path) -> dict:
    data = json.loads(Path(path).read_text())
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: not an {FORMAT} file")
    if data.get("layout") not in LAYOUTS:
        raise ValueError(f"{path}: unknown layout {data.get('layout')!r}")
    return data


def tensor_file(program_sha256, layout: str, source: str, tensors: list, output=None) -> dict:
    return {"format": FORMAT, "program_sha256": program_sha256, "layout": layout, "source": source,
            "output": output if output is not None else (tensors[-1]["node"] if tensors else None),
            "tensors": tensors}


def from_memory(mem: Memory, reference: dict, source: str, program_sha256=None) -> dict:
    """Read every tensor the reference lists (address, shape, layout) out of a memory image."""
    out = []
    for t in reference["tensors"]:
        logical, raw = read_tensor(mem, reference["layout"], t["address"], t["shape"])
        row = {"node": t["node"], "operation": t.get("operation"), "address": t["address"],
               "shape": t["shape"], "bf16": logical, "dram_bf16": raw}
        x = mem.unknown_in(t["address"], region_bytes(reference["layout"], t["shape"]))
        if x:
            row["unknown_bytes"] = x
        out.append(row)
    return tensor_file(program_sha256 or reference.get("program_sha256"), reference["layout"], source, out,
                       reference.get("output"))


def layout_disagreements(data: dict) -> list[str]:
    """Nodes whose logical ``bf16`` values are not what this module's layout reader
    decodes from the node's own ``dram_bf16``. Empty for a consistent file; used to
    check the tile reader against the upstream reader on real simulator output."""
    bad = []
    for t in data["tensors"]:
        if "dram_bf16" not in t:
            continue
        mem = Memory.from_halfwords(t["address"], t["dram_bf16"])
        try:
            logical, _ = read_tensor(mem, data["layout"], t["address"], t["shape"])
        except KeyError:
            logical = None
        if logical != t["bf16"]:
            bad.append(t["node"])
    return bad


def unknown_bytes(data: dict) -> dict:
    """node -> count of unknown (``x``) bytes, for the nodes that have any."""
    return {t["node"]: t["unknown_bytes"] for t in data["tensors"] if t.get("unknown_bytes")}


def inconsistent_nodes(data: dict) -> list[str]:
    """Nodes whose logical values contradict their own raw region (see :func:`layout_disagreements`)."""
    return layout_disagreements(data)


def shape_elements(shape) -> int:
    n = 1
    for v in shape or ():
        n *= int(v)
    return n


def check_against_reference(actual: dict, reference: dict, atol: float, rtol: float) -> dict:
    """Per-node tolerance check of a leg's tensors against expected values.

    Returns ``{verdict, reason, nodes_total, nodes_passed, failing_nodes, final_cosine,
    elements_compared, per_node}``. Elements are counted: a node passes only when at
    least one element was compared and every one is inside the tolerance. A node fails
    when it is missing from ``actual``, of a different size, has unknown (``x``) bytes
    in its region, or when its reference holds no element or not as many as its shape
    says. When no element at all was compared and the cause is the reference (it lists
    no tensor, or none of its tensors holds an element), the verdict is ``not_checked``:
    nothing was compared, so nothing passed and nothing failed."""
    blank = {"nodes_total": 0, "nodes_passed": 0, "failing_nodes": [], "final_cosine": None,
             "elements_compared": 0, "per_node": []}
    if not reference["tensors"]:
        return {"verdict": "not_checked", "reason": "the reference lists no tensor", **blank}
    by_node = {t["node"]: t for t in actual["tensors"]}
    per_node, failing, bad_reference = [], [], []
    compared = 0
    for ref in reference["tensors"]:
        got = by_node.get(ref["node"])
        want = ref.get("bf16") or []
        n, worst, why = 0, None, None
        if not want:
            bad, why = 0, "the reference holds no element"
            bad_reference.append(ref["node"])
        elif ref.get("shape") is not None and len(want) != shape_elements(ref["shape"]):
            bad, why = len(want), f"the reference holds {len(want)} element(s), its shape says {shape_elements(ref['shape'])}"
            bad_reference.append(ref["node"])
        elif got is None:
            bad, why = len(want), "not in the leg's tensors"
        elif len(got.get("bf16") or []) != len(want):
            bad, why = len(want), f"{len(got.get('bf16') or [])} element(s), the reference has {len(want)}"
        elif got.get("unknown_bytes"):
            bad, why = len(want), "unknown 'x' bytes in the region"      # undriven memory is not a value
        else:
            bad, worst, n = 0, 0.0, len(want)
            for a, e in zip(got["bf16"], want):
                if not within_tolerance(a, e, atol, rtol):
                    bad += 1
                fa, fe = bits_to_float(a), bits_to_float(e)
                if not (math.isnan(fa) or math.isnan(fe) or math.isinf(fa) or math.isinf(fe)):
                    worst = max(worst, abs(fa - fe))
        compared += n
        passed = n > 0 and bad == 0
        per_node.append({"node": ref["node"], "passed": passed, "elements_compared": n, "elements_outside": bad,
                         "max_abs": worst, "reason": why})
        if not passed:
            failing.append(ref["node"])
    if compared == 0 and len(bad_reference) == len(reference["tensors"]):
        return {"verdict": "not_checked", **blank, "nodes_total": len(per_node), "failing_nodes": [],
                "per_node": per_node,
                "reason": "no element was compared: no reference tensor holds usable values ("
                          + ", ".join(bad_reference[:6]) + (" ..." if len(bad_reference) > 6 else "") + ")"}
    final = reference.get("output") or (reference["tensors"][-1]["node"] if reference["tensors"] else None)
    cos = None
    if final in by_node:
        ref_final = next((t for t in reference["tensors"] if t["node"] == final), None)
        if ref_final is not None:
            cos = cosine(by_node[final].get("bf16") or [], ref_final.get("bf16") or [])
    x = {n: c for n, c in unknown_bytes(actual).items() if n in failing}
    reason = None
    if failing:
        outside = [r["node"] for r in per_node if not r["passed"] and r["reason"] is None]
        other = [f"{r['node']} ({r['reason']})" for r in per_node if not r["passed"] and r["reason"] is not None
                 and not r["reason"].startswith("unknown 'x'")]
        xs = [r["node"] for r in per_node if not r["passed"] and (r["reason"] or "").startswith("unknown 'x'")]
        parts = []
        if outside or xs:
            parts.append("outside tolerance: " + ", ".join(outside + xs))
        if other:
            parts.append("not compared: " + ", ".join(other))
        reason = "; ".join(parts)
        if x:
            reason += " (unknown 'x' bytes in the dump: " + ", ".join(f"{n} {c}" for n, c in x.items()) + ")"
    return {"verdict": "pass" if not failing else "fail", "reason": reason, "nodes_total": len(per_node),
            "nodes_passed": len(per_node) - len(failing), "failing_nodes": failing, "final_cosine": cos,
            "elements_compared": compared, "per_node": per_node}
