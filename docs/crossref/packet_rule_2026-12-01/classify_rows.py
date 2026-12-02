import csv, sys, json
from collections import Counter
from pathlib import Path
sys.path.insert(0, "/Users/robertzhang/Documents/GitHub/aihw/sem-close/final/atalla-graph")
from codegen import packet_legality as pl
chk = pl.load_checker()
# spec unit groupings
spec = {}
for row in csv.reader(open("/Users/robertzhang/Downloads/ISA Atalla Scheduler Core Lats Groupings.csv")):
    if len(row) > 3 and row[3].startswith("Unit"):
        spec[row[2].strip()] = row[3].strip()
spec.setdefault("li.s", "Unit 1")  # pseudo for lui/addi
spec.setdefault("jalr", spec.get("jalr.s"))
out_dir = Path(sys.argv[1])
cats = Counter(); mixes = Counter(); rows_total = 0; viol = 0; details = []
for img in sorted(out_dir.glob("*.in")):
    audit = pl.audit_image(img)
    rows_total += audit.get("rows_checked", 0)
    image = chk.memory.Memory(str(img))
    for addr, packet in sorted(image.instr_mem.items()):
        mn = [i["mnemonic"] for i in chk.decode.decode_packet(packet) if i["mnemonic"] != "nop.s"]
        units = [spec.get(m, "vec/other") for m in mn]
        u = Counter(units)
        harness = pl.shared_unit_violations(img) if False else None
        # replicate harness flag via audit messages
        details.append((img.name, addr, mn, units))
    msgs = audit.get("examples", [])
# use harness flags exactly
flagged = []
for img in sorted(out_dir.glob("*.in")):
    rows, msgs = chk.audit_image(img)
    extra = pl.shared_unit_violations(img)
    addrs = set(extra)
    import re
    for m in msgs:
        mm = re.search(r"packet 0x([0-9a-f]+)", m)
        if mm: addrs.add(int(mm.group(1),16))
    image = chk.memory.Memory(str(img))
    for a in sorted(addrs):
        mn = [i["mnemonic"] for i in chk.decode.decode_packet(image.instr_mem[a]) if i["mnemonic"] != "nop.s"]
        units = [spec.get(m, "vec/other:"+m) for m in mn]
        n1 = units.count("Unit 1")
        cat = "two+ Unit-1 ops (spec-illegal)" if n1 >= 2 else "different units only (spec-legal?)"
        cats[cat] += 1
        mixes[(", ".join(sorted(mn)), cat, n1)] += 1
        flagged.append({"image": img.name, "pc": hex(a), "mix": mn, "units": units, "unit1": n1, "rules": extra.get(a, [])})
# all-packet scan: any row with >=2 Unit-1 ops not flagged? or mul/mem combos
allrows = 0; spec_illegal_any = 0; mixed_units_rows = Counter()
for img in sorted(out_dir.glob("*.in")):
    image = chk.memory.Memory(str(img))
    for a, p in image.instr_mem.items():
        allrows += 1
        mn = [i["mnemonic"] for i in chk.decode.decode_packet(p) if i["mnemonic"] != "nop.s"]
        units = [spec.get(m) for m in mn if spec.get(m)]
        c = Counter(units)
        if any(v > 1 for v in c.values()): spec_illegal_any += 1
        if len(c) >= 2: mixed_units_rows[tuple(sorted(c))] += 1
print("images", len(list(out_dir.glob('*.in'))), "rows", allrows, "flagged", len(flagged))
print("categories", dict(cats))
print("rows with any spec unit used >1 (unflagged or flagged):", spec_illegal_any)
print("rows mixing >=2 different scalar units:", sum(mixed_units_rows.values()), dict(mixed_units_rows))
for (m, cat, n1), c in mixes.most_common():
    print(f"{c:4d}  U1={n1}  {m}")
json.dump(flagged, open(out_dir.parent / "flagged_rows.json", "w"), indent=1)
