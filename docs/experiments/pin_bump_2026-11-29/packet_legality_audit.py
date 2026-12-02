"""Run the compiler's ci/packet_legality.audit_image over emitted .in images.
usage: legality.py <worktree> <run-dir> [<run-dir> ...]"""
import sys, glob, os, collections, re
W = sys.argv[1]
sys.path[:0] = [W, os.path.join(W, "aihw-ppci-compiler")]
from ci.packet_legality import audit_image
import functional_sim.src.misc.packet_checker as pc
print("checker:", pc.__file__, "limits sr/vr/mr:", pc.sr_limit, pc.vr_limit, pc.mr_limit)
for rd in [a.rstrip("/") for a in sys.argv[2:]]:
    rows = 0; viol = []; imgs = sorted(glob.glob(os.path.join(rd, "out", "*.in")) or glob.glob(os.path.join(rd, "*.in")))
    per = {}
    for p in imgs:
        n, errs = audit_image(__import__("pathlib").Path(p)); rows += n; viol += errs; per[os.path.basename(p)] = (n, len(errs))
    kinds = collections.Counter(re.sub(r".*packet 0x[0-9a-f]+: ", "", v).split(": ")[-1] for v in viol)
    print(f"{os.path.basename(rd)}: {len(imgs)} images, {rows} packet rows, {len(viol)} violating rows")
    for k, c in kinds.most_common(4): print("    ", c, "x", k)
    for v in viol[:1]: print("     e.g.", re.sub(r".*/out/", "", v))
    bad = {k: v for k, v in per.items() if v[1]}
    print("     images with violations:", len(bad), "of", len(per))
