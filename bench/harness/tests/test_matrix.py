from __future__ import annotations

import re
from pathlib import Path

from bench import harness  # noqa: F401  (registers the real adapters)
from bench.harness import config as hconfig, matrix, models

from harness_fakes import fake_runner

REPO_ROOT = Path(__file__).resolve().parents[3]


def documented_matrix() -> dict:
    """(path, target) -> level from the table between the support-matrix markers of docs/HARNESS.md."""
    doc = (REPO_ROOT / "docs" / "HARNESS.md").read_text()
    m = re.search(r"<!-- support-matrix-begin -->(.*?)<!-- support-matrix-end -->", doc, re.S)
    assert m, "support-matrix markers missing from docs/HARNESS.md"
    out = {}
    for line in m.group(1).splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0] in matrix.PATHS and cells[1] in matrix.TARGETS:
            out[(cells[0], cells[1])] = cells[2].split()[0]
    return out


def test_static_table_equals_the_documented_one():
    assert {k: v["level"] for k, v in matrix.STATIC.items()} == documented_matrix()
    assert set(matrix.STATIC) == {(p, t) for p in matrix.PATHS for t in matrix.TARGETS}
    assert matrix.level("fx", "rtl") == "unsupported" and matrix.level("fx", "cycle") == "experimental"
    assert all(matrix.level("mlir", t) == "experimental" for t in matrix.TARGETS)
    assert all(matrix.level("elf", t) == "supported" for t in matrix.TARGETS)
    doc = (REPO_ROOT / "docs" / "HARNESS.md").read_text()
    for item, _ in matrix.NOT_IN_V1:
        assert item in doc, f"docs/HARNESS.md does not list the v1 gap {item!r}"


def fake_tree(tmp_path) -> hconfig.Config:
    """Checkouts that satisfy every probe, made of empty files in tmp_path."""
    repo = tmp_path / "repo"
    for rel in ("atalla-graph/run_graph.py", "cycle_sim/run_in_image.py", "aihw-ppci-compiler/atalla_cc/x",
                "functional_sim/src/x"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("")
    inf = tmp_path / "atalla-inference"
    for rel in ("build_model.py", "verify_model.py", "aihw-ppci-compiler/x", "atalla-kernels/x",
                "atalla-functional-sim/x", "atalla-sim/tools/run_kernel.py", "atalla-sim/src/scheduler/elf.py"):
        (inf / rel).parent.mkdir(parents=True, exist_ok=True)
        (inf / rel).write_text("")
    (inf / "atalla-graph").mkdir()
    (inf / "atalla-graph" / "run_schedule.py").write_text('MODEL_NAMES = ("basic", "alexnet_small")\n')
    rtl = tmp_path / "rtl"
    for rel in ("tb/elf/elf2mem.py", "obj_dir/system_vl/obj/Vsystem_tb"):
        (rtl / rel).parent.mkdir(parents=True, exist_ok=True)
        (rtl / rel).write_text("")
    script = rtl / "tb/unit/memory/axi_adapters/run_system_verilator.sh"
    script.parent.mkdir(parents=True)
    script.write_text("MEM_BYTES = 1 << 22\n")
    mlir = tmp_path / "mlir"
    for rel in ("scripts/atalla-run.sh", ".venv/bin/python", "install/bin/atalla-graph", ".toolchain/x",
                models.MLIR_FIXTURES["mlp_pytorch_fixture"]["file"],
                models.MLIR_FIXTURES["mlp_pytorch_fixture"]["inputs"],
                models.MLIR_FIXTURES["mlp_pytorch_fixture"]["expected"]):
        (mlir / rel).parent.mkdir(parents=True, exist_ok=True)
        (mlir / rel).write_text("")
    f = tmp_path / "c.toml"
    f.write_text(f'[checkouts]\natalla_inference = "{inf}"\nrtl = "{rtl}"\nmlir = "{mlir}"\n')
    cfg = hconfig.load(config_file=f, env={}, repo_root=repo)
    cfg.runner = fake_runner()                    # every probe command "succeeds"
    return cfg


def by(rows):
    return {(r["model"], r["path"], r["target"]): r for r in rows}


def test_availability_flips_with_the_checkouts(tmp_path):
    cfg = fake_tree(tmp_path)
    rows = by(matrix.rows(cfg))
    assert rows[("basic", "fx", "fsim")]["available"] and rows[("basic", "fx", "cycle")]["available"]
    assert rows[("basic", "elf", "fsim")]["available"] and rows[("basic", "elf", "rtl")]["available"]
    assert rows[("mlp_pytorch_fixture", "mlir", "cycle")]["available"]
    # ELF model list is parsed from the checkout: a main checkout lists two models
    g = rows[("gpt2_block", "elf", "cycle")]
    assert g["level"] == "supported" and not g["available"]
    assert "lists only basic, alexnet_small" in g["reason"] and "feat/transformer-blocks" in g["reason"]
    # statically unsupported rows carry the reason and are never available
    assert not rows[("basic", "fx", "rtl")]["available"] and "never been loaded on the RTL" in rows[("basic", "fx", "rtl")]["reason"]
    assert rows[("gpt2_block", "mlir", "fsim")]["level"] == "unsupported"
    assert "torch-mlir" in rows[("gpt2_block", "mlir", "fsim")]["reason"]
    assert rows[("mlp_pytorch_fixture", "fx", "fsim")]["level"] == "unsupported"

    # nothing configured: only the in-repo FX path needs no external checkout, and here it has none either.
    # The repository sits in a directory of its own, so discovery finds no sibling checkout.
    empty = hconfig.load(config_file="/dev/null", env={}, repo_root=tmp_path / "empty" / "nowhere")
    empty.runner = fake_runner(rc=1)
    rows = by(matrix.rows(empty))
    assert not any(r["available"] for r in rows.values())
    assert "not configured" in rows[("basic", "elf", "cycle")]["reason"]
    # a module probe that fails without naming a module still says which modules were asked for
    assert "torch, numpy" in rows[("basic", "fx", "fsim")]["reason"] and "?" not in rows[("basic", "fx", "fsim")]["reason"]
    assert rows[("basic", "elf", "cycle")]["level"] == "supported"      # supported, not available here

    # docker missing: the RTL rows flip, the others do not
    cfg2 = fake_tree(tmp_path / "second")
    cfg2.runner = fake_runner(rc=1)
    rows = by(matrix.rows(cfg2, model="basic"))
    assert not rows[("basic", "elf", "rtl")]["available"] and "docker" in rows[("basic", "elf", "rtl")]["reason"]
    assert not rows[("basic", "elf", "fsim")]["available"]              # the module probe also fails (rc 1)


def test_an_unavailable_combination_is_never_rendered_as_available(tmp_path):
    empty = hconfig.load(config_file="/dev/null", env={}, repo_root=tmp_path / "empty" / "nowhere")
    empty.runner = fake_runner(rc=1)
    data = matrix.as_json(empty, model="basic")
    text = matrix.render(data)
    lines = [l for l in text.splitlines() if l.startswith("basic ")]
    assert len(lines) == 9 and all(re.search(r"\b(supported|experimental|unsupported)\s+no\b", l) for l in lines)
    assert "Not in v1:" in text and "--program FILE" in text and "cross-checks (opt-in" in text
    assert len(data["not_in_v1"]) == 7


def test_size_arguments_are_refused_on_the_elf_path(tmp_path):
    from bench.harness import adapters
    cfg = fake_tree(tmp_path)
    spec = adapters.RunSpec(model="basic", path="elf", targets=("cycle",), tokens=64)
    s = adapters.combined_support("elf", "cycle", spec, cfg)
    assert s.level == "unsupported" and "only --scale and --seed" in s.reason
    spec = adapters.RunSpec(model="basic", path="fx", targets=("fsim",), tokens=64)
    assert adapters.combined_support("fx", "fsim", spec, cfg).level == "unsupported"
    spec = adapters.RunSpec(model="gpt2_block", path="fx", targets=("fsim",), tokens=64, blocks=2)
    assert adapters.combined_support("fx", "fsim", spec, cfg).usable


def test_a_docker_probe_that_proves_nothing_is_not_reported_as_a_fact(tmp_path):
    """A timeout or a daemon hiccup of `docker image inspect` used to read "not present locally"."""
    from bench.harness import doctor

    def rtl_probes(answers):
        cfg = fake_tree(tmp_path / str(len(list(tmp_path.iterdir()))))
        cfg.runner = lambda cmd, timeout=30.0, env=None, cwd=None: answers.get(" ".join(map(str, cmd[1:3])), (0, ""))
        return {p.name: p for p in doctor.probe_rtl(cfg)}

    image = next(n for n in rtl_probes({}) if n.startswith("docker image "))
    assert rtl_probes({})[image].status == doctor.OK
    p = rtl_probes({"image inspect": (124, "")})[image]
    assert p.status != doctor.OK and "timed out after 10 s (not known whether the image is present)" in p.detail
    assert "not present" not in p.detail
    p = rtl_probes({"image inspect": (1, "\nError response from daemon: No such image: x\nmore\n")})[image]
    assert p.detail == "not found or inspect failed (rc 1): Error response from daemon: No such image: x"
    assert "if it is missing" in p.hint
    d = rtl_probes({"info": (124, "")})
    assert image not in d and "not known whether the daemon is running" in d["docker daemon"].detail
    d = rtl_probes({"info": (1, "Cannot connect to the Docker daemon")})
    assert d["docker daemon"].detail == "the daemon did not answer (rc 1): Cannot connect to the Docker daemon"
