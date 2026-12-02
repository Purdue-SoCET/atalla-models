from __future__ import annotations

import re
from pathlib import Path

from bench.harness import config as hconfig

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_precedence_env_over_file_over_discovery(tmp_path):
    repo = tmp_path / "repo"
    (repo / "aihw-ppci-compiler").mkdir(parents=True)
    (repo / "aihw-ppci-compiler" / "x").write_text("")           # a populated submodule: discovery
    f = tmp_path / "conf" / "c.toml"
    f.parent.mkdir()
    f.write_text('[checkouts]\nrtl = "../rtl-tree"\natalla_sim = "~/sim"\n[rtl]\ndocker_image = "img:1"\n'
                 '[python]\nelf = "/opt/py"\n')
    c = hconfig.load(config_file=f, env={"ATALLA_RTL_IMAGE": "img:env", "ATALLA_SIM_ROOT": str(tmp_path / "s")},
                     repo_root=repo)
    assert c.get("rtl.docker_image") == "img:env" and c.source("rtl.docker_image") == "env ATALLA_RTL_IMAGE"
    assert c.get("checkouts.atalla_sim") == str(tmp_path / "s")                  # env beats the file
    assert c.path("checkouts.rtl") == tmp_path / "conf" / ".." / "rtl-tree"      # relative to the config file
    assert c.source("checkouts.rtl") == "config file c.toml"
    assert c.get("python.elf") == "/opt/py"
    assert c.get("python.cycle") == c.get("python.default")                      # discovery chain
    assert c.get("checkouts.compiler") == str(repo / "aihw-ppci-compiler")
    assert c.source("checkouts.compiler").startswith("discovery")
    assert c.get("checkouts.functional_sim") is None and c.source("checkouts.functional_sim") == "unset"
    assert c.get("rtl.binary") == hconfig.DEFAULT_RTL_BINARY


def test_tilde_expands_and_dev_null_is_an_empty_config(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('[checkouts]\nmlir = "~/mlir"\n')
    c = hconfig.load(config_file=f, env={}, repo_root=tmp_path)
    assert c.get("checkouts.mlir") == str(Path.home() / "mlir")
    empty = hconfig.load(env={"ATALLA_BENCH_CONFIG": "/dev/null"}, repo_root=tmp_path)
    assert empty.get("checkouts.atalla_inference") is None and empty.get("checkouts.rtl") is None
    assert empty.get("rtl.docker_image") == hconfig.DEFAULT_RTL_IMAGE


def test_explicit_config_wins_over_env_config(tmp_path):
    a, b = tmp_path / "a.toml", tmp_path / "b.toml"
    a.write_text('[rtl]\nbinary = "from-a"\n')
    b.write_text('[rtl]\nbinary = "from-b"\n')
    c = hconfig.load(config_file=a, env={"ATALLA_BENCH_CONFIG": str(b)}, repo_root=tmp_path)
    assert c.get("rtl.binary") == "from-a"


def test_fx_env_exports_the_configured_compiler_and_simulator(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('[checkouts]\ncompiler = "/x/compiler"\nfunctional_sim = "/x/fsim"\n')
    env = hconfig.fx_env(hconfig.load(config_file=f, env={}, repo_root=tmp_path), {"A": "1"})
    assert env["ATALLA_COMPILER_PATH"] == "/x/compiler" and env["ATALLA_SIM_PATH"] == "/x/fsim"
    assert env["A"] == "1" and env["PYTHONDONTWRITEBYTECODE"] == "1"


def test_no_absolute_user_paths_in_committed_harness_files():
    files = list((REPO_ROOT / "bench" / "harness").rglob("*.py"))
    files += [REPO_ROOT / "bench" / "atalla_bench.py", REPO_ROOT / "bench" / "harness.example.toml",
              REPO_ROOT / "docs" / "HARNESS.md"]
    pattern = re.compile("/" + "Users/|/" + "home/")
    bad = [str(f.relative_to(REPO_ROOT)) for f in files if f.is_file() and pattern.search(f.read_text())]
    assert not bad, bad
    for required in ("bench/atalla_bench.py", "bench/harness.example.toml", "docs/HARNESS.md"):
        assert (REPO_ROOT / required).is_file(), required
