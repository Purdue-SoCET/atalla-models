from __future__ import annotations

import json

from bench.harness import paths_mlir, targets_cycle, targets_rtl
from bench.harness.config import load

RTL_LOG = """[system_tb] Loading HEX file: /out/prog.hex
[system_tb] DRAM init done at 49000
[system_tb] Image loaded at 66620000; starting the core
[system_tb] Halted and flushed after 40823 cycles
[system_tb] Memory dumped to /out/rtl.dump
- /work/obj_dir/system_vl/patch/system_tb.sv:236: Verilog $finish
AXI: 2917 AR, 23336 R beats, 2248 AW, 17984 W beats, 2248 B
AXI bursts by master: SP0-3 AR 384/224/0/0 AW 192/96/0/0, D$ AR 1985 AW 1960, I$ AR 324
- S i m u l a t i o n   R e p o r t: Verilator 5.028 2024-08-21
- Verilator: $finish at 199us; walltime 17.888 s; speed 11.147 us/s
"""


def test_run_kernel_cycle_line():
    assert targets_cycle.parse_cycles("out/matmul.in: 4712 cycles (0.4 s)\n") == 4712
    assert targets_cycle.parse_cycles("warming\nx.in: 12 cycles (0.0 s)\nx.in: 936 cycles (0.1 s)\n") == 936
    assert targets_cycle.parse_cycles("Traceback ...\nPacketContractError: two ALU ops in one packet\n") is None
    assert "PacketContractError" in targets_cycle.failure_message(
        "Traceback (most recent call last):\n  File x\nPacketContractError: two ALU ops in one packet\n")
    assert targets_cycle.failure_message("") == "no output"


def test_rtl_log_parser():
    p = targets_rtl.parse_log(RTL_LOG)
    assert p["cycles"] == 40823 and p["timed_out"] is False and p["axi_model_error"] is False
    assert p["verilator_wall_s"] == 17.888 and p["verilator"] == "5.028"
    assert p["axi_summary"] == "AXI: 2917 AR, 23336 R beats, 2248 AW, 17984 W beats, 2248 B"
    assert p["axi_by_master"].startswith("AXI bursts by master: SP0-3 AR 384/224/0/0")
    t = targets_rtl.parse_log("[system_tb] TIMEOUT after 20000000 cycles\n- Verilator: walltime 3.5 s;\n")
    assert t["cycles"] is None and t["timed_out"] is True and t["verilator_wall_s"] == 3.5
    e = targets_rtl.parse_log("AXI MODEL ERROR: write beyond memory at 0x80000\n")
    assert e["axi_model_error"] is True and e["cycles"] is None


def test_ranges_fit_check():
    basic = targets_rtl.parse_ranges("00000000 00000040\n00001000 00006300\n00080000 00089640\n")
    assert basic == [(0, 0x40), (0x1000, 0x6300), (0x80000, 0x89640)] and targets_rtl.fits(basic)
    assert targets_rtl.fits([(0x80000, 0x1F0000)])                       # may end exactly at the stack base
    assert not targets_rtl.fits([(0x80000, 0x1F0040)]) and not targets_rtl.fits([])
    assert targets_rtl.STACK_RANGE == "001f0000 00200000"


def test_docker_command_mounts_the_rtl_tree_read_only_and_names_its_own_container(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('[checkouts]\nrtl = "/rtl/tree"\n[rtl]\ndocker_image = "img:1"\nbinary = "obj/Vtb"\n')
    cfg = load(config_file=f, env={}, repo_root=tmp_path)
    name = targets_rtl.container_name()
    cmd = targets_rtl.docker_command(cfg, tmp_path / "leg", 123, name)
    assert cmd[:3] == ["docker", "run", "--rm"] and cmd[cmd.index("--name") + 1] == name
    assert name.startswith("atalla-bench-rtl-") and name.rsplit("-", 1)[1].isdigit()
    assert cmd[cmd.index("--stop-timeout") + 1] == "1"
    assert "/rtl/tree:/rtl:ro" in cmd and f"{tmp_path / 'leg'}:/out" in cmd and "img:1" in cmd
    assert cmd[-1] == "/rtl/obj/Vtb +memfile=/out/prog.hex +dumpfile=/out/rtl.dump +ranges=/out/prog.ranges +timeout=123"
    assert "pull" not in cmd and "build" not in cmd


def test_mlir_report_ingest_from_a_synthetic_summary(tmp_path):
    summary = {"model": "x.mlir", "kernels": "accel", "runs": [
        {"backend": "functional", "status": 0, "cycles": None, "dynamic_packets": 9236, "passed": True,
         "outputs": [{"index": 0, "elements": 6, "host_bit_mismatches": 0, "golden_bit_mismatches": 0}]},
        {"backend": "cycle-accurate", "status": 0, "cycles": 30499, "dynamic_packets": None, "passed": False,
         "outputs": [{"index": 0, "elements": 6, "host_bit_mismatches": 1, "golden_bit_mismatches": None}]},
        {"backend": "cycle-accurate", "status": 3, "cycles": None, "dynamic_packets": None, "passed": None,
         "outputs": []}]}
    p = tmp_path / "summary_accel.json"
    p.write_text(json.dumps(summary))
    runs = json.loads(p.read_text())["runs"]
    f = paths_mlir.summary_from_report(runs[0], "fsim")
    assert f == {"ran": True, "count": 9236, "passed": True, "reason": None,
                 "detail": "output 0: host mismatches 0/6, golden mismatches 0",
                 "outputs_total": 1, "outputs_passed": 1, "elements_compared": 6}
    c = paths_mlir.summary_from_report(runs[1], "cycle")
    # a FAIL from run_model.py stays a FAIL: the leg ran, the verdict is passed through
    assert c["ran"] is True and c["count"] == 30499 and c["passed"] is False
    assert c["detail"] == "output 0: host mismatches 1/6"
    assert (c["outputs_total"], c["outputs_passed"], c["elements_compared"]) == (1, 0, 6)
    x = paths_mlir.summary_from_report(runs[2], "cycle")
    assert x["ran"] is False and "status 3" in x["reason"] and x["passed"] is None
    assert (x["outputs_total"], x["elements_compared"]) == (0, 0)
    assert paths_mlir._backend(("fsim", "cycle", "rtl")) == "both" and paths_mlir._backend(("cycle",)) == "cycle-accurate"
    assert paths_mlir._backend(("rtl",)) == "functional"       # only to obtain output.elf; never --emit-only
