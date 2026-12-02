from __future__ import annotations

from bench.harness import targets_cycle, targets_rtl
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
