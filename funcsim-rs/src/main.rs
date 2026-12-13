//! atalla-funcsim: Rust port of the Atalla functional simulator.
//!
//!   atalla-funcsim --input kernel.in --out-prefix out/kernel --graph-stack
//!
//! Writes `<prefix>_{mem,sregs,vregs,mregs,sp0,sp1,perf,inst}.out` in the same
//! text formats as the Python simulator, so the two can be compared with `cmp`.

mod decode;
mod mem;
mod pyfmt;
mod sim;

use std::time::Instant;

const USAGE: &str = "usage: atalla-funcsim --input FILE.in [--out-prefix PREFIX] [--graph-stack]
                      [--x2 N] [--x33 N] [--max-packets N] [--no-dump] [--quiet]

  --out-prefix PREFIX  write PREFIX_mem.out, _perf.out, _sregs.out, _vregs.out,
                       _mregs.out, _sp0.out, _sp1.out, _inst.out
  --graph-stack        set x2/x33 the way atalla-graph/run_graph.py does
  --x2 N, --x33 N      set the scalar stack pointer / vector spill top directly
  --max-packets N      stop with an error after N packets (default: no limit)
  --no-dump            run and print the summary only";

fn parse_u32(s: &str) -> Result<u32, String> {
    let r = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(h) => u32::from_str_radix(h, 16),
        None => s.parse(),
    };
    r.map_err(|_| format!("bad number: {s}"))
}

fn real_main() -> Result<(), String> {
    let mut input = None;
    let mut prefix = None;
    let (mut graph_stack, mut no_dump, mut quiet) = (false, false, false);
    let (mut x2, mut x33) = (None, None);
    let mut max_packets = u64::MAX;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match a.as_str() {
            "--input" | "--input_file" => input = Some(val("--input")?),
            "--out-prefix" => prefix = Some(val("--out-prefix")?),
            "--graph-stack" => graph_stack = true,
            "--x2" => x2 = Some(parse_u32(&val("--x2")?)?),
            "--x33" => x33 = Some(parse_u32(&val("--x33")?)?),
            "--max-packets" => {
                max_packets = val("--max-packets")?.parse().map_err(|_| "bad --max-packets".to_string())?
            }
            "--no-dump" => no_dump = true,
            "--quiet" => quiet = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}\n{USAGE}")),
        }
    }
    let input = input.ok_or(format!("--input is required\n{USAGE}"))?;

    let t0 = Instant::now();
    let memory = mem::Memory::load(&input)?;
    let mut sim = sim::Sim::new(memory);
    if graph_stack {
        sim.graph_stack();
    }
    if let Some(v) = x2 {
        sim.sw(2, v);
    }
    if let Some(v) = x33 {
        sim.sw(33, v);
    }
    let t_load = t0.elapsed();

    let t1 = Instant::now();
    let result = sim.run(max_packets);
    let t_run = t1.elapsed().as_secs_f64();
    let packets = sim.c.packets_executed;

    if !quiet {
        eprintln!(
            "packets {}  instructions {}  load {:.3}s  run {:.3}s  {:.2}M packets/s",
            packets,
            sim.c.asm_instructions,
            t_load.as_secs_f64(),
            t_run,
            packets as f64 / t_run.max(1e-9) / 1e6
        );
    }
    result?;

    if let (Some(p), false) = (prefix, no_dump) {
        if let Some(dir) = std::path::Path::new(&p).parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            }
        }
        let w = |suffix: &str, text: String| {
            std::fs::write(format!("{p}_{suffix}.out"), text).map_err(|e| format!("{p}_{suffix}.out: {e}"))
        };
        w("sregs", sim.sregs_dump())?;
        w("vregs", sim.vregs_dump())?;
        w("mregs", sim.mregs_dump())?;
        w("mem", sim.mem.dump())?;
        w("perf", sim.perf_dump())?;
        w("inst", sim.inst_dump())?;
        w("sp0", sim.scpad_dump(0))?;
        w("sp1", sim.scpad_dump(1))?;
    }
    Ok(())
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
