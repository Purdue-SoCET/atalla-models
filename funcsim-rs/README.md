# funcsim-rs

Rust port of the Atalla functional simulator (`functional_sim/`). It reads the
same `.in` files and writes the same eight dump files in the same text formats,
so its output can be compared to the Python simulator with `cmp`.

## Build

Needs a Rust toolchain (no crate dependencies).

```bash
cd funcsim-rs && cargo build --release
```

## Run

```bash
target/release/atalla-funcsim --input kernel.in --out-prefix out/kernel --graph-stack
```

`--graph-stack` sets `x2`/`x33` the way `atalla-graph/run_graph.py` does; without
it they stay 0, as in `functional_sim/run.py`. `--no-dump` skips the output
files and prints only packets, instructions and packets per second.

From the graph pipeline, opt in with an environment variable:

```bash
ATALLA_FUNCSIM_RS=1 python run_graph.py --model gpt2_block --mode validate
```

`run_graph.py` then calls the binary per node and reads memory and perf counters
back from its dumps. Unset, the Python simulator is used as before.

## How it is checked

- `compare.py` runs each `.in` on both simulators and compares all eight output
  files (`mem`, `perf`, `inst`, `sregs`, `vregs`, `mregs`, `sp0`, `sp1`) byte for byte.
- `fuzz.py` generates random programs that use every opcode and does the same.
  Programs on which the Python simulator raises are skipped; a program Python
  rejects but Rust completes counts as a failure.

## Where it copies Python on purpose

The port reproduces the Python model's behaviour even where it is surprising;
each case is marked `Python:` in `src/sim.rs`. The main ones:

- Branches compare registers as unsigned 32-bit words.
- `gemm.vv` sums each dot product with two fused multiply-add accumulators
  (even and odd k). That is the order NumPy's BLAS uses on Apple silicon; a
  different BLAS can round a near-tie to the neighbouring BF16 value.
- `expi.vi` computes `exp` in double precision and rounds; NumPy's float32
  `exp` could differ in a near-tie.
- Mask compares fill unmasked lanes from the old predicate register in
  reversed bit order.
- Values that pass through a Python float (DMA loads and stores, `vmov.vts`,
  vector-scalar operands) have signalling NaNs quieted.
- Conditions on which Python raises (division by zero, BF16 scalar overflow,
  float-to-int of NaN or out-of-range values, bad shift counts) are errors.

Known difference: when one `gemm.vv` dot product mixes several NaN and
infinity inputs, both simulators return NaN but the NaN's payload bits can
differ (1 random program in 350 hit this). Finite results are unaffected.

Not ported: the `FUNCTIONAL_SIM_GEMM_TRACE` and `FUNCTIONAL_SIM_HOTPATH_TRACE`
trace outputs, and `--debug` printing.
