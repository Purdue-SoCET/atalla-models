# Repro: signed count-down loop never terminates on the functional simulator

Found while reversing the GEMM weight loop for the 2026-11-29 pin bump
(`pin_bump_2026-11-29.md`). Minimal source: `signed_branch_countdown_repro.c`.

## Summary

```c
int i = 3;
while (i >= 0) { n = n + 1; i = i - 1; }   /* never exits */
```

* The compiler output is correct. `atalla_cc -S` (aihw-ppci-compiler `atalla-arch` `a9f5d529`) lowers the loop
  test to `blt_s x10, x11, main_block4` (exit when `i < 0`) after `subi_s x10, x10, 1`.
* The functional simulator (`atalla-functional-sim` `main` `d3bff9d`) never takes that branch.
  `ScalarRegisterFile.write` stores `data & 0xFFFFFFFF` (`src/components/scalar_register_file.py`), and the
  `blt.s` / `bge.s` / `bgt.s` handlers compare `sregs.read(rs1)` with `sregs.read(rs2)` directly
  (`src/functional_sim.py`, the `inst['type'] == "BR"` block). After `0 - 1` the register holds `0xFFFFFFFF`,
  which is compared as 4294967295, so `-1 < 0` is false.
* So this is a simulator bug (signed branches compare unsigned), not a compiler bug. It is not new: the old
  pin `f159f0d` behaves the same.
* The unmerged simulator branch `origin/sim-scalar-signed-semantics` (`43f6bc1`; contains `1bb784b` "sim:
  Interpret signed branch operands as int32", based on `main` `d3bff9d`) fixes it.

## Measured (2026-11-29, macOS, Python 3.11.6)

| Simulator | Loop | Result |
|---|---|---|
| `main` `d3bff9d` | `while (i >= 0)` from 3 | no halt after 60 s (killed, rc 142) |
| `main` `d3bff9d` | control: `int i = 4; while (i > 0) { i = i - 1; ... }` | rc 0, `mem[0x100] = 4` |
| old pin `f159f0d` | `while (i >= 0)` from 3 | no halt after 60 s (killed, rc 142) |
| `sim-scalar-signed-semantics` `43f6bc1` | `while (i >= 0)` from 3 | rc 0, `mem[0x100] = 4` |

The same hang reproduces in the real kernel: `atalla-graph/kernels/gemm.py` with
`int wi = tile_sz - 1; while (wi >= 0) { ...; wi = wi - 1; }` makes `run_graph.py --model basic` hang in the
first `matmul` layer (killed after 90 s; the normal run takes about 6 s).

## Commands

From the atalla-models repo root, with `PY=~/.venvs/atalla/bin/python`:

```bash
C=$PWD/aihw-ppci-compiler; SIM=$PWD/functional_sim; O=/tmp/countdown; mkdir -p $O
$PY $C/atalla_cc -S docs/experiments/signed_branch_countdown_repro.c -o $O/r.s
grep -n "blt_s\|subi_s" $O/r.s            # blt_s x10, x11, main_block4 ; subi_s x10, x10, 1
( cd $SIM && PYTHONPATH=$SIM:$C $PY build_compiler.py -i $O/r.s -o $O/r.in >/dev/null \
  && PYTHONPATH=$SIM:$C perl -e 'alarm 60; exec @ARGV' $PY run.py --input_file $O/r.in \
       --output_mem_file $O/mem.out --output_sreg_file $O/sreg.out --output_vreg_file $O/vreg.out \
       --output_mreg_file $O/mreg.out --output_scpad_file0 $O/sp0.out --output_scpad_file1 $O/sp1.out )
echo "rc=$?"                               # 142 = killed by the 60 s alarm
grep "^00000100" $O/mem.out                # expected: 00000100: 00000004
```

## Workaround used in atalla-models

Count down with an unsigned-safe test, the same idiom the compiler's own
`test_validation_kernels/gemm_tiled_baseline.c` uses:

```c
int wi = tile_sz;
while (wi > 0) { wi = wi - 1; /* use wi */ }
```

The counter never goes negative, so the comparison is correct signed or unsigned.

## Ask

For the simulator owners: merge `sim-scalar-signed-semantics` (or an equivalent int32 reinterpretation in the
`blt.s` / `bge.s` / `bgt.s` handlers) and confirm which the RTL implements. If the RTL compares unsigned, the
compiler must not select `blt_s` / `bge_s` for signed C comparisons. Any kernel that compares against a
negative value (not only count-down loops) is affected.
