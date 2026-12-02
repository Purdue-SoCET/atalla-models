## atalla: fix I-type immediate range and C float literal lexing

Branch `fix/addi-imm-rebased` (one commit, `fea1cbd7`) on top of `atalla-arch` `a9f5d529`. It replaces the first commit of the older `fix/addi-imm-range-and-float-literals` branch, which was based on `351b5fab` and no longer applies cleanly.

Both bugs are still present on `atalla-arch` today.

### Bug 1: constants 2048..4095 are folded into a signed 12-bit immediate

`addi_s`, `subi_s`, `andi_s`, `ori_s`, `xori_s`, `muli_s`, `divi_s` and `modi_s` were selected for any constant `< 4096` (26 pattern conditions in `ppci/arch/atalla/instructions.py`). The `imm12` field is signed, so `x + 2048` is encoded as `0x800` and executes as `x - 2048`. Constants below -2048 passed the same check.

Reproduce on `a9f5d529` with `int f(int x) { return x + 2048; }` and `atalla_cc -S`:

| | emitted |
|---|---|
| before | `addi_s x10, x12, 2048` |
| after | `lui_s x9, 16` then `add_s x10, x12, x9` |

In atalla-models this zeroed tiles 1..3 of the multi-tile add kernel (`A_GMEM = A_GMEM + 2048`); atalla-models commit `b6c794e` works around it on the kernel side.

Fix: `fits_imm12()` (`-2048 <= v <= 2047`) gates every I-type immediate pattern. Anything else falls through to the existing register path (`materialize_i32`), which was already correct.

### Bug 2: `1e-05` and `0.5f` do not lex

`lex_number` consumed the exponent marker and `lex_float` then expected it again, so `1e-05` lexed as FLOAT `1e`, `-`, NUMBER. On `a9f5d529`, `float g(void) { return 1e-05; }` fails with `ValueError: could not convert string to float: '1e'`. The `f/F/l/L` suffixes were not lexed at all.

Fix: `lex_float` consumes the exponent, sign and digits itself and accepts an optional suffix; `float_num` strips the suffix. `atalla_c` keeps its single `float` type. `ppci/lang/c` had the same bug and gets the same fix (`f` -> float, `l` -> long double, none -> double).

### Files

9 files, +367 / -54: `ppci/arch/atalla/instructions.py`, `ppci/lang/{atalla_c,c}/{lexer,utils}.py`, `test/arch/test_atalla.py`, `test/lang/c/test_lexer.py`, new `test/lang/test_atalla_c.py`, and one line in `.github/workflows/compiler_validation.yml` adding the new test file to the pytest list.

The only rebase conflict was the import block of `test/arch/test_atalla.py`; it keeps both the tip's argument-order test imports and this change's.

### Tests (local, macOS arm64, Python 3.11, functional_sim `d3bff9d` on `PYTHONPATH`)

| command | `a9f5d529` | this branch |
|---|---|---|
| `python -m unittest test.arch.test_atalla` | not run | 11 tests, OK |
| `pytest test/arch/test_atalla.py test/lang/test_atalla_c.py test/lang/c/test_lexer.py` | not run | 31 passed, 54 subtests passed |
| `pytest test/codegen/test_atalla_packetizer.py test/test_validation_report.py test/codegen/test_atalla_masked.py` (+ `test/lang/test_atalla_c.py` on the branch) | 157 passed | 162 passed |
| `pytest test/arch/test_atalla.py test/lang test/codegen test/test_validation_report.py` | 474 passed, 3 failed, 11 skipped | 484 passed, 3 failed, 11 skipped |

The 3 failures are the same on both: `test/lang/test_python.py::PythonJitLoadingTestCase` (`test_callback`, `test_load_py`, `test_multiple_functions`), `PermissionError: [Errno 13]` from the native JIT loader on this machine. They do not touch Atalla code.

Not run locally: `ci.validation_workflow regression`, `ci.stress`, `test_validation/run_all_validation.py`, `ci.determinism`, and the `functional_sim/tests/unit/*` files in the CI list. CI on the PR will be the first run of those.

### Not included

The second commit of the old branch (`0cdfd24d`, "make codegen deterministic and model call clobbers") is not ported. `atalla-arch` has since landed its own traversal-order work (`7c1c7fcb`), and whether the call-clobber part is still needed was not checked here.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
