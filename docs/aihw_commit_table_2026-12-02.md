# Atalla repositories: commits in use, Fall 2026 reports

Snapshot of 2026-12-02. Purpose: one place that says which commit of each shared
repository the end-of-semester numbers were taken on, so results from different
teams can be compared. Commits other teams cite are as they stated them; rows
marked "not confirmed" were not stated by the owning team.

All repositories are under `github.itap.purdue.edu/SoCETOrganization` unless noted.

## Shared repositories

| Repository | Owner | Branch tip on 2026-12-02 | Commit to cite | Source |
|---|---|---|---|---|
| `aihw-ppci-compiler` (AtallaCC) | Compilers | `atalla-arch` 7cc42ed7 (2026-11-30) | Compilers' own comparison: baseline 9ce52301 (2026-10-16), current 4830deaa (2026-11-19) | Compilers' result bundle |
| `atalla-functional-sim` | Compilers | `main` d3bff9d (2026-11-11) | d3bff9d | pinned by atalla-inference and atalla-models |
| `atalla-sim` (cycle simulator) | Rafael Pinheiro | `master` a7f2209 (2026-11-25) | release v1.4.0 (2ecab7b); a7f2209 has the same source tree | simulator author |
| `atalla` (RTL) | Integration | `FA26_integration_memory` 5aa52527 (2026-11-29) | 5aa5252; last RTL source change 26ae837 (2026-11-28), later commits are scripts and testbench | Integration |
| `atalla-kernels` | shared (Seth Baird maintains) | `main` 760e389 (2026-11-22) | 760e389 | not confirmed |
| `atalla-inference` (shared ELF path) | Seth Baird | `main` 0707ac4 (2026-11-22) | 0707ac4; pins compiler 4830deaa, functional sim d3bff9d, kernels 760e389, atalla-sim 42245aa | repository submodule pins |
| `atalla-graph` (MLIR graph compiler) | Software Benchmarking (Vihaan) | `main` 7732b2d (2026-10-25) | not settled; work is on `cleanup/atallac-backend` and two stacked PRs | - |
| `atalla-models` (github.com/Purdue-SoCET) | Software Benchmarking | `main` a4bfa93; `close/fa26-final` | `close/fa26-final` (PR 7 to `main`) | - |

## Commits behind the Software Benchmarking team's numbers

| Result group | Compiler | -O | Functional sim | Cycle simulator | RTL |
|---|---|---|---|---|---|
| FX path baselines and size limits (functional simulator) | a9f5d529 | none | d3bff9d | - | - |
| GEMM schedule study, per shape | 351b5fab (sections 1-6), 4830deaa (rerun) | none; -O2 gives wrong output | f159f0d, d3bff9d | 51c7468 (v1.2.0), v1.4.0 | - |
| Shared ELF path profiles (AlexNetSmall, transformer shares) | 4830deaa | -O2 | d3bff9d | 42245aa | - |
| Simulator against RTL | 4830deaa | -O2 | d3bff9d | v1.4.0 | 40b7fcd9 |

Notes:
- 40b7fcd9 contains 26ae837, the last RTL source change. Cycle counts were identical at 40b7fcd9 and 5aa5252 on 14 small programs; AlexNetSmall was run at 40b7fcd9 only.
- a9f5d529 is 32 commits behind the `atalla-arch` tip. Nothing under `ppci/arch/atalla/` differs between the two, and our sources compile to identical assembly without `-O` (checked at assembly level, not re-simulated).
- The transformer rows of the shared ELF path use unmerged branches: atalla-kernels PR 3 and atalla-inference PR 4.
- 42245aa and v1.4.0 give different totals for the same program (AlexNetSmall: 4,772,253 and 4,651,265), so a simulator number is only comparable with an RTL number taken against v1.4.0.

## Not known

- Which atalla-sim commit and `-O` level the Compilers team's cycle numbers use.
- Commits cited by the Vector Core, Memory, Sparsity and Multi-tiling reports.
