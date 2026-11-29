#!/usr/bin/env bash
# Run the full baseline set through bench/run_benchmark.py and rebuild the workbook.
# Usage: bench/run_all_baselines.sh [SEED]   (default seed 42)
# Each run lands in <out root>/<model>__<tag>__<timestamp>/ with provenance.
#   BASELINE_OUT_ROOT   output root (default docs/baselines)
#   BASELINE_XLSX       workbook path (default output/Atalla_Benchmarking_Workbook.xlsx)
#   BASELINE_SETS       space-separated subsets to run: core sched packetizer (default: all three)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SEED="${1:-42}"
PY="${ATALLA_PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
PY="${PY:-$HOME/.venvs/atalla/bin/python}"
[ -x "$PY" ] || PY=python3
cd "$REPO"

# run_graph.py enforces the strict end-to-end gate by default (exit 1 on a miss), so
# every baseline below is a strict run; the --strict-end extra-args are redundant
# and kept only so run ids / tags stay comparable with the 2026-11-04 set.
# `set -e` stops the script at the first baseline that fails the gate.
OUT_ROOT="${BASELINE_OUT_ROOT:-$REPO/docs/baselines}"
XLSX="${BASELINE_XLSX:-$REPO/output/Atalla_Benchmarking_Workbook.xlsx}"
SETS="${BASELINE_SETS:-core sched packetizer}"
# The in-process packetizer import must come from the in-tree compiler, not from
# whatever checkout the venv's editable ppci points at.
export PYTHONPATH="$REPO/aihw-ppci-compiler${PYTHONPATH:+:$PYTHONPATH}"
run() { echo "== $*"; "$PY" bench/run_benchmark.py --seed "$SEED" --out-root "$OUT_ROOT" "$@"; }
has() { case " $SETS " in *" $1 "*) return 0;; esac; return 1; }

if has core; then
run --model basic           --tag strict-chained        --extra-args="--strict-end"
run --model layernorm_smoke --tag strict-chained        --extra-args="--strict-end"
run --model alexnet_small   --tag scale0.01-chained     --scale 0.01
run --model vit_micro       --tag default-sdpa-chained
run --model vit_micro       --tag flash-trial-chained   --env ATALLA_SDPA_FLASH=1
run --model gpt2_mlp        --tag chained
run --model gpt2_mlp        --tag gelu-emulator-chained --env ATALLA_GELU_KERNEL=tanh
run --model gpt2_attn       --tag chained
run --model gpt2_block      --tag chained
run --model gpt2_block      --tag gelu-emulator-chained --env ATALLA_GELU_KERNEL=tanh
fi

# GEMM schedule comparison (docs/gemm_schedule_cycle_study.md): the four GEMM-heavy models
# under each ATALLA_GEMM_SCHEDULE value.
if has sched; then
for sched in baseline double_buffer weight_stationary auto; do
    run --model basic         --tag "sched-$sched" --env "ATALLA_GEMM_SCHEDULE=$sched"
    run --model alexnet_small --tag "sched-$sched" --scale 0.01 --env "ATALLA_GEMM_SCHEDULE=$sched"
    run --model gpt2_attn     --tag "sched-$sched" --env "ATALLA_GEMM_SCHEDULE=$sched"
    run --model gpt2_block    --tag "sched-$sched" --env "ATALLA_GEMM_SCHEDULE=$sched"
done
fi

# Same seven default configs scheduled by the compiler's packetizer: these packets pass the
# compiler's ci/packet_legality.py; the legacy-packetizer rows above do not
# (docs/experiments/pin_bump_2026-11-29.md).
if has packetizer; then
run --model basic           --tag compiler-packetizer --env ATALLA_PACKETIZER=compiler
run --model layernorm_smoke --tag compiler-packetizer --env ATALLA_PACKETIZER=compiler
run --model alexnet_small   --tag compiler-packetizer --scale 0.01 --env ATALLA_PACKETIZER=compiler
run --model vit_micro       --tag compiler-packetizer --env ATALLA_PACKETIZER=compiler
run --model gpt2_mlp        --tag compiler-packetizer --env ATALLA_PACKETIZER=compiler
run --model gpt2_attn       --tag compiler-packetizer --env ATALLA_PACKETIZER=compiler
run --model gpt2_block      --tag compiler-packetizer --env ATALLA_PACKETIZER=compiler
fi

"$PY" bench/build_workbook.py --baselines "$OUT_ROOT" --xlsx "$XLSX" --readme "$OUT_ROOT/README.md"
echo "Workbook: $XLSX ; table: $OUT_ROOT/README.md"
