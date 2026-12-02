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
unset ATALLA_PACKETIZER   # the default rows must use the default packetizer
PY="${ATALLA_PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
PY="${PY:-$HOME/.venvs/atalla/bin/python}"
[ -x "$PY" ] || PY=python3
cd "$REPO"

# run_graph.py enforces the strict end-to-end gate by default (exit 1 on a miss), so
# every baseline below is a strict run; the --strict-end extra-args are redundant
# and kept only so run ids / tags stay comparable with the 2026-11-04 set.
# Packet legality is part of the strict gate: the default packetizer is the compiler's
# (ATALLA_PACKETIZER unset), every image is audited, a violating row fails the run.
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

# Packetizer comparison on the seven default configs. The rows above use the default
# packetizer (compiler: RTL-legal, audited, a violation fails the run). These add
#   legacy-packetizer    functional_sim schedule_program, the default before 2026-11-29;
#                        NOT RTL-legal, recorded with packet_rtl_legal=false
#   compact-packetizer   compiler packets without the all-NOP latency-stall rows; RTL-legal
# (docs/packet_legality.md).
if has packetizer; then
for pk in legacy compiler-compact; do
    tag="${pk#compiler-}-packetizer"
    run --model basic           --tag "$tag" --env "ATALLA_PACKETIZER=$pk"
    run --model layernorm_smoke --tag "$tag" --env "ATALLA_PACKETIZER=$pk"
    run --model alexnet_small   --tag "$tag" --scale 0.01 --env "ATALLA_PACKETIZER=$pk"
    run --model vit_micro       --tag "$tag" --env "ATALLA_PACKETIZER=$pk"
    run --model gpt2_mlp        --tag "$tag" --env "ATALLA_PACKETIZER=$pk"
    run --model gpt2_attn       --tag "$tag" --env "ATALLA_PACKETIZER=$pk"
    run --model gpt2_block      --tag "$tag" --env "ATALLA_PACKETIZER=$pk"
done
fi

"$PY" bench/build_workbook.py --baselines "$OUT_ROOT" --xlsx "$XLSX" --readme "$OUT_ROOT/README.md"
echo "Workbook: $XLSX ; table: $OUT_ROOT/README.md"
