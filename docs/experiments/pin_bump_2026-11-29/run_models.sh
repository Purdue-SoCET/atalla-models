#!/usr/bin/env bash
# usage: run7.sh <worktree> <outroot> [extra bench args...]
set -u
W=$1; OUT=$2; shift 2   # W = atalla-models checkout, OUT = output root
PY=$HOME/.venvs/atalla/bin/python
export ATALLA_COMPILER_PATH=$W/aihw-ppci-compiler ATALLA_SIM_PATH=$W/functional_sim PYTHONPATH=$W/aihw-ppci-compiler
mkdir -p "$OUT"
cd "$W"
for m in basic alexnet_small layernorm_smoke vit_micro gpt2_mlp gpt2_attn gpt2_block; do
  sc=""; [ "$m" = alexnet_small ] && sc="--scale 0.01"
  s=$(date +%s)
  $PY bench/run_benchmark.py --model $m --tag strict --seed 42 $sc --extra-args="--strict-end" --out-root "$OUT" --python $PY "$@" > "$OUT/.log_$m.txt" 2>&1
  echo "$m rc=$? $(( $(date +%s)-s ))s"
done
