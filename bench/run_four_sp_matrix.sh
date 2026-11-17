#!/bin/bash
# Harness matrix for the four_sp experiment: 4 models x 3 GEMM schedules, seed 42,
# functional_sim with SP2/SP3 support (this worktree's submodule).
set -u
WT=/Users/robertzhang/Documents/GitHub/aihw/poster-exp/four-scratchpad
export PATH="$HOME/.venvs/atalla/bin:$PATH"
cd "$WT"
for model in basic gpt2_attn gpt2_block alexnet_small; do
  scale=""; [ "$model" = alexnet_small ] && scale="--scale 0.01"
  for sched in baseline double_buffer four_sp; do
    echo "=== $model $sched $(date +%T)"
    python bench/run_benchmark.py --model $model $scale --seed 42 --tag 4sp-$sched \
      --env ATALLA_GEMM_SCHEDULE=$sched --out-root "$WT/runs" \
      --python $HOME/.venvs/atalla/bin/python --quiet || echo "FAILED $model $sched"
  done
done
echo "=== done $(date +%T)"
