#!/bin/bash
export PATH="$HOME/.venvs/atalla/bin:$PATH"
cd /Users/robertzhang/Documents/GitHub/aihw/poster-exp/weight-stationary
for m in basic gpt2_attn gpt2_block alexnet_small; do
  sc=""; [ $m = alexnet_small ] && sc="--scale 0.01"
  for s in baseline double_buffer weight_stationary auto; do
    echo "=== $m $s $(date)"
    python bench/run_benchmark.py --model $m $sc --seed 42 --tag sched-$s --env ATALLA_GEMM_SCHEDULE=$s \
      --out-root /Users/robertzhang/Documents/GitHub/aihw/poster-exp/weight-stationary/runs \
      --python $HOME/.venvs/atalla/bin/python > /Users/robertzhang/Documents/GitHub/aihw/poster-exp/ws-scratch/log_${m}_${s}.txt 2>&1
    echo "rc=$?"
  done
done
echo ALLDONE
