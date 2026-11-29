#!/usr/bin/env bash
# Sequential (one at a time) rebaseline on upstream heads. Skips runs already complete (summary.json, rc 0).
set -u
W=/Users/robertzhang/Documents/GitHub/aihw/poster-exp/upstream-rebaseline
PY=$HOME/.venvs/atalla-upstream/bin/python
export PATH="$HOME/.venvs/atalla-upstream/bin:$PATH"
OUT=$W/runs-upstream
cd "$W"
run() { model=$1; tag=$2; shift 2
  if ls -d "$OUT/${model}__${tag}__"* >/dev/null 2>&1; then
    for d in "$OUT/${model}__${tag}__"*; do
      if [ -f "$d/summary.json" ]; then echo "SKIP $model $tag ($d)"; return; fi
    done
  fi
  echo "RUN $model $tag $*"
  "$PY" bench/run_benchmark.py --model "$model" --tag "$tag" --seed 42 --out-root "$OUT" --python "$PY" "$@" >"$OUT/.log_${model}__${tag}.txt" 2>&1
  echo "DONE $model $tag rc=$?"
}
run basic strict-chained --extra-args="--strict-end"
run alexnet_small scale0.01-chained --scale 0.01
run vit_micro flash-trial-chained --env ATALLA_SDPA_FLASH=1
run gpt2_mlp gelu-emulator-chained --env ATALLA_GELU_KERNEL=tanh
run gpt2_block gelu-emulator-chained --env ATALLA_GELU_KERNEL=tanh
run gpt2_attn chained
for s in baseline double_buffer; do
  run basic sched-$s --env ATALLA_GEMM_SCHEDULE=$s
  run alexnet_small sched-$s --scale 0.01 --env ATALLA_GEMM_SCHEDULE=$s
  run gpt2_attn sched-$s --env ATALLA_GEMM_SCHEDULE=$s
  run gpt2_block sched-$s --env ATALLA_GEMM_SCHEDULE=$s
done
echo ALLDONE
