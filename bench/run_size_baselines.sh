#!/usr/bin/env bash
# Largest strict-passing model sizes as named, reproducible harness configs
# (docs/size_limits_2026-11-29.md). Each run lands in <out root>/<model>__<tag>__<timestamp>/.
# Usage: bench/run_size_baselines.sh [SEED]            (default seed 42)
#   SIZE_OUT_ROOT   output root (default docs/baselines-size-2026-11-29)
#   SIZE_SETS       space-separated subsets: transformer gpt2_small_width alexnet legal alexnet_legal
#                   (default "transformer alexnet legal"; alexnet_legal is hours of host time)
# Host time on a loaded 11-core laptop, legacy packetizer: transformer set about 15 min,
# alexnet_small scale 1.0 about 45 min. Run the sets in separate shells to parallelise.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SEED="${1:-42}"
PY="${ATALLA_PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
PY="${PY:-$HOME/.venvs/atalla/bin/python}"
[ -x "$PY" ] || PY=python3
cd "$REPO"
OUT_ROOT="${SIZE_OUT_ROOT:-$REPO/docs/baselines-size-2026-11-29}"
SETS="${SIZE_SETS:-transformer alexnet legal}"
export PYTHONPATH="$REPO/aihw-ppci-compiler${PYTHONPATH:+:$PYTHONPATH}"
rc=0
run() { echo "== $*"; "$PY" bench/run_benchmark.py --seed "$SEED" --out-root "$OUT_ROOT" --quiet "$@" || rc=1; }
has() { case " $SETS " in *" $1 "*) return 0;; esac; return 1; }
LEGAL="--env ATALLA_PACKETIZER=compiler"

if has transformer; then
run --model gpt2_block --tag size-n128-d256            --extra-args="--tokens 128 --dim 256"
run --model gpt2_block --tag size-n128-d256-gelu-emu   --extra-args="--tokens 128 --dim 256" --env ATALLA_GELU_KERNEL=tanh
run --model gpt2_block --tag size-n64-d64-2blocks      --extra-args="--tokens 64 --dim 64 --blocks 2"
run --model vit_micro  --tag size-n128-d256            --extra-args="--tokens 128 --dim 256"
fi
# GPT-2 Small width (D=768, MLP hidden 3072), one head, one block: about 25 CPU minutes each.
if has gpt2_small_width; then
run --model gpt2_block --tag size-n64-d768             --extra-args="--tokens 64 --dim 768"
run --model gpt2_block --tag size-n128-d768            --extra-args="--tokens 128 --dim 768"
fi
if has alexnet; then
run --model alexnet_small --tag size-scale1.0 --scale 1.0
fi
if has legal; then
run --model gpt2_block --tag size-n128-d256-compiler-packetizer --extra-args="--tokens 128 --dim 256" $LEGAL
run --model vit_micro  --tag size-n128-d256-compiler-packetizer --extra-args="--tokens 128 --dim 256" $LEGAL
fi
if has alexnet_legal; then
run --model alexnet_small --tag size-scale1.0-compiler-packetizer --scale 1.0 $LEGAL
fi
exit $rc
