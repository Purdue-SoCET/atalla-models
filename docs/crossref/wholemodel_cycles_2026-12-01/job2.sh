#!/bin/bash
# job2.sh <tokens> <schedule> : gpt2_block at dim 32, every layer on atalla-sim, layers in parallel
t=$1; sch=$2; W=/Users/robertzhang/Documents/GitHub/aihw/sem-close/wholemodel; D=$W/T${t}_gpt2_block_$sch
cd /Users/robertzhang/Documents/GitHub/aihw/sem-close/final/atalla-graph
ATALLA_GEMM_SCHEDULE=$sch ~/.venvs/atalla/bin/python run_graph.py --model gpt2_block --mode validate --seed 42 --tokens $t --out-dir $D > $D.log 2>&1
echo "T$t $sch graph_exit=$? $(grep -E 'PASS|FAIL' $D.log | tail -1)"
S=/Users/robertzhang/Documents/GitHub/aihw/sem-close/rtl-crosscheck/atalla-sim-a7f2209
ls $D/*.in | xargs -P 4 -I{} sh -c 'n=$(basename {} .in); r=$(cd /Users/robertzhang/Documents/GitHub/aihw/sem-close/final/cycle_sim && ATALLA_SIM_ROOT='$S' python3.11 run_in_image.py {} --limit 900000000 2>&1 | grep -oE "[0-9]+ cycles" | head -1 | cut -d" " -f1); printf "%s\t%s\n" $n ${r:-FAIL}' | sort > $D.cycles.tsv
awk -F'\t' '{s+=$2} END {print "'$D'", NR" layers, total "s}' $D.cycles.tsv
