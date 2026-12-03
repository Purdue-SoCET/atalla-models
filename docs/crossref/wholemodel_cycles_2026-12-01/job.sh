#!/bin/bash
# job.sh <model> <schedule>
m=$1; sch=$2; W=/Users/robertzhang/Documents/GitHub/aihw/sem-close/wholemodel
extra=""; [ "$m" = alexnet_small ] && extra="--scale 0.01"
cd /Users/robertzhang/Documents/GitHub/aihw/sem-close/final/atalla-graph
ATALLA_GEMM_SCHEDULE=$sch ~/.venvs/atalla/bin/python run_graph.py --model $m --mode validate --seed 42 $extra --out-dir $W/L_${m}_$sch --metrics-json $W/L_${m}_$sch.metrics.json > $W/L_${m}_$sch.log 2>&1
echo "$m $sch graph_exit=$? $(grep -E 'PASS|FAIL' $W/L_${m}_$sch.log | tail -1)"
$W/runlayers.sh $W/L_${m}_$sch
