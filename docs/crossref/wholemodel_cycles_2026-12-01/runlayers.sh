#!/bin/bash
# usage: runlayers.sh <layer_dir>  -> writes <dir>.cycles.tsv (layer, cycles) and prints total
D=$1; S=/Users/robertzhang/Documents/GitHub/aihw/sem-close/rtl-crosscheck/atalla-sim-a7f2209
out=$D.cycles.tsv; : > $out
for f in $D/*.in; do
  n=$(basename $f .in)
  r=$(cd /Users/robertzhang/Documents/GitHub/aihw/sem-close/final/cycle_sim && ATALLA_SIM_ROOT=$S python3.11 run_in_image.py $f --limit 200000000 2>&1 | grep -oE "[0-9]+ cycles" | head -1 | cut -d' ' -f1)
  echo -e "$n\t${r:-FAIL}" >> $out
done
awk -F'\t' '{s+=$2} END {print FILENAME": "NR" layers, total "s" cycles"}' $out
