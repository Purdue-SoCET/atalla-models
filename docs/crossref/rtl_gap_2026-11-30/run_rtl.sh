#!/bin/bash
# usage: [TREE=atalla|atalla-mem4m] [LOGDIR=rtl_logs] run_rtl.sh <program> [timeout_cycles]
# Runs the Verilator system_tb (built in atalla/obj_dir/system_vl) in the ${IMG:-verilator/verilator:v5.028} image.
R=/Users/robertzhang/Documents/GitHub/aihw/sem-close/rtl-run
p=$1; to=${2:-200000000}; T=${TREE:-atalla-mem4m}; L=$R/${LOGDIR:-rtl_logs}; mkdir -p $L
args="+timeout=$to"
[ -f $R/inputs/$p.ranges ] && args="+ranges=/rr/inputs/$p.ranges $args"
s=$(date +%s)
docker run --rm --name rtlrun-$T-$p -v $R:/rr -w /rr/$T --entrypoint bash ${IMG:-verilator/verilator:v5.028} \
  -c "tb/unit/memory/axi_adapters/run_system_verilator.sh run /rr/inputs/$p.hex $args" > $L/$p.log 2>&1
rc=$?
e=$(date +%s)
cp $R/$T/obj_dir/system_vl/run/$p.dump $L/$p.dump 2>/dev/null
echo "{\"program\":\"$p\",\"rc\":$rc,\"wall_seconds\":$((e-s)),\"args\":\"$args\",\"image\":\"${IMG:-verilator/verilator:v5.028}\",\"tree\":\"$T\"}" > $L/$p.run.json
echo "$p rc=$rc wall=$((e-s))s $(grep -E 'Halted and flushed|TIMEOUT' $L/$p.log)"
