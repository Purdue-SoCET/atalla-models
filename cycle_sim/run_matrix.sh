#!/usr/bin/env bash
# Run every generated GEMM program on atalla-sim under several machine configs,
# strictly one at a time, from ONE compiled image per optimisation level
# (the compiler's register allocation is not deterministic, so configs are
# compared on the same prog.in).
#
# usage: ATALLA_SIM_ROOT=<atalla-sim checkout> cycle_sim/run_matrix.sh <programs dir>
# Per program dir <d>:
#   O0/prog.in, O0/prog.s   image compiled without -O (atalla-models flags) + -p
#   O0/<cfg>/{run.log,perf.json,C_cycle.npy}   cfg in default, rtl_like, warm, golden
#   O2/...                  atalla-sim's own -O 2 -p, default cfg only
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PROGS="$(cd "$1" && pwd)"
ROOT="${ATALLA_SIM_ROOT:?set ATALLA_SIM_ROOT}"
PY="${ATALLA_SIM_PY:-$ROOT/.venv/bin/python}"
run() {  # run <outdir> <driver> <program> <extra args...>
    local out="$1" drv="$2" prog="$3"; shift 3
    mkdir -p "$out"
    local args=()
    while read -r a; do
        case "$a" in --input=*) a="--input=$D/${a#--input=}";; esac
        args+=("$a")
    done < "$D/args.txt"
    ( cd "$out" && "$PY" "$drv" "$prog" "${args[@]}" \
        --report --perf-json perf.json --check "$@" > run.log 2>&1
      echo "{\"rc\": $?}" > run_status.json )
    printf '%-60s %s\n' "${out#$PROGS/}" "$(grep -m1 ' cycles (' "$out/run.log" || tail -1 "$out/run.log")"
}
for D in "$PROGS"/*/; do
    D="${D%/}"; [ -f "$D/gemm.c" ] || continue
    for O in O0 O2; do
        drv="$HERE/run_atalla_sim.py"; [ $O = O2 ] && drv="$ROOT/tools/run_kernel.py"
        run "$D/$O/default" "$drv" "$D/gemm.c" --save "$D/$O/prog.in" --save-asm "$D/$O/prog.s"
        [ -f "$D/$O/prog.in" ] || continue
        [ $O = O0 ] || continue
        run "$D/$O/rtl_like" "$ROOT/tools/run_kernel.py" "$D/$O/prog.in" --config "$HERE/rtl_like.toml"
        run "$D/$O/warm"     "$ROOT/tools/run_kernel.py" "$D/$O/prog.in" --warm-icache
        run "$D/$O/golden"   "$ROOT/tools/run_kernel.py" "$D/$O/prog.in" --golden
    done
done
