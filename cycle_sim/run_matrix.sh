#!/usr/bin/env bash
# Run generated GEMM programs on atalla-sim under several machine configs,
# one at a time, from ONE compiled image per optimisation level (the
# compiler's register allocation is not deterministic, so configs are
# compared on the same prog.in).
#
# usage: ATALLA_SIM_ROOT=<atalla-sim checkout> cycle_sim/run_matrix.sh <programs dir> [program ...]
# With no program names every <programs dir>/*/gemm.c is run.  To use several
# cores, give each process its own programs, e.g.
#   ls <dir> | grep _ | xargs -P 4 -n 1 cycle_sim/run_matrix.sh <dir>
# MATRIX_SKIP="golden O2 ..." skips configs (rtl_like, warm, golden) or the O2 build.
# MATRIX_LIMIT=<cycles> passes --limit to atalla-sim (bounds a run).
# A program whose O0/default/run_status.json exists is skipped unless MATRIX_FORCE=1.
# Per program dir <d>:
#   O0/prog.in, O0/prog.s   image compiled without -O (atalla-models flags) + -p
#   O0/<cfg>/{run.log,perf.json,C_cycle.npy}   cfg in default, rtl_like, warm, golden
#   O2/...                  atalla-sim's own -O 2 -p, default cfg only
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PROGS="$(cd "$1" && pwd)"; shift
ROOT="${ATALLA_SIM_ROOT:?set ATALLA_SIM_ROOT}"
PY="${ATALLA_SIM_PY:-$ROOT/.venv/bin/python}"
SKIP=" ${MATRIX_SKIP:-} "
LIMIT=(); [ -n "${MATRIX_LIMIT:-}" ] && LIMIT=(--limit "$MATRIX_LIMIT")
skip() { case "$SKIP" in *" $1 "*) return 0;; esac; return 1; }
run() {  # run <outdir> <driver> <program> <extra args...>
    local out="$1" drv="$2" prog="$3"; shift 3
    mkdir -p "$out"
    local args=()
    while read -r a; do
        case "$a" in --input=*) a="--input=$D/${a#--input=}";; esac
        args+=("$a")
    done < "$D/args.txt"
    local t0=$SECONDS
    ( cd "$out" && "$PY" "$drv" "$prog" "${args[@]}" \
        --report --perf-json perf.json --check ${LIMIT[@]+"${LIMIT[@]}"} "$@" > run.log 2>&1
      echo "{\"rc\": $?, \"wall_s\": $((SECONDS - t0))}" > run_status.json )
    printf '%-60s %s\n' "${out#$PROGS/}" "$(grep -m1 ' cycles (' "$out/run.log" || tail -1 "$out/run.log")"
}
if [ $# -gt 0 ]; then LIST=(); for n in "$@"; do LIST+=("$PROGS/${n%/}"); done
else LIST=("$PROGS"/*/); fi
for D in "${LIST[@]}"; do
    D="${D%/}"; [ -f "$D/gemm.c" ] || continue
    [ -f "$D/O0/default/run_status.json" ] && [ -z "${MATRIX_FORCE:-}" ] && continue
    for O in O0 O2; do
        skip $O && continue
        drv="$HERE/run_atalla_sim.py"; [ $O = O2 ] && drv="$ROOT/tools/run_kernel.py"
        run "$D/$O/default" "$drv" "$D/gemm.c" --save "$D/$O/prog.in" --save-asm "$D/$O/prog.s"
        [ -f "$D/$O/prog.in" ] || continue
        [ $O = O0 ] || continue
        skip rtl_like || run "$D/$O/rtl_like" "$ROOT/tools/run_kernel.py" "$D/$O/prog.in" --config "$HERE/rtl_like.toml"
        skip warm     || run "$D/$O/warm"     "$ROOT/tools/run_kernel.py" "$D/$O/prog.in" --warm-icache
        skip golden   || run "$D/$O/golden"   "$ROOT/tools/run_kernel.py" "$D/$O/prog.in" --golden
    done
done
