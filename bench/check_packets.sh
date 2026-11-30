#!/usr/bin/env bash
# Packet-legality gate (docs/packet_legality.md). Run before a submodule pin bump is
# committed and before a baseline set is published.
#
#   bench/check_packets.sh            # pure-Python tests + toolchain tests + all 7 models
#   bench/check_packets.sh --fast     # skip the seven model runs (about 1 minute)
#
# Needs the compiler and functional-simulator submodules at the pins
# (ATALLA_COMPILER_PATH / ATALLA_SIM_PATH override them). Exit code 0 means: the
# default packetizer is the compiler's, the audit catches every negative case, the
# compiler's rule tables and API match atalla-graph/codegen/packet_rules_pin.json,
# and every model runs strict with zero violating packet rows.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${ATALLA_PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
PY="${PY:-$HOME/.venvs/atalla/bin/python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
cd "$REPO"
unset ATALLA_PACKETIZER ATALLA_PACKET_AUDIT
export PYTHONPATH="${ATALLA_COMPILER_PATH:-$REPO/aihw-ppci-compiler}${PYTHONPATH:+:$PYTHONPATH}"
TESTS=(atalla-graph/tests/test_packet_legality_nosim.py bench/test_run_benchmark.py
       tests/kernels/test_packet_legality.py)
[ "${1:-}" = "--fast" ] || TESTS+=(atalla-graph/tests/test_packet_legality_models.py)
exec "$PY" -m pytest "${TESTS[@]}" -q
