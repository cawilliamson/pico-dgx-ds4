#!/bin/bash
# ag_shape_check.sh must not pass without its R3 (no stored md5 for this nvcc and no base commit to
# compile): that must FAIL.
# Holds: T1, with the stored md5 file removed and a base that
# does not exist: exit non-zero and the line says R3.
# Command: ag_shape_check_test.sh [engine dir] (exit 0 = holds)
set -u
E=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/comm/tests"; cp -r "$E/comm" "$E/common" "$T/"; rm -f "$T/comm/tests/ag_wide.sass.md5"
out=$(BASE=0000000 NO_STORED=1 bash "$E/comm/tests/ag_shape_check.sh" "$T" 2>&1); rc=$?
if [ "$rc" != 0 ] && echo "$out" | grep -q 'R3'; then echo "ok   T1 no stored md5 and no base: the check fails and names R3 (exit $rc)"; exit 0
else echo "FAIL T1 no stored md5 and no base: exit $rc, and R3 line: $(echo "$out" | grep R3 | head -1)"; exit 1; fi
