#!/bin/bash
# The Python source scans and self-tests of the GPU tests: no GPU, no sockets,
# a few seconds. Each reads engine sources or the GPU test beside it; run this
# after changing those. A new *_selftest.py is run without being listed.
# Command: selftests.sh     exit 0: every script passes; a failing script's FAIL lines follow its name.
set -u
cd "$(dirname "$0")" || exit 2
export PYTHONDONTWRITEBYTECODE=1
scripts=(*_selftest.py pmirror_ab_log_test.py)
failed=0
for t in "${scripts[@]}"; do
  if [ ! -f "$t" ]; then echo "FAIL $t: not here"; failed=$((failed + 1)); continue; fi
  out=$(python3 "$t" 2>&1)
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "ok   $t: $(printf '%s\n' "$out" | tail -1)"
  else
    echo "FAIL $t (exit $rc)"
    printf '%s\n' "$out" | grep -E '^(FAIL|Traceback)|Error' | head -12 | sed 's/^/       /'
    printf '%s\n' "$out" | tail -2 | sed 's/^/       /'
    failed=$((failed + 1))
  fi
done
echo "selftests: ${#scripts[@]} scripts, $failed failed"
[ "$failed" -eq 0 ]
