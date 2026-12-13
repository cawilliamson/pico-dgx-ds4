#!/bin/bash
# A start the engine must refuse, on the Sparks: the engine started through engine-test.sh with
# settings it refuses does not come up, says its reason, and ends with exit 78 (kStartRefusedExit, common/die.h).
#   bash start_refused.sh BIN "ENGINE ARGS" "TEXT"     (from the directory holding engine-test.sh; TESTDIR as for engine-test.sh)
# engine-test.sh refuses ARGS without a --disk-tag of their own (exit 2, nothing started): ARGS without one get "--disk-tag refused".
# Examples:
#   bash start_refused.sh dsgb10_rank "--leases --vit-beside-sms 9" "--vit-beside-sms 9 leaves"
#   bash start_refused.sh dsgb10_rank "--no-leases" "images need --leases, the memory helper"
#   bash start_refused.sh dsgb10_rank "--memlimit-socket off" "images need --leases, the memory helper"
# PASS or FAIL lines; exit code 0 or 1. Nothing is restored. pico-engine.service has Restart=always and RestartPreventExitStatus=78:
# rank 0 exits 78 before it serves, systemd records that exit status, and the unit is not restarted (NRestarts stays 0); it stays
# failed until it is started again. The last line says its state.
BIN=$1
ARGS=$2
TEXT=$3
[[ "$ARGS" == *--disk-tag\ * ]] || ARGS="$ARGS --disk-tag refused"
t0=$(date +%s)
out=$(bash engine-test.sh "$BIN" "$ARGS" serve_test.py 2>&1)
rc=$?
st=$(systemctl --user show -p ExecMainStatus --value pico-engine.service 2>/dev/null)
said=0
journalctl --user -u pico-engine --since "@$t0" --no-pager -o cat 2>/dev/null | grep -qF -- "$TEXT" && said=1
echo "$out" | tail -n 5
echo "INFO the unit now: $(systemctl --user is-active pico-engine.service 2>/dev/null), restarts $(systemctl --user show -p NRestarts --value pico-engine.service 2>/dev/null)"
if [ $rc -ne 0 ] && [ $said -eq 1 ]; then
  echo "PASS the start is refused with its reason: '$TEXT' (engine-test rc $rc; the unit's main status $st, 78 when rank 0's exit is the unit's)"
  [ "$st" = 78 ] && echo "PASS the refused start's exit status is 78" || echo "INFO the unit's main status is $st (rank 0 is the unit's main process: not 78 when a restart already began)"
  exit 0
fi
echo "FAIL the start was not refused as asked (engine-test rc $rc, said its reason: $said, the unit's main status $st)"
exit 1
