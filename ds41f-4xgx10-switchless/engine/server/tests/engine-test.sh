#!/usr/bin/env bash
# Run one engine test (engine/server/tests/*.py, which talk to rank 0's socket) against a given engine binary, on an installation
# made by deploy/setup.sh. The engine is started by its own unit (pico-ctl.sh prepare: the clock, the workers' binaries, the cache
# drop, ranks 1-3) with the test's settings added to the serving ones. Nothing is restored: when the test ends, pass or fail, the
# engine stays up with the test's binary and settings and dsfront stays stopped, so the state can be read; the last lines print the
# commands that put the serving binary and settings back. The serving copies (pico.env.serving, bin/dsgb10_rank.serving) are made
# once: a test started while they remain from an earlier one keeps them, while the installation still holds what that test left
# (engine-test.held); copies older than the installation are refused, with both md5s and the two ways out.
#
#   engine-test.sh BIN "ENGINE ARGS" TEST.py [test args...]
#   e.g. engine-test.sh engine/build/server/dsgb10_rank "--slots 4 --pool-tokens 300000 --disk-gib 32 --disk-tag test" \
#          squeeze_test.py --n 300000 --agents 4
#
# ENGINE ARGS are added after the serving ones (a later flag wins) and must name a --disk-tag of their own, so a test never touches
# the kept conversations of the serving tag. Kept sessions are off for the test (KEEP_GIB=0).
# The test gets --socket and --tokens added: TOKENS names an int32 .npy of token ids (default ~/dsgb10/testdata/tokens.npy; most
# tests need about 400K ids; golden/README.md says how to make one). Output: ~/dsgb10/logs/test-<name>.log; rank 0's log from the
# engine's start: ~/dsgb10/logs/engine-<name>.log, for tests that read it.
# The engine serves one front-end connection at a time (a new one replaces the old and cancels its requests), so dsfront is stopped.
# NOABLIT=1 starts the engine without its --ablit file. TESTDIR=DIR takes the test from another tree (default: this script's
# folder). MAXCTX=N starts the engine with --max-ctx N (a small pool needs a small context).
# Tests that send images as rows (image_store_test.py's rows cases; frame_cap_test.py, free_at_start_test.py and
# watch_rides_test.py where they send image requests) need a fault build (-DDSGB10_TEST_FAULTS=ON) with
# "--no-leases --memlimit-socket off --setenv DSGB10_IMAGES_ANY_MODE=1" in ENGINE ARGS: an engine with the vision weights lends image
# memory and refuses rows otherwise. Pixel tests (pixel_client.py's protocol 9) run on the served settings.
set -euo pipefail
P=$HOME/dsgb10
BIN=$1 ARGS=$2 TEST=$3; shift 3
T=${TESTDIR:-$(cd "$(dirname "$0")" && pwd)}/$TEST
TOKENS=${TOKENS:-$P/testdata/tokens.npy}
LOG=$P/logs/test-${TEST%.py}.log
ELOG=$P/logs/engine-${TEST%.py}.log
FOLLOW=

# the test's own disk tag, never the serving one (`service`): an engine on that tag with other settings starts clean over every kept conversation
[[ "$ARGS" =~ .*--disk-tag\ ([a-z0-9_-]+) ]] && [ "${BASH_REMATCH[1]}" != service ] || { echo "engine-test: ARGS name no --disk-tag of their own: the kept conversations would be wiped (add --disk-tag NAME); nothing touched"; exit 2; }
[ -x "$BIN" ] && [ -r "$T" ] && [ -r "$TOKENS" ] || { echo "engine-test: $BIN, $T or $TOKENS missing"; exit 2; }

# the serving copies, once. Copies left by an earlier test stand for the serving installation only while each installed file
# (bin/dsgb10_rank, pico.env) is its copy, what the last test put in place, or what a test cut off while it set up was about to put
# in place (engine-test.held: "left BIN ENV" once a test's files are in place, and "pending BIN ENV" written before any of them is
# touched). An installation changed since (setup.sh installed another release) matches none of them: the start is refused before
# anything is touched, never run against old copies taken for the serving ones.
HELD=$P/engine-test.held
m5() { if [ -r "$1" ]; then md5sum < "$1" | cut -c1-8; else echo none; fi; }  # (set -e: a missing file is "none", not the end)
# rec left|pending 2|3: a field of the record ("BIN ENV" with no key, an older engine-test.sh's record, is what the last test left)
rec() { awk -v k="$1" -v f="$2" '$1 == k {print $f} NF == 2 && k == "left" {print $(f - 1)}' "$HELD" 2>/dev/null || true; }
copies() {  # the serving copies from the installed files: under temporary names, then moved into place, the binary's last
  # (each step its own command: set -e does not end a script on a failure inside an && list)
  cp -p "$P/pico.env" "$P/pico.env.serving.new" || exit 1
  cp -p "$P/bin/dsgb10_rank" "$P/bin/dsgb10_rank.serving.new" || exit 1
  mv -f "$P/pico.env.serving.new" "$P/pico.env.serving" || exit 1
  mv -f "$P/bin/dsgb10_rank.serving.new" "$P/bin/dsgb10_rank.serving" || exit 1
}
if [ -e "$P/pico.env.serving" ] && [ ! -e "$P/bin/dsgb10_rank.serving" ]; then
  echo "engine-test: the first test was cut off while it made the serving copies (pico.env.serving without bin/dsgb10_rank.serving);" \
       "nothing of the installation was touched: the copies are made again from it"
  rm -f "$P/pico.env.serving" "$P/pico.env.serving.new" "$P/bin/dsgb10_rank.serving.new" "$HELD"
fi
if [ -e "$P/pico.env.serving" ] || [ -e "$P/bin/dsgb10_rank.serving" ]; then
  nb=$(m5 "$P/bin/dsgb10_rank"); ne=$(m5 "$P/pico.env"); cb=$(m5 "$P/bin/dsgb10_rank.serving"); ce=$(m5 "$P/pico.env.serving")
  lb=$(rec left 2); le=$(rec left 3); pb=$(rec pending 2); pe=$(rec pending 3)
  ok=1 cut=0
  case "$nb" in "$cb"|"$lb") ;; *) if [ -n "$pb" ] && [ "$nb" = "$pb" ]; then cut=1; else ok=0; fi ;; esac
  case "$ne" in "$ce"|"$le") ;; *) if [ -n "$pe" ] && [ "$ne" = "$pe" ]; then cut=1; else ok=0; fi ;; esac
  if [ $ok = 1 ] && [ $cut = 1 ]; then
    echo "engine-test: an interrupted test left the installation mid-way (pico.env $ne, bin/dsgb10_rank $nb: what it was setting up);" \
         "the copies are the serving ones and are kept. To serve again, put the copies back (the hand commands at the end)."
  elif [ $ok = 1 ]; then
    echo "engine-test: the serving copies from an earlier test are kept (pico.env.serving, bin/dsgb10_rank.serving)"
  else
    if [ -n "$lb" ]; then last="bin $lb pico.env $le"; else last="no record (copies made by an older engine-test.sh)"; fi
    cutoff=""; [ -z "$pb" ] || cutoff="; a test cut off while setting up: bin $pb pico.env $pe"
    echo "engine-test: REFUSED, nothing touched: the serving copies are not of this installation. Installed now: bin/dsgb10_rank $nb," \
         "pico.env $ne; the copies: bin/dsgb10_rank.serving $cb, pico.env.serving $ce; the last test left: $last$cutoff."
    echo "engine-test: if the installed files are the serving ones (setup.sh installed them since): rm $P/pico.env.serving" \
         "$P/bin/dsgb10_rank.serving $HELD, then run the test again."
    echo "engine-test: if the copies are the serving ones: systemctl --user stop pico-engine; cp -p $P/pico.env.serving $P/pico.env;" \
         "cp -p $P/bin/dsgb10_rank.serving $P/bin/dsgb10_rank; rm $P/pico.env.serving $P/bin/dsgb10_rank.serving $HELD; then run it again."
    exit 2
  fi
else
  copies
fi
held() {  # says what is held and how to serve again; changes nothing
  [ -z "$FOLLOW" ] || kill "$FOLLOW" 2>/dev/null || true
  echo "engine-test: HELD, nothing restored: engine $(systemctl --user is-active pico-engine.service || true) with the test's binary and settings, dsfront stopped."
  echo "engine-test: by hand, to serve again: systemctl --user stop pico-engine; cp -p $P/pico.env.serving $P/pico.env; cp -p $P/bin/dsgb10_rank.serving $P/bin/dsgb10_rank; rm $P/pico.env.serving $P/bin/dsgb10_rank.serving $HELD; systemctl --user start pico-engine pico-front"
}
trap held EXIT

# every test starts from the serving settings, then adds its own: the test's pico.env is made beside the installed one first
TENV=$P/pico.env.test
cp -p "$P/pico.env.serving" "$TENV"
sed -i -E "s#^(ENGINE_ARGS=.*)\$#\1 $ARGS#" "$TENV"
sed -i -E "s/^KEEP_GIB=.*/KEEP_GIB=0/" "$TENV"
grep -q -- "$ARGS" "$TENV" || { echo "engine-test: the test's settings were not added"; exit 2; }
[ "${NOABLIT:-0}" != 1 ] || sed -i -E "s# --ablit [^ ]+##" "$TENV"
if [ -n "${MAXCTX:-}" ]; then  # replaced where the settings carry one, else appended (a later flag wins)
  if grep -qE -- "--max-ctx [0-9]+" "$TENV"; then sed -i -E "s/--max-ctx [0-9]+/--max-ctx $MAXCTX/" "$TENV"
  else sed -i -E "s#^(ENGINE_ARGS=.*)\$#\1 --max-ctx $MAXCTX#" "$TENV"; fi
  grep -q -- "--max-ctx $MAXCTX" "$TENV" || { echo "engine-test: --max-ctx was not set"; exit 2; }
fi
# the record of what is about to go in, before anything of the installation is touched (a run cut off from here on leaves an
# installation the next run recognises), then the settings and the binary, then the record of what is in place
{ l=$(rec left 2); [ -z "$l" ] || echo "left $l $(rec left 3)"; echo "pending $(m5 "$BIN") $(m5 "$TENV")"; } > "$HELD.new" || exit 1
mv -f "$HELD.new" "$HELD" || exit 1
systemctl --user stop pico-front.service pico-engine.service || true
mv -f "$TENV" "$P/pico.env"

# the test's binary, the engine's log followed from its start, then the start
install -m 755 "$BIN" "$P/bin/dsgb10_rank.new" || exit 1
mv -f "$P/bin/dsgb10_rank.new" "$P/bin/dsgb10_rank" || exit 1
echo "left $(m5 "$P/bin/dsgb10_rank") $(m5 "$P/pico.env")" > "$HELD.new" || exit 1  # what this test left in place
mv -f "$HELD.new" "$HELD" || exit 1
journalctl --user -u pico-engine.service -f -o cat --since now > "$ELOG" 2>/dev/null &
FOLLOW=$!
systemctl --user start pico-engine.service
for i in $(seq 1 240); do [ -S "$P/run/engine.sock" ] && systemctl --user is-active --quiet pico-engine && break; sleep 1; done
systemctl --user is-active --quiet pico-engine || { echo "engine-test: the engine did not start"; journalctl --user -u pico-engine -n 20 --no-pager -o cat; exit 1; }

# the test
echo "engine-test: $(basename "$BIN") ($(md5sum < "$BIN" | cut -c1-8)) with $ARGS$([ "${NOABLIT:-0}" != 1 ] || echo " (no --ablit)"): $TEST $*"
set +e
python3 "$T" --socket "$P/run/engine.sock" --tokens "$TOKENS" "$@" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "engine-test: $TEST exit $rc"
exit $rc
