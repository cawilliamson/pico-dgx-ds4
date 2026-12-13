#!/bin/bash
# The encoder's quarter output: every rank writes only its 1280 columns of every span row
# (vit::write_span_rows_quarter), so the other three ranks' blocks of the aligner's output in a work area are never gathered and hold the
# last gathered image's output, the same on the four ranks. A whole-row writer (vit::write_span_rows) or a vote over whole span rows
# would read them and agree on rows that are three quarters another image, with no error. Gate: no engine code outside the vision
# library calls them.
#   quarter_gate.sh [ENGINE_DIR]   (default: the engine directory this script is in; exit 0 = the gate holds)
#   quarter_gate.sh --self-test    the gate run on a copy of model/ with one whole-row call planted must fail, and on the real tree pass
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
gate() {  # $1: an engine directory; prints every offending line; exit 1 when there is one
  local hits
  hits=$(grep -rnE --include='*.cu' --include='*.cpp' --include='*.h' --include='*.cuh' 'write_span_rows[[:space:]]*\(' "$1/model" "$1/server" 2>/dev/null)
  if [ -n "$hits" ]; then
    echo "$hits"
    echo "quarter_gate: FAIL: a whole-row span writer in the engine (quarter output only: write_span_rows_quarter)"
    return 1
  fi
  echo "quarter_gate: ok (no whole-row span writer in $1/model or $1/server)"
  return 0
}
if [ "${1:-}" = --self-test ]; then
  t=$(mktemp -d "${TMPDIR:-/tmp}/quarter_gate.XXXX")
  trap 'rm -rf "$t"' EXIT
  mkdir -p "$t/model" "$t/server"
  cp "$here/model/vit_cmd.cu" "$t/model/"
  echo '  vit::write_span_rows(*V.w, V.area, g, 0, 1, dst, st);  // planted' >> "$t/model/vit_cmd.cu"
  rc=0
  if gate "$t" > /dev/null; then echo "quarter_gate --self-test: FAIL: a planted whole-row call passed"; rc=1; else echo "ok   a planted whole-row call fails the gate"; fi
  if gate "$here" > /dev/null; then echo "ok   the engine's own tree passes the gate"; else echo "quarter_gate --self-test: FAIL: the engine's tree fails"; gate "$here"; rc=1; fi
  exit $rc
fi
gate "${1:-$here}"
