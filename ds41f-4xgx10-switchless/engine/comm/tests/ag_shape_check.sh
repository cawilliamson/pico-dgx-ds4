#!/bin/bash
# The all-gather's registers and SASS: compiles comm/collectives.cu for sm_121a as the build does and reads
# cuobjdump. Holds: R1 the wide kernel keeps its 37 registers; R2 the thin kernel uses at most
# kAgThinMaxRegs; R3 the wide kernel's SASS is the base's (md5 in comm/tests/ag_wide.sass.md5, else the base
# commit named there is compiled and compared; R3 FAILS when neither can be done).
#   ag_shape_check.sh --update  rewrites the stored md5 from the base commit (BASE=commit to name another)
# Command: ag_shape_check.sh [engine dir] (exit 0 = all hold); needs nvcc and cuobjdump
set -u
UPDATE=0; [ "${1:-}" = --update ] && { UPDATE=1; shift; }
E=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
NVCC=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}; COB=${CUOBJ:-/usr/local/cuda-13.0/bin/cuobjdump}
STORED="$E/comm/tests/ag_wide.sass.md5"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fail=0
NVV=$("$NVCC" --version | grep -o 'release [0-9.]*, V[0-9.]*')
cubin() { nice -n 19 "$NVCC" -std=c++20 -O3 -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -lineinfo -I"$1" -cubin "$1/comm/collectives.cu" -o "$2" 2> "$2.log" || { echo "FAIL: $1 does not compile"; head -5 "$2.log"; return 1; }; }
regs() { "$COB" --dump-resource-usage "$1" 2> /dev/null | grep -A1 "$2" | grep -o 'REG:[0-9]*' | head -1 | cut -d: -f2; }
wide_md5() {
  local fn
  fn=$("$COB" --dump-resource-usage "$1" 2> /dev/null | grep -o '_ZN4comm[A-Za-z0-9_]*allgather_multi_kernel[A-Za-z0-9_]*' | head -1)
  [ -n "$fn" ] || return 1
  "$COB" -sass -fun "$fn" "$1" 2> /dev/null | grep -v -e '^\s*//' -e 'Function :' | sed -E 's#/\*[^*]*\*/##g; s/\s+/ /g' | md5sum | cut -d' ' -f1
}
base_commit() { [ -n "${BASE:-}" ] && echo "$BASE" || grep '^base:' "$STORED" 2> /dev/null | head -1 | cut -d' ' -f2; }
base_md5() {
  local b; b=$(base_commit); [ -n "$b" ] || return 1
  local pfx; pfx=$(git -C "$E" rev-parse --show-prefix 2> /dev/null) || return 1
  git -C "$E" cat-file -e "$b:${pfx}comm/collectives.cu" 2> /dev/null || return 1
  mkdir -p "$T/base"; git -C "$E" archive "$b" -- comm common | tar -x -C "$T/base" || return 1
  cubin "$T/base" "$T/base.cubin" > /dev/null 2>&1 || return 1
  wide_md5 "$T/base.cubin"
}
cubin "$E" "$T/new.cubin" || exit 1
wide=$(regs "$T/new.cubin" 'allgather_multi_kernel'); thin=$(regs "$T/new.cubin" 'allgather_multi_thin_kernel')
max=$(grep -o 'kAgThinMaxRegs = [0-9]*' "$E/comm/ag_shape.h" 2> /dev/null | grep -o '[0-9]*$')
cur=$(wide_md5 "$T/new.cubin")
if [ "$UPDATE" = 1 ]; then
  m=$(base_md5) || { echo "FAIL --update: no base commit to compile (BASE=commit)"; exit 1; }
  { echo "nvcc: $NVV"; echo "base: $(base_commit)"; echo "md5: $m"; } > "$STORED"; echo "updated $STORED: base $(base_commit), md5 $m, $NVV"; exit 0
fi
[ "$wide" = 37 ] && echo "ok   R1 the wide all-gather kernel: $wide registers" || { echo "FAIL R1 the wide all-gather kernel: '${wide:-none}' registers (37 expected)"; fail=1; }
if [ -n "$thin" ] && [ -n "$max" ] && [ "$thin" -le "$max" ]; then echo "ok   R2 the thin all-gather kernel: $thin registers (at most $max)"; else echo "FAIL R2 the thin all-gather kernel: '${thin:-none}' registers (at most '${max:-?}')"; fail=1; fi
want=""; how=""
if [ -z "${NO_STORED:-}" ] && [ -f "$STORED" ] && [ "$(grep '^nvcc:' "$STORED" | cut -d' ' -f2-)" = "$NVV" ]; then want=$(grep '^md5:' "$STORED" | cut -d' ' -f2); how="the stored md5 ($NVV)"
elif want=$(base_md5) && [ -n "$want" ]; then how="the base commit $(base_commit) compiled with this nvcc"; fi
if [ -z "$want" ] || [ -z "$cur" ]; then echo "FAIL R3 cannot be checked: no stored md5 for $NVV and no base commit to compile (BASE=commit, or --update with one): the production kernel's SASS is unguarded"; fail=1
elif [ "$cur" = "$want" ]; then echo "ok   R3 the wide all-gather kernel's SASS equals $how"
else echo "FAIL R3 the wide all-gather kernel's SASS differs from $how"; fail=1; fi
exit $fail
