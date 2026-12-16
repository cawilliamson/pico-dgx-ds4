#!/bin/bash
# The image encoder's PDL kernels against tools/sass_pdl_check.py: vision/vit_kernels.cu built for sm_121a;
# every kernel with a griddepcontrol.wait must read none of its predecessor's output before the wait. Holds:
# P1 the clean build passes and checks at least MIN kernels; P2 and P3 are controls: k_attn and k_gemm with
# the wait moved below their first loads must report EARLY (exit 1).
# Command: sass_pdl_vit_check.sh [engine dir]  (exit 0 = all hold); needs nvcc and cuobjdump
set -u
E=${1:-$(cd "$(dirname "$0")/.." && pwd)}
NVCC=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}; MIN=${MIN:-5}
CHECK="$E/tools/sass_pdl_check.py"; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; fail=0
build() { nice -n 19 "$NVCC" -std=c++20 -gencode arch=compute_121a,code=sm_121a -I"$1" -cubin "$1/vision/vit_kernels.cu" -o "$2" 2> "$2.log" || { echo "FAIL: $1 does not compile"; head -5 "$2.log"; return 1; }; }
run() { python3 "$CHECK" --ldgsts "$1" 2>&1; }
build "$E" "$T/clean.cubin" || exit 1
out=$(run "$T/clean.cubin"); rc=$?; n=$(echo "$out" | grep -o '[0-9]* kernels with a PDL wait' | head -1 | cut -d' ' -f1)
if [ "$rc" = 0 ] && [ "${n:-0}" -ge "$MIN" ]; then echo "ok   P1 the clean build: $n kernels with a wait, none reads early"; else echo "FAIL P1 the clean build: exit $rc, ${n:-0} kernels (at least $MIN)"; echo "$out" | tail -4; fail=1; fi
mutate() {
  mkdir -p "$T/$1"; cp -r "$E/vision" "$E/common" "$E/kernels" "$E/attn" "$T/$1/" 2> /dev/null
  for d in "$E"/*/; do b=$(basename "$d"); [ -e "$T/$1/$b" ] || ln -s "$d" "$T/$1/$b"; done
  python3 - "$T/$1/vision/vit_kernels.cu" <<PY
import sys
p = sys.argv[1]
s = open(p).read()
$2
open(p, 'w').write(s)
PY
}
mutate attn "
old = '  pdl_wait();  // q, k and v are the output of the kernel before'
assert old in s
i = s.index(old); j = s.index('\n', i)
s = s[:i] + s[j+1:]
k = s.index('  float oacc[8][4];')
s = s[:k] + '  pdl_wait();\n' + s[k:]
"
if build "$T/attn" "$T/attn.cubin"; then
  out=$(run "$T/attn.cubin"); rc=$?
  if [ "$rc" = 1 ] && echo "$out" | grep -q 'EARLY.*k_attn'; then echo "ok   P2 control: k_attn's wait below its q loads is reported early"; else echo "FAIL P2 control: k_attn with the wait below its q loads: exit $rc (1 wanted)"; echo "$out" | tail -3; fail=1; fi
else fail=1; fi
mutate gemm "
old = '  pdl_wait();\n#pragma unroll\n  for (int s = 0; s < kStages - 1; s++) {\n    if (s < KT) {\n      const uint32_t da'
assert old in s
s = s.replace(old, '#pragma unroll\n  for (int s = 0; s < kStages - 1; s++) {\n    if (s < KT) {\n      const uint32_t da', 1)
k = s.index('  auto frag_load = [&]')
s = s[:k] + '  pdl_wait();\n' + s[k:]
"
if build "$T/gemm" "$T/gemm.cubin"; then
  out=$(run "$T/gemm.cubin"); rc=$?
  if [ "$rc" = 1 ] && echo "$out" | grep -q 'EARLY.*k_gemm'; then echo "ok   P3 control: k_gemm's wait below its A tile's cp.async is reported early"; else echo "FAIL P3 control: k_gemm with the wait below the A prologue: exit $rc (1 wanted)"; echo "$out" | tail -3; fail=1; fi
else fail=1; fi
exit $fail
