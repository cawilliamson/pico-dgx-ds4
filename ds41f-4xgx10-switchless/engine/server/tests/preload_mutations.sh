#!/bin/bash
# Each mutation puts an encoder start-up defect into a copy of the tree: preload_test must fail on it and
# pass on the tree. Command: preload_mutations.sh [engine dir] (exit 0 = every defect caught); needs g++
set -u
E=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; fail=0
build() { g++ -std=c++20 -I"$1" -DENGINE_SRC=\""$1"\" "$1/server/tests/preload_test.cpp" -o "$2" 2>&1 | head -3; }
build "$E" "$T/base"; "$T/base" > /dev/null && echo "ok   the tree as it is passes preload_test" || { echo "FAIL the tree as it is does not pass preload_test"; fail=1; }
mutate() {  # mutate NAME FILE 'python edit of s'
  rm -rf "$T/m"; mkdir -p "$T/m"; cp -r "$E"/. "$T/m/"
  python3 - "$T/m/$2" <<PY
import sys
p = sys.argv[1]
s = open(p).read()
$3
open(p, 'w').write(s)
PY
  build "$T/m" "$T/mut"
  if "$T/mut" > "$T/out" 2>&1; then echo "FAIL $1: preload_test still passes with the defect"; fail=1
  else echo "ok   $1: caught by '$(grep '^FAIL' "$T/out" | head -1 | cut -c6-90)'"; fi
}
mutate "the main stream back at the encoder's level (a tie)" model/model.cu "
old = 'cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, sp.main)'
assert old in s
s = s.replace(old, 'cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, sp.encoder)', 1)
"
mutate "the encoder's streams at the greatest priority" model/vit_cmd.cu "
old = 'cudaStreamCreateWithPriority(x, cudaStreamNonBlocking, vit_encoder_priority())'
assert old in s
s = s.replace(old, 'cudaStreamCreateWithPriority(x, cudaStreamNonBlocking, -5)', 1)
"
mutate "a second vote inside vision_beside_start" model/vit_cmd.cu "
old = '  I.vit.bth = std::thread([&I] { I.vit_beside_loop(); });'
assert old in s
s = s.replace(old, '  { uint64_t m = 1, a4[4]; ring.allgather_host(&m, a4, sizeof m, comm::kCallVit); }\n' + old, 1)
"
mutate "the kernel loads moved into the green branch" model/vit_cmd.cu "
old = '  if (!I.vit.bcompute_green) {  // every kernel the encoder launches'
assert old in s
s = s.replace(old, '  if (I.vit.bcompute_green) {  // every kernel the encoder launches', 1)
"
mutate "a launch window of 64 gathers" model/vit_cmd.cu "
old = 'vit::launch_window_gathers(imgs[0].runs[0].chunks)'
assert old in s
s = s.replace(old, 'vit::launch_window_gathers(64)', 1)
"
mutate "the control read from anywhere (any DSGB10_VIT_GATHER value is today)" model/vit_cmd.cu "
old = 'return e && std::strcmp(e, \"today\") == 0;'
assert old in s
s = s.replace(old, 'return e != nullptr;', 1)
"
exit $fail
