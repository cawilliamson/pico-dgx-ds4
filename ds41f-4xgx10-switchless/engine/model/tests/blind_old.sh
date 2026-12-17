#!/bin/bash
# The layout-free digests of the recorded traces, from the store core as it was before the disk tier used blocks.
#
#   blind_old.sh <engine dir of the old core> <work dir> <traces dir> <out dir>
#
# The old core's engine directory is a checkout of the commit before the blocks (git archive <commit> <path>/engine). This script copies its
# model/ into <work dir>, gives the old store_core_test.cpp the three things it lacks (the digest of blind_digest.h at each record, the
# --blind tool, which are this tree's own text), builds it with g++ and runs `--blind` on every trace of <traces dir>, which are the traces as
# the Sparks recorded them: the old core must follow each as recorded. <out dir> gets each trace with `o=<digest>` on its D lines; the
# new core reproduces them (store_core_test checks `o=` at every record it replays) before its digests are written in their place.
set -e
OLD=$1 WORK=$2 TRACES=$3 OUT=$4
HERE=$(cd "$(dirname "$0")/.." && pwd)   # this tree's engine/model
[ -d "$OLD/model" ] && [ -n "$WORK" ] && [ -d "$TRACES" ] && [ -n "$OUT" ] || { echo "usage: blind_old.sh OLD_ENGINE_DIR WORK_DIR TRACES_DIR OUT_DIR"; exit 2; }
rm -rf "$WORK" && mkdir -p "$WORK" "$OUT"
cp -r "$OLD"/. "$WORK"/
cp "$HERE/tests/blind_digest.h" "$WORK/model/tests/"
python3 - "$WORK/model/tests/store_core_test.cpp" "$HERE/tests/store_core_test.cpp" <<'PY'
import sys
old_path, new_path = sys.argv[1], sys.argv[2]
old = open(old_path).read()
new = open(new_path).read()
block = new[new.index("// BLIND-BEGIN"):new.index("// BLIND-END")]
def put(s, anchor, text, before=True):
    assert s.count(anchor) == 1, anchor
    return s.replace(anchor, text + anchor if before else anchor + text)
old = put(old, '#include "model/tests/store_fake.h"', '#include "model/tests/blind_digest.h"\n')
old = put(old, "Replay replay(const st::Trace& t,", "using Blind = std::map<uint64_t, std::string>;\n\n")
old = old.replace("Rule rule = Rule::kNone, StoreCore::EvictCounts* ev = nullptr) {", "Rule rule = Rule::kNone, StoreCore::EvictCounts* ev = nullptr, void* = nullptr, Blind* blind = nullptr) {", 1)
anchor = '''    if (dd["w"] != b) return out.rose_at ? differs(e.n) : fail(e.n, e.word, "the wide digest " + std::string(b) + " differs from the recorded " + dd["w"]);'''
old = put(old, anchor, '''
    if (blind) {
      std::snprintf(b, sizeof b, "%016llx", (unsigned long long)blind_digest(core));
      (*blind)[e.n] = b;
    }''', before=False)
old = put(old, "int main(int argc, char** argv) {", block + "// BLIND-END\n\n")
old = put(old, '    if (a == "--replay" && i + 1 < argc) replay_file = argv[++i];', '''    if (a == "--blind" && i + 2 < argc) {
      const std::string in = argv[i + 1], out = argv[i + 2];
      return blind_trace(in, out);
    }
''')
open(old_path, "w").write(old)
PY
cd "$WORK"
g++ -std=c++20 -O1 -I. -DSTORE_CORE_TEST_RULES "-DSTORE_TRACES_DIR=\"$WORK/model/tests/traces\"" -o "$WORK/store_core_test_old" \
    model/tests/store_core_test.cpp model/store_core.cpp model/chunks.cpp model/store_trace.cpp -lz
for t in "$TRACES"/*.t1.gz; do
  b=$(basename "$t")
  "$WORK/store_core_test_old" --blind "$t" "$OUT/$b"
done
