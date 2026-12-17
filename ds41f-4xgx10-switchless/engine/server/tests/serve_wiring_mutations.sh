#!/bin/bash
# Each mutation puts a wiring defect into a copy of the
# tree: wiring_test must fail on it, and pass on the tree.
# Command: serve_wiring_mutations.sh [engine dir] (exit 0: the
# tree passes, every defect caught); needs g++, python3 TMPDIR holds the copy. JUDGES="wiring_test
# preload_test": the tests that must fail (any); default wiring_test.
set -u
E=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
exec python3 - "$E" "${JUDGES:-wiring_test}" <<'PY'
import os, shutil, subprocess, sys, tempfile

E, JUDGES = sys.argv[1], sys.argv[2].split()
T = tempfile.mkdtemp(prefix='wiring-mut-')
M = os.path.join(T, 'm')
shutil.copytree(E, M, ignore=shutil.ignore_patterns('build', '.git', '*.o'))
failed = 0


def build_run(tree, test):
    exe = os.path.join(T, test)
    src = os.path.join(tree, 'server', 'tests', test + '.cpp')
    if not os.path.exists(src):
        return None, 'no ' + test + '.cpp'
    c = subprocess.run(['g++', '-std=c++20', '-I' + tree, '-DENGINE_SRC="%s"' % tree, src, '-o', exe, '-lpthread'], capture_output=True, text=True)
    if c.returncode:
        return None, 'build: ' + (c.stderr.strip().splitlines() or ['?'])[0][:120]
    r = subprocess.run([exe], capture_output=True, text=True)
    first = next((l for l in r.stdout.splitlines() if l.startswith('FAIL')), '')
    return r.returncode, first[5:95]


for j in JUDGES:
    rc, why = build_run(E, j)
    if rc == 0:
        print('ok   the tree as it is passes %s' % j)
    else:
        print('FAIL the tree as it is does not pass %s (%s)' % (j, why)); failed = 1

# (name, file, old, new): `old` must occur exactly once; new '' deletes it
MUTS = [
    # S1: the streams and the copy at a request's end
    ("the store's image stream back at flags only", 'model/state.cu',
     'CUDA_CHECK(cudaStreamCreateWithPriority(&sg, cudaStreamNonBlocking, streamprio::stream_prios(lo, hi).imager));',
     'CUDA_CHECK(cudaStreamCreateWithFlags(&sg, cudaStreamNonBlocking));'),
    ("the store's image stream at the encoder's level (a tie with it)", 'model/state.cu', 'stream_prios(lo, hi).imager));', 'stream_prios(lo, hi).encoder));'),
    ("the in-place encoder's streams back at flags only", 'model/vit_area.cu',
     'CUDA_CHECK(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, streamprio::stream_prios(lo, hi).encoder));',
     'CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));'),
    ("a side stream at the main stream's level", 'model/model.cu', 'cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, sp.side)', 'cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, sp.main)'),
    ("the start line without the image stream's level", 'model/model.cu', ', sp.imager, sp.side,', ', sp.side,'),
    ("the start line does not say the side streams share the main stream's level", 'model/model.cu',
     '''sp.side_shares_main() ? " (the main stream's level: their small kernels no longer go ahead of its queued GEMV CTAs)" : ""''', '""'),
    ("the copy at a request's end ignores the encoder", 'server/serve.cpp', 'const bool beside = h > 0 && (m_.vision_busy() || pf_encoding());', 'const bool beside = false;'),
    ("the copy at a request's end does not look at the encoder's worker", 'server/serve.cpp', 'h > 0 && (m_.vision_busy() || pf_encoding())', 'h > 0 && pf_encoding()'),
    ("the budget beside the encoder is not used", 'server/serve.cpp', 'splitpace::end_units(beside, rest_units_budget_, end_units_)', 'rest_units_budget_'),
    ("the copy beside the encoder never learns from its time", 'server/serve.cpp', '    if (h > 0 && beside) end_units_ = splitpace::gap_units(budget0, (int)units, ns / 1e6);\n', ''),
    ("the copy at a request's end is skipped beside the encoder again", 'server/serve.cpp', '    const double t0 = now_s();\n    const uint64_t done0 = m_.split_stats().imaged;\n    // h <= 0:',
     '    if (beside) return;\n    const double t0 = now_s();\n    const uint64_t done0 = m_.split_stats().imaged;\n    // h <= 0:'),
    # S3: the SSD, burst and loan wiring
    ("burst_reader_state: a begun reader never waits", 'server/serve.cpp',
     'b.waits = x.begun ? x.r.pending >= 0 && (x.r.room || pull_waits(x)) : il::join_waits(x.joining, x.jw);', 'b.waits = false;'),
    ("burst_reader_state: an unbegun reader can always begin", 'server/serve.cpp', 'b.can_begin = beside && !x.start_waited && il::begin_fits(', 'b.can_begin = true; if (0) il::begin_fits('),
    ("the run decides the burst again (the spin and the 1.5 s freeze)", 'server/serve.cpp', 'const bool burst_now = burst_held_;', 'const bool burst_now = il_.burst_gap == 2 && burst_on();'),
    ("the pass holds members without asking the readers", 'server/serve.cpp', 'burst_held_ = il_.burst_gap == 2 && il::hold_members(burst_on(), s);', 'burst_held_ = il_.burst_gap == 2 && burst_on();'),
    ("the row set's use is not recorded (came_free never fires)", 'server/serve.cpp', '    loan_used_ = loan_used_ || r.rows_set == 1;\n', ''),
    ("a fork asked again loses its base", 'server/serve.cpp', 'rq.h.base_session_id = imgroom::base_after(answer, base_was, rq.h.base_session_id);', ''),
    ("the limits' raise goes out with a stale target", 'server/serve.cpp',
     'lease_goals(t);  // the target counts the groups tenant 2 holds now: one sent from before its grow would raise nothing', ''),
    ("the read-back back-off never counts its reads (the 20 Hz pauses)", 'server/serve.cpp', '        if (lags) ++cover_reads_;\n', ''),
    ("the read-back back-off is not asked", 'server/serve.cpp', 'limits_at_ = memlimit::limits_next_at(t, lags, cover_reads_);', 'limits_at_ = t + 1.0;'),
    ("the loop sleeps 250 ms again whatever the store's steps", 'server/serve.cpp', 'rot_.empty() ? idle_ms(250) : 0', 'rot_.empty() ? 250 : 0'),
    ("the idle wait sleeps 50 ms again", 'server/serve.cpp', 'io_.pop(e, idle_ms(50))', 'io_.pop(e, 50)'),
    ("the gap's budget ignores the last copy", 'server/serve.cpp', '    if (h <= 0) gap_units_ = splitpace::gap_units(budget0, (int)units, ns / 1e6);\n', ''),
    ("the gap's budget is not used", 'server/serve.cpp', 'std::min(rest_units_budget_, gap_units_)', 'rest_units_budget_'),
    ("the writer never yields to a due poll or grant", 'server/serve.cpp',
     'while (idle() && imager_work() && !splitpace::writer_yields(m_.tenant_active(), now_s() >= engram_poll_at_, lease_due_now())) {', 'while (idle() && imager_work()) {'),
    ("failures outlive their asks", 'server/serve.cpp',
     '    media_fails_ = lendpace::image_fails_kept(media_fails_, table_.book().waiting() > 0), work_fails_ = lendpace::image_fails_kept(work_fails_, !lease_wait_.empty());\n', ''),
    # the encoder's start vote
    ("a vote in a helper of the encoder's start", 'model/vit_cmd.cu', 'void Model::Impl::vit_drain(int key, bool encodes_only) {\n',
     'void Model::Impl::vit_drain(int key, bool encodes_only) {\n  { uint64_t m = 1, a4[4]; vit.bring->allgather_host(&m, a4, sizeof m, comm::kCallVit); }\n'),
    ("a second rendezvous in main's start vote", 'server/main.cpp', '      ring.allgather_host(&ok, all, sizeof ok, comm::kCallMain0 + 6);\n',
     '      ring.allgather_host(&ok, all, sizeof ok, comm::kCallMain0 + 6);\n      ring.allgather_host(&ok, all, sizeof ok, comm::kCallMain0 + 6);\n'),
    ("a rank that does not call the off vote after a verdict", 'server/main.cpp', '        m.vision_beside_off(ring);\n', ''),
    ("a session made for a request is not told its conversation", 'server/serve.cpp', '      ad.new_session = true;', '      ad.new_session = false;'),
    ("a kept session is told the key, not the owner's conversation", 'server/serve.cpp', 'const uint64_t conv = s.owner ? s.owner : id;', 'const uint64_t conv = id;'),
    ("the zone's sources are given after the kept sessions load", 'server/serve.cpp', '  s.install_zone_sources();\n  s.load_kept();', '  s.load_kept();\n  s.install_zone_sources();'),
    ("the session is looked up for every piece", 'server/serve.cpp', 'if (zone_s_ && zone_gen_ == sess_gen_ && zone_h_ == h && zone_s_->h == h) return zone_s_;', 'if (false) return zone_s_;'),
    ("the ids are read from their file", 'server/serve.cpp', 'if (!x || x->ids_out || pos < 0', 'if (!x || pos < 0'),
    ("a thread started outside the socket's class", 'server/serve.cpp', '  void sweep() {', '  void sweep_threaded() { std::thread([] {}).detach(); }\n  void sweep() {'),
    ("the verdict is not decided from the votes", 'server/main.cpp', 'const startvote::Verdict verdict = startvote::decide(all);', 'const startvote::Verdict verdict = startvote::Verdict::Ok;'),
]

for name, f, old, new in MUTS:
    path = os.path.join(M, f)
    shutil.copyfile(os.path.join(E, f), path)
    s = open(path).read()
    if s.count(old) != 1:
        print('FAIL %s: the text to change occurs %d times in %s (the mutation is out of date)' % (name, s.count(old), f)); failed = 1
        continue
    open(path, 'w').write(s.replace(old, new, 1))
    caught = ''
    for j in JUDGES:
        rc, why = build_run(M, j)
        if rc is None:
            caught = ''; print('FAIL %s: %s' % (name, why)); failed = 1; break
        if rc != 0:
            caught = "%s: '%s'" % (j, why); break
    else:
        print('FAIL %s: %s still pass with the defect' % (name, ' and '.join(JUDGES))); failed = 1
        shutil.copyfile(os.path.join(E, f), path)
        continue
    if caught:
        print("ok   %s: caught by %s" % (name, caught))
    shutil.copyfile(os.path.join(E, f), path)

shutil.rmtree(T, ignore_errors=True)
sys.exit(failed)
PY
