// The wiring: the lines that make the engine use the functions its host
// tests prove (host only). tests/serve_wiring_mutations.sh puts the defect
// each row stands for into a copy of the tree: this test must fail.
// Command: wiring_test (exit 0 = all pass)
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#ifndef ENGINE_SRC
#error "ENGINE_SRC: the engine's source directory"
#endif

namespace {
int fails = 0, checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

std::string read(const std::string& rel) {
  std::ifstream f(std::string(ENGINE_SRC) + "/" + rel);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

bool has(const std::string& s, const std::string& lit) { return s.find(lit) != std::string::npos; }

std::string region(const std::string& src, const std::string& from, const std::string& to) {
  const size_t a = src.find(from);
  if (a == std::string::npos) return "";
  const size_t b = src.find(to, a + from.size());
  return b == std::string::npos ? "" : src.substr(a, b - a);
}

std::string member(const std::string& src, const std::string& head) {
  const size_t a = src.find(head);
  if (a == std::string::npos) return "";
  const size_t b = src.find("\n  }\n", a);
  return b == std::string::npos ? "" : src.substr(a, b - a);
}

std::vector<std::string> sources() {
  namespace fs = std::filesystem;
  std::vector<std::string> out;
  for (const char* d : {"model", "common", "comm", "vision", "server", "kernels", "attn", "engram", "dspark"}) {
    const fs::path root = fs::path(ENGINE_SRC) / d;
    if (!fs::exists(root)) continue;
    for (const auto& e : fs::recursive_directory_iterator(root)) {
      if (!e.is_regular_file()) continue;
      const std::string p = e.path().string();
      if (p.find("/tests/") != std::string::npos) continue;
      const std::string ext = e.path().extension().string();
      if (ext == ".cu" || ext == ".cpp" || ext == ".cuh" || ext == ".h") out.push_back(p.substr(std::string(ENGINE_SRC).size() + 1));
    }
  }
  return out;
}
}  // namespace

int main() {
  const std::string state = read("model/state.cu"), vit_area = read("model/vit_area.cu"), model = read("model/model.cu"), serve = read("server/serve.cpp");
  const std::string main_cpp = read("server/main.cpp"), vit_cmd = read("model/vit_cmd.cu");

  {
    std::string bad;
    static const std::regex re(R"(\b(cudaStreamCreate|cudaStreamCreateWithFlags|cuStreamCreate)\s*\()");
    for (const std::string& f : sources()) {
      const std::string s = read(f);
      const size_t n = std::distance(std::sregex_iterator(s.begin(), s.end(), re), std::sregex_iterator());
      if (n) bad += " " + f + " (" + std::to_string(n) + ")";
    }
    check(bad.empty(), "W1 no engine source makes a stream with flags only (every one names its priority):" + (bad.empty() ? std::string(" none") : bad));
  }
  {
    const std::string b = member(state, "  void prepare() {");
    check(has(b, "cudaStreamCreateWithPriority(&sg, cudaStreamNonBlocking, streamprio::stream_prios(") && has(b, ").imager)"),
          "W2 the store's image stream sg is made at streamprio's imager level");
  }
  {
    check(has(vit_area, "cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, streamprio::stream_prios(lo, hi).encoder)"),
          "W3 the in-place encoder's compute streams (vit.vs) are made at the encoder's level");
    check(has(model, "cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, sp.main)") && has(model, "cudaStreamCreateWithPriority(&sa, cudaStreamNonBlocking, sp.side)") &&
              has(model, "cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, sp.side)") && has(model, "cudaStreamCreateWithPriority(&sr, cudaStreamNonBlocking, sp.side)") && has(model, "cudaStreamCreateWithPriority(&sc, cudaStreamNonBlocking, sp.side)"),
          "W3 the main stream is made at sp.main and the side streams (sa sb sr sc) at sp.side");
  }
  {
    const std::string line = region(model, "model: stream priorities:", ");\n");
    check(has(line, "sp.encoder") && has(line, "sp.main") && has(line, "sp.imager") && has(line, "sp.side,") && has(line, "sp.side_shares_main()"),
          "W4 the start line prints the encoder's, the main stream's, the store's image stream's and the side streams' levels, and says when the side streams share the main stream's");
  }
  {
    const std::string b = member(serve, "  void rest_copy(int h) {");
    check(!b.empty() && has(b, "const bool beside = h > 0 && (m_.vision_busy() || pf_encoding());") && has(b, "splitpace::end_units(beside, rest_units_budget_, end_units_)"),
          "W5 rest_copy: a copy at a request's end takes splitpace::end_units when the encoder works (m_.vision_busy() or pf_encoding())");
    check(has(b, "if (h > 0 && beside) end_units_ = splitpace::gap_units(budget0, (int)units, ns / 1e6);"),
          "W5 rest_copy: the units the next copy beside the encoder may write follow the time of the last one (gap_units)");
    const size_t first = b.find("return;"), issue = b.find("issue(c, true)");
    check(first != std::string::npos && issue != std::string::npos && b.find("return;", first + 1) > issue && has(b.substr(0, first), "rest_units_budget_ <= 0"),
          "W5 rest_copy returns before it issues a command only for no imager or no budget: a copy beside the encoder is never skipped");
  }
  {
    const std::string b = member(serve, "  il::BurstReader burst_reader_state(const Long& x) {");
    check(has(b, "b.waits = x.begun ? x.r.pending >= 0 && (x.r.room || pull_waits(x)) : il::join_waits(x.joining, x.jw);"),
          "W6 burst_reader_state: a begun reader waits for its pixels, the encoder, an output slot or room (pull_waits), a join for the pool");
    check(has(b, "b.can_begin = beside && !x.start_waited && il::begin_fits(pick_slot("), "W6 burst_reader_state: an unbegun reader can begin when begin_fits(pick_slot(...)) and none waits");
    check(has(serve, "burst_held_ = il_.burst_gap == 2 && il::hold_members(burst_on(), s);") && has(serve, "const bool burst_now = burst_held_;") &&
              !has(serve, "burst_now = il_.burst_gap == 2 && burst_on()"),
          "W6 the pass decides the burst (hold_members) and the run obeys it (burst_now = burst_held_)");
    check(has(serve, "loan_used_ = loan_used_ || r.rows_set == 1;") && has(serve, "rowsloan::came_free(loan_held(), loan_used_, loan_in_use())"),
          "W6 the row set's use is recorded where a prompt takes it, and came_free reads it");
    check(has(serve, "const uint64_t base_was = rq.h.base_session_id;") && has(serve, "rq.h.base_session_id = imgroom::base_after(answer, base_was, rq.h.base_session_id);"),
          "W6 a fork asked again keeps its base (imgroom::base_after)");
    const std::string raise = region(serve, "if (g_limiter && (table_.open() > 0 || have > 0) && t >= limits_at_) {", "Cmd c{};");
    check(has(raise, "lease_goals(t);"), "W6 the limits' raise recomputes the goals before it reads the target (lease_goals(t) first)");
    check(has(serve, "if (!lags || target != cover_target_) cover_reads_ = 0;") && has(serve, "limits_at_ = memlimit::limits_next_at(t, lags, cover_reads_);") &&
              has(serve, "if (lags) ++cover_reads_;"),
          "W6 the read-back's back-off: the count resets with a new target, grows while the cover lags, and sets the next read (limits_next_at)");
    const std::string idle = member(serve, "  int idle_ms(int most) {");
    check(has(idle, "lendpace::idle_ms(d, now_s(), most)") && has(serve, "rot_.empty() ? idle_ms(250) : 0") && has(serve, "io_.pop(e, idle_ms(50))"),
          "W6 the loop's two sleeps (250 ms, 50 ms at most) follow the store's steps (lendpace::idle_ms)");
    const std::string rest = member(serve, "  void rest_copy(int h) {");
    check(has(rest, "if (h <= 0) gap_units_ = splitpace::gap_units(budget0, (int)units, ns / 1e6);") && has(rest, "std::min(rest_units_budget_, gap_units_)"),
          "W6 the gap copy's budget follows the last copy (gap_units) and is the budget used");
    check(has(serve, "while (idle() && imager_work() && !splitpace::writer_yields(m_.tenant_active(), now_s() >= engram_poll_at_, lease_due_now())) {"),
          "W6 the writer ends its pass for a due poll or grant (writer_yields)");
    const std::string goals = member(serve, "  void lease_goals(double t) {");
    check(has(goals, "media_fails_ = lendpace::image_fails_kept(media_fails_, table_.book().waiting() > 0), work_fails_ = lendpace::image_fails_kept(work_fails_, !lease_wait_.empty());"),
          "W6 an image's or a work area's failures are kept only while an ask waits (image_fails_kept)");
  }
  {
    const size_t a = main_cpp.find("m.vision_beside_start("), b = main_cpp.find("startvote::decide(", a == std::string::npos ? 0 : a);
    const std::string between = a == std::string::npos || b == std::string::npos ? "" : main_cpp.substr(a, b - a);
    size_t votes = 0;
    for (size_t at = between.find("allgather_host("); at != std::string::npos; at = between.find("allgather_host(", at + 1)) ++votes;
    check(!between.empty() && votes == 1 && has(between, "comm::kCallMain0 + 6"), "W7 main.cpp: between vision_beside_start and startvote::decide the one host all-gather is main's own (kCallMain0 + 6)");
    check(has(main_cpp, "const startvote::Verdict verdict = startvote::decide(all);"), "W7 main.cpp: the verdict is decided from the votes (startvote::decide(all))");
    const std::string off = region(main_cpp, "if (verdict != startvote::Verdict::Ok) {", "if (verdict == startvote::Verdict::GatherMismatch)");
    check(has(off, "m.vision_beside_off(ring);"), "W7 main.cpp: every rank calls vision_beside_off after a verdict that is not Ok");
    size_t calls = 0, vit_calls = 0, off_calls = 0;
    for (size_t at = vit_cmd.find("allgather_host("); at != std::string::npos; at = vit_cmd.find("allgather_host(", at + 1)) {
      ++calls;
      const std::string tail = vit_cmd.substr(at, 120);
      vit_calls += has(tail, "comm::kCallVit"), off_calls += has(tail, "comm::kCallMain0 + 7");
    }
    check(calls == 4 && vit_calls == 3 && off_calls == 1,
          "W7 vit_cmd.cu holds four host all-gathers: the image vote, the unit's vote and a stored image's load vote (kCallVit) and vision_beside_off's (kCallMain0 + 7), so no helper of the start holds a fifth (" +
              std::to_string(calls) + " found)");
  }
  {  // W8
    const std::string serve = read("server/serve.cpp"), cmd = read("server/cmd.cpp"), adm = read("server/admission_ops.h");
    check(has(adm, "if (in.new_session) v.push_back({kStConv, in.s_h,") && has(serve, "ad.new_session = true;") && has(serve, "ad.s_h = S->h, ad.conv = h.session_id;"),
          "W8 serve.cpp: a session made for a request is told its conversation (h.session_id, the key it is made under), with the attach");
    const std::string kept = region(serve, "// every kept session's conversation is told to the store", "if (!v.empty()) state(v);");
    check(has(kept, "const uint64_t conv = s.owner ? s.owner : id;") && has(kept, "kStConv, s.h,"), "W8 serve.cpp: each kept session is told its conversation (the owner when the entry is an alternate)");
    check(has(cmd, "case kStConv: m.state_set_conv(o.h,"), "W8 cmd.cpp: the operation reaches the store on every rank");
    check(has(serve, "s.install_zone_sources();\n  s.load_kept();"), "W8 serve.cpp: the zone's sources are given to the store before the kept sessions load");
    check(has(serve, "if (zone_s_ && zone_gen_ == sess_gen_ && zone_h_ == h && zone_s_->h == h) return zone_s_;"), "W8 serve.cpp: the session is looked up once a pass (cached by handle and by the set of sessions)");
    const std::string ids = member(serve, "bool zone_ids(int h, int pos, int count, std::vector<uint8_t>* out) {");
    check(has(ids, "x->ids_out") && has(ids, "std::memcpy(out->data(), x->hist.data() + pos") && !has(ids, "idsfile::read"), "W8 serve.cpp: the ids are copied from memory; a session whose ids are out in their file gives none, and no file is read");
    // the sessions are the server thread's alone: the front-end socket's threads (class Io) are the only threads serve.cpp starts, and they never touch the sessions
    const std::string io = region(serve, "class Io {", "struct Session {");
    std::string rest = serve;
    if (!io.empty()) rest.erase(serve.find(io), io.size());
    std::string io_code;  // the class without its comment lines
    {
      std::istringstream in(io);
      for (std::string line; std::getline(in, line);) {
        const size_t a = line.find_first_not_of(' ');
        if (a == std::string::npos || line.compare(a, 2, "//") != 0) io_code += line + "\n";
      }
    }
    check(!io.empty() && has(io, "std::thread([this] {") && !has(io_code, "sess_") && !has(io_code, "Session") && !has(io_code, "Server") && !has(rest, "std::thread(") && !has(rest, "std::async(") && !has(rest, "pthread_create("),
          "W8 serve.cpp: the only threads are the front-end socket's (class Io), which names no session and no server: the sessions are the server thread's alone, so the store's callbacks read them with no lock");
  }
  std::printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
