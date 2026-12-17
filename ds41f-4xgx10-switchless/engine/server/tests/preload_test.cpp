// The encoder beside decode loads every kernel it can launch before anything decodes (a kernel loaded lazily at its first launch beside
// decode's spinning collectives deadlocks the engine). Read from the sources, host
// only: every __global__ kernel of vision/vit_kernels.cu is named in vit::load_kernels and every one of comm/collectives.cu in
// comm::load_kernels, and the worker (model/vit_cmd.cu vit_beside_loop) calls both, in its context, before its first image. A kernel
// added later without its load fails here. The negative control: the same reading of a source whose load list lacks a kernel fails.
#include <cstdio>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <string>

#include "comm/grid_blocks.h"

#ifndef ENGINE_SRC
#error "ENGINE_SRC: the engine's source directory"
#endif

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

std::string read(const std::string& rel) {
  std::ifstream f(std::string(ENGINE_SRC) + "/" + rel);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

// the kernels a source defines: every `__global__ void [__launch_bounds__(...)] name(`
std::set<std::string> kernels(const std::string& src) {
  std::set<std::string> k;
  static const std::regex re(R"(__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z_][A-Za-z_0-9]*)\s*\()");
  for (std::sregex_iterator it(src.begin(), src.end(), re), end; it != end; ++it) k.insert((*it)[1].str());
  return k;
}

// the body of the function `int load_kernels(` (to its first line that is a lone "}"); "" when there is none
std::string body_of(const std::string& src, const std::string& head) {
  const size_t at = src.find(head);
  if (at == std::string::npos) return "";
  const size_t end = src.find("\n}\n", at);
  return src.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

// the body of the class member whose head is `head` (to its first line that is a lone "  }"); "" when there is none
std::string member_of(const std::string& src, const std::string& head) {
  const size_t at = src.find(head);
  if (at == std::string::npos) return "";
  const size_t end = src.find("\n  }\n", at);
  return src.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

// the kernels of `src` that its load_kernels does not name; "(none)" when it has no load_kernels
std::set<std::string> unloaded(const std::string& src) {
  const std::string b = body_of(src, "int load_kernels(");
  if (b.empty()) return {"(no int load_kernels)"};
  std::set<std::string> miss;
  for (const std::string& k : kernels(src))
    if (!std::regex_search(b, std::regex("\\b" + k + "\\b"))) miss.insert(k);
  return miss;
}

// The work area's change (model/vit_area.cu VitBody::begin): the old block is freed on the engine thread, before the body's thread
// starts, after a device synchronise; the body's thread frees no old block. A cudaFree on a thread of its own synchronises the whole
// device and holds back this rank's launches at a time no other rank shares, while the other ranks' steps wait for them in their
// collectives, a hang (rows_lend.cu frees the prefill loan's blocks the same way). With --leases the areas are given back
// while the engine serves. "" when the rule holds, else what breaks it.
std::string area_free_on_engine_thread(const std::string& src) {
  const std::string b = body_of(src, "  bool begin(uint64_t bytes) {");
  if (b.empty()) return "no VitBody::begin";
  const size_t th = b.find("std::thread(");
  if (th == std::string::npos) return "no body thread";
  const std::string before = b.substr(0, th), lambda = b.substr(th);
  if (std::regex_search(lambda, std::regex(R"(cudaFree\(\s*v->area\b)"))) return "the body's thread frees the old block";
  const size_t sync = before.find("cudaDeviceSynchronize()"), fr = before.find("cudaFree(V.area)");
  if (sync == std::string::npos || fr == std::string::npos || sync > fr) return "the engine thread does not synchronise and free the old block";
  // the device synchronise waits for the encoder's gathers too: every image queued beside decode has ended first, here, in the body
  // itself (not only in a caller), or the synchronise is the deadlock it avoids (the gathers spin for peers whose next launch waits)
  const size_t drain = before.find("m.vit_drain(0)");
  if (drain == std::string::npos || drain > sync) return "the beside worker is not drained before the device synchronise";
  return "";
}

// The work area's change runs at one command point on every rank: Model::tenant_lend is called only by the start's hand-over (main.cpp,
// every rank, before serving), the command loop's kCmdLend (cmd.cpp run_lend, ranks 1-3) and rank 0's lend_tick after it issued the
// command (serve.cpp). "" when so, else what breaks it.
std::string lend_one_command_point(const std::string& cmd, const std::string& serve, const std::string& mainsrc) {
  auto count = [](const std::string& s, const std::string& what) {
    size_t n = 0;
    for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + 1)) ++n;
    return n;
  };
  if (count(cmd, "m.tenant_lend(") != 1 || body_of(cmd, "int run_lend(").find("m.tenant_lend(") == std::string::npos)
    return "cmd.cpp calls tenant_lend outside run_lend";
  const size_t kc = cmd.find("c.op == kCmdLend"), rl = cmd.find("run_lend(m, c)", kc);
  if (kc == std::string::npos || rl == std::string::npos || rl - kc > 200) return "the command loop's kCmdLend does not run run_lend";
  if (count(serve, "tenant_lend(") != 0) return "serve.cpp calls tenant_lend directly";
  if (count(serve, "run_lend(") != 1) return "serve.cpp runs run_lend more than once";
  const std::string tick = body_of(serve, "  void lend_tick() {");
  const size_t is = tick.find("issue(c"), rn = tick.find("run_lend(m_, c)");
  if (is == std::string::npos || rn == std::string::npos || is > rn) return "lend_tick does not issue the command before it runs it";
  const std::string mb = body_of(mainsrc, "int main(int argc, char** argv) {");
  if (count(mainsrc, "tenant_lend(") != count(mb, "tenant_lend(")) return "main.cpp calls tenant_lend outside main";
  return "";
}

std::string join(const std::set<std::string>& s) {
  std::string o;
  for (const std::string& x : s) o += (o.empty() ? "" : " ") + x;
  return o.empty() ? "-" : o;
}
}  // namespace

int main() {
  // the negative control: a load list that lacks a kernel is seen
  const std::string fake = "__global__ void k_a(int x) {}\n__global__ void __launch_bounds__(256) k_b(int x) {}\n"
                           "int load_kernels(double* ms) {\n  f(k_a);\n}\n";
  check(unloaded(fake) == std::set<std::string>{"k_b"}, "control: a load list without k_b is caught (" + join(unloaded(fake)) + ")");

  const std::string vit = read("vision/vit_kernels.cu"), coll = read("comm/collectives.cu"), cmd = read("model/vit_cmd.cu");
  check(!vit.empty() && !coll.empty() && !cmd.empty(), "the sources are read from " + std::string(ENGINE_SRC));
  check(kernels(vit).size() >= 13 && kernels(coll).size() >= 11, "kernels found: encoder " + std::to_string(kernels(vit).size()) +
                                                                     ", collectives " + std::to_string(kernels(coll).size()));
  check(unloaded(vit).empty(), "vit::load_kernels names every encoder kernel (missing: " + join(unloaded(vit)) + ")");
  check(unloaded(coll).empty(), "comm::load_kernels names every collective kernel (missing: " + join(unloaded(coll)) + ")");
  // the worker loads both in its context before its first image: the calls come before its loop
  const std::string w = body_of(cmd, "void Model::Impl::vit_beside_loop() {");
  const size_t ctx = w.find("cuCtxSetCurrent"), loop = w.find("for (;;)"), lv = w.find("vit::load_kernels("), lc = w.find("comm::load_kernels(");
  check(!w.empty() && ctx != std::string::npos && loop != std::string::npos && lv != std::string::npos && lc != std::string::npos &&
            ctx < lv && ctx < lc && lv < loop && lc < loop,
        "the worker calls vit::load_kernels and comm::load_kernels in its green context before its first image");
  {
    const std::string bs = body_of(cmd, "bool Model::vision_beside_start(int sms, comm::Ring& ring) {");
    const size_t gcs = bs.find("cuGreenCtxStreamCreate("), sp = bs.find("cudaStreamCreateWithPriority("), ev = bs.find("DSGB10_VIT_COMPUTE");
    check(!bs.empty() && sp != std::string::npos && ev != std::string::npos,
          "H8 the compute streams (bst, bvs) are made in the primary context at the lowest priority (cudaStreamCreateWithPriority), the control read from DSGB10_VIT_COMPUTE");
    check(gcs != std::string::npos && bs.find("bcomm") != std::string::npos && bs.find("bcompute_green") != std::string::npos,
          "H8 the gathers' stream (bcomm) is made in the green context, and the mode is kept (bcompute_green) for the worker and the teardown");
    const size_t th = bs.find("I.vit.bth = std::thread"), lv = bs.find("vit::load_kernels("), lc = bs.find("comm::load_kernels("), guard = bs.find("if (!I.vit.bcompute_green) {  // every kernel");
    check(th != std::string::npos && lv != std::string::npos && lc != std::string::npos && lv < th && lc < th && guard != std::string::npos && guard < lv && guard < lc &&
              bs.substr(guard, std::min(lv, lc) - guard).find("else") == std::string::npos && bs.find("if (I.vit.bcompute_green) {  // every kernel") == std::string::npos,
          "H9 vision_beside_start loads the vision and the comm kernels in the primary context (under !bcompute_green: the primary-compute mode) before the worker starts (nothing is served yet)");
    const std::string wk = body_of(cmd, "void Model::Impl::vit_beside_loop() {");
    const size_t cc = wk.find("cuCtxSetCurrent");
    check(cc != std::string::npos && wk.rfind("bcompute_green", cc) != std::string::npos && cc - wk.rfind("bcompute_green", cc) < 80,
          "H8 the worker makes the green context current only when the compute is there (the control): otherwise it keeps the primary one");
    check(wk.find("vit.bcompute_green ? nullptr : vit.bcomm") != std::string::npos,
          "H8 a single image's gathers beside decode go to the green context's stream (vit_run_on's gather stream) when its compute is in the primary context");
    const std::string ro = body_of(cmd, "int Model::Impl::vit_run_on(");
    check(ro.find("cudaStreamWaitEvent(gs, ") != std::string::npos && ro.find("cudaStreamWaitEvent(s, ") != std::string::npos,
          "H8 vit_run_on hands each gather to the gather stream and back to the compute stream with events (a lockstep, as one stream was)");
  }
  {
    const std::string un = body_of(cmd, "int Model::Impl::vit_unit_on(");
    const std::string ro2 = body_of(cmd, "int Model::Impl::vit_run_on(");
    const std::string ru = body_of(cmd, "int Model::Impl::vit_run(");
    const std::string wk2 = body_of(cmd, "void Model::Impl::vit_beside_loop() {");
    check(un.find("n < 1 || n > Model::kVitUnitMax") != std::string::npos, "P1 vit_unit_on takes a unit of one image (a lone image is the chunked path's)");
    check(un.find("vit::gather_defaults(") != std::string::npos && un.find("c.chunks = ") != std::string::npos && un.find("allgather_multi(*env.ch, &seg, 1, cs, env.gather_blocks, ") != std::string::npos,
          "P2 a unit's images take their chunks from gather_defaults and its all-gathers the ring piece");
    check(ro2.find("vit::gather_defaults(") != std::string::npos && ro2.find("allgather_multi(c, &seg, 1, gs, gblocks, ") != std::string::npos &&
              ro2.find("allgather_multi(c, &seg, 1, s, gblocks, ") != std::string::npos,
          "P3 a range's lockstep gathers (vit_run_on) take the ring piece, on either stream");
    check(ru.find("vit_one_as_unit(") != std::string::npos && ru.find("vit_unit(") != std::string::npos && wk2.find("vit_one_as_unit(") != std::string::npos && wk2.find("vit_unit_on(") != std::string::npos,
          "P4 a lone whole image, in place and beside decode, runs as a unit of one when gather_defaults chunks it");
    check(un.find("su.launch_window = env.dst &&") != std::string::npos && un.find("vit::launch_window_gathers(imgs[0].runs[0].chunks)") != std::string::npos,
          "P6 the launch window (two blocks of gathers, H7) is on beside decode (the worker's thread: env.dst) and off in place (the engine's main thread)");
    {
      const std::string bs3 = body_of(cmd, "bool Model::vision_beside_start(int sms, comm::Ring& ring) {");
      const std::string ms4 = read("server/main.cpp");
      check(!bs3.empty() && bs3.find("allgather_host(") == std::string::npos && bs3.find("kCallVit") == std::string::npos,
            "P7 vision_beside_start makes no cross-rank call (its returns are rank-local; main's vote is the one rendezvous)");
      check(ms4.find("startvote::word(") != std::string::npos && ms4.find("startvote::decide(") != std::string::npos && ms4.find("vision_gather_today()") != std::string::npos,
            "P8 main's vote word carries DSGB10_VIT_GATHER (startvote::word) and its verdict is startvote::decide's");
      check(cmd.find("\"green\"") != std::string::npos && cmd.find("DSGB10_TEST_FAULTS") != std::string::npos && bs3.find("vit_start_fault(") != std::string::npos,
            "P9 a fault build can take rank R's green context away (DSGB10_VIT_FAIL=rank:R,at:green) at the first line of vision_beside_start");
    }
    {
      const std::string md = read("model/model.cu"), bc = read("kernels/tests/bench_chain.cu");
      check(md.find("cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, sp.main)") != std::string::npos && md.find("cudaStreamCreateWithFlags(&st, ") == std::string::npos &&
                md.find("streamprio::stream_prios(") != std::string::npos,
            "P10 the main stream st is created at streamprio::stream_prios's main level (one above the encoder), not with flags only");
      check(md.find("model: stream priorities") != std::string::npos, "P10 the engine prints the priority range and the three levels at its start");
      check(cmd.find("cudaStreamCreateWithPriority(x, cudaStreamNonBlocking, vit_encoder_priority())") != std::string::npos &&
                cmd.find("cuGreenCtxStreamCreate(&c, g, CU_STREAM_NON_BLOCKING, vit_encoder_priority())") != std::string::npos,
            "P11 the encoder's streams (primary and green) are created at vit_encoder_priority() = stream_prios(...).encoder");
      check(bc.find("--chain-prio") != std::string::npos && bc.find("streamprio::stream_prios(") != std::string::npos && bc.find("cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, ") != std::string::npos,
            "P12 bench_chain's --chain-prio tie|above puts the chain's main stream at the engine's old level and at the new one");
    }
    {
      const std::string cs5 = read("comm/collectives.cu"), ch5 = read("comm/collectives.h"), rt5 = read("vision/tests/vit_ring_test.cu");
      check(ch5.find("ThinCarve") != std::string::npos && cs5.find("AgShape::ThinCarve") != std::string::npos &&
                cs5.find("cudaFuncSetAttribute((const void*)allgather_multi_thin_kernel, cudaFuncAttributePreferredSharedMemoryCarveout") != std::string::npos,
            "P13 AgShape::ThinCarve: the thin kernel with cudaFuncAttributePreferredSharedMemoryCarveout set (collectives.cu)");
      check(rt5.find("AgShape::ThinCarve") != std::string::npos && rt5.find("C2ktc") != std::string::npos, "P13 chunkmore has the arms with the thin shape and the carveout (C2ktc, P1ktc)");
    }
    {
      const std::string ov = read("vision/vit_overlap.cpp"), oh = read("vision/vit_overlap.h");
      const std::string one = body_of(cmd, "bool Model::Impl::vit_one_as_unit(int nh, int nw) const {");
      const std::string bsd = body_of(cmd, "bool Model::vision_beside_start(int sms, comm::Ring& ring) {");
      check(oh.find("constexpr int kOverlapMaxChunks = 16") != std::string::npos && ov.find("kOverlapMaxChunks") != std::string::npos && ov.find("die(\"run_overlapped: image %d has %d row chunks") != std::string::npos,
            "m2 run_overlapped dies for an image of more row chunks than its event ring holds (kOverlapMaxChunks = 16), not on a wait for a re-recorded event");
      check(!one.empty() && one.find("area_bytes") == std::string::npos && one.find("gather_defaults(") != std::string::npos,
            "m3 vit_one_as_unit decides from the grid and the control alone (the same on every rank); vit_unit_on dies when the area is short");
      check(bsd.find("if (const cudaError_t e = cudaStreamCreateWithPriority(") != std::string::npos && bsd.find("CUDA_CHECK(cudaStreamCreateWithPriority") == std::string::npos,
            "m4 a failing cudaStreamCreateWithPriority in vision_beside_start is the rank's soft failure (main's vote), not an abort");
    }
    check(cmd.find("DSGB10_VIT_GATHER") != std::string::npos && cmd.find("\"today\"") != std::string::npos, "P5 DSGB10_VIT_GATHER=today puts the old behaviour back (the control)");
  }
  // a grid-barrier collective's blocks all resident at once: at most one 1024-thread block an SM of its context
  check(comm::grid_blocks(8) <= 8 && comm::grid_blocks(16) <= 16 && comm::grid_blocks(48) == 16 && comm::grid_blocks(1) == 1,
        "the all-gather's blocks fit the SMs it runs on: 8 SMs " + std::to_string(comm::grid_blocks(8)) + ", 16 SMs " +
            std::to_string(comm::grid_blocks(16)) + ", the whole GPU (48) " + std::to_string(comm::grid_blocks(48)));
  // and the encoder's all-gather passes it the SMs it has (beside decode: its green context's)
  const std::string run = body_of(cmd, "int Model::Impl::vit_run_on(");
  check(std::regex_search(run, std::regex(R"(comm::allgather_multi\(c,\s*&seg,\s*1,\s*s,\s*[A-Za-z_])")),
        "vit_run_on gives its all-gather a block count (comm::grid_blocks of its context's SMs)");
  // every kernel of the engine loaded at its context's start when the encoder runs beside decode: a kernel the main thread launches for
  // the first time while the encoder's gathers spin (ops::inject_quarters, say, an image prefill's first piece, on ranks 1-3) holds the
  // driver's lock while its load waits for those gathers, whose peers' next launches need the same lock: every rank stops.
  // main.cpp sets CUDA_MODULE_LOADING=EAGER before its first CUDA call
  const std::string mainsrc = read("server/main.cpp");
  const std::string mb = body_of(mainsrc, "int main(int argc, char** argv) {");
  const size_t eager = mb.find("\"CUDA_MODULE_LOADING\", \"EAGER\""), first_cuda = mb.find("cudaSetDevice");
  check(!mb.empty() && eager != std::string::npos && first_cuda != std::string::npos && eager < first_cuda,
        "with the encoder beside decode main sets CUDA_MODULE_LOADING=EAGER before its first CUDA call (no kernel is loaded beside the encoder's gathers)");
  // the work area's old block freed on the engine thread, never on the body's (with --leases the areas come and go while serving)
  const std::string bad_area = "  bool begin(uint64_t bytes) {\n    v->th = std::thread([v, bytes] {\n      if (v->area) {\n"
                               "        cudaFree(v->area);\n      }\n    });\n    return true;\n  }\n";
  check(area_free_on_engine_thread(bad_area) == "the body's thread frees the old block",
        "control: a body thread that frees the old block is caught (" + area_free_on_engine_thread(bad_area) + ")");
  const std::string ar = area_free_on_engine_thread(read("model/vit_area.cu"));
  check(ar.empty(), "the work area's old block is freed on the engine thread after the beside worker's drain and a device synchronise, "
                    "not on the body's thread (" + (ar.empty() ? std::string("ok") : ar) + ")");
  const std::string no_drain = "  bool begin(uint64_t bytes) {\n    if (V.area) {\n      cudaDeviceSynchronize();\n      cudaFree(V.area);\n    }\n"
                               "    v->th = std::thread([v, bytes] {\n    });\n  }\n";
  check(area_free_on_engine_thread(no_drain) == "the beside worker is not drained before the device synchronise",
        "control: a synchronise with no drain before it is caught (" + area_free_on_engine_thread(no_drain) + ")");
  const std::string lp = lend_one_command_point(read("server/cmd.cpp"), read("server/serve.cpp"), mainsrc);
  check(lp.empty(), "the work area's change runs at one command point on every rank (start, kCmdLend, lend_tick after issue) (" +
                        (lp.empty() ? std::string("ok") : lp) + ")");
  const std::string fake_cmd = "int run_lend(x) {\n  m.tenant_lend(1);\n}\n  } else if (c.op == kCmdLend) {\n    run_lend(m, c);\n";
  check(lend_one_command_point(fake_cmd, "  void lend_tick() {\n  run_lend(m_, c);\n  issue(c);\n}\n", "") ==
            "lend_tick does not issue the command before it runs it",
        "control: rank 0 running the change before it issues the command is caught");
  // the main streams' grid-barrier collectives fit the SMs the encoder's gathers leave: ONE static ceiling, set once at the encoder's
  // start and held for the engine's life (main never waits on the encoder). No timed cap (set when a unit is queued, with a device
  // synchronise, and lifted some time after the last unit): with the static ceiling held, text measures as without it (the tokens lost
  // within the recorded spread, the first token's time unchanged)
  {
    comm::set_main_grid_full(48);
    check(comm::clamp_main_blocks(48) == 48 && comm::main_grid_cap() == 48, "no encoder beside decode: a main collective takes the whole GPU");
    comm::set_main_grid_beside(40);
    check(comm::clamp_main_blocks(48) == 40 && comm::clamp_main_blocks(16) == 16 && comm::clamp_main_blocks(0) == 1 && comm::main_grid_cap() == 40,
          "the encoder beside decode started: 48 -> 40 for good, units or none (16 stays 16, 0 -> 1): 48 -> " + std::to_string(comm::clamp_main_blocks(48)));
    comm::set_main_grid_full(48);
    check(comm::clamp_main_blocks(48) == 48, "(the test's reset: the whole GPU again)");
  }
  // every grid-barrier launch of the main streams takes its blocks through the cap: no literal 48 clamp is left
  const std::string cs = read("comm/collectives.cu"), pf = read("kernels/prefill.cu");
  auto count = [](const std::string& s, const std::string& w) {
    size_t n = 0;
    for (size_t at = s.find(w); at != std::string::npos; at = s.find(w, at + 1)) ++n;
    return n;
  };
  check(count(cs, "> 48 ? 48") == 0 && count(pf, "> 48 ? 48") == 0,
        "comm/collectives.cu and kernels/prefill.cu clamp no grid at a literal 48 (left: " + std::to_string(count(cs, "> 48 ? 48")) + ", " +
            std::to_string(count(pf, "> 48 ? 48")) + ")");
  check(count(cs, "launch_blocks(") >= 7 && count(pf, "launch_blocks(") >= 1,
        "grid_for, the six bulk collectives and moe_combine_rs take their blocks through launch_blocks, the cap's one door (" +
            std::to_string(count(cs, "launch_blocks(")) + " in collectives.cu, " + std::to_string(count(pf, "launch_blocks(")) + " in prefill.cu)");
  // the encoder's start gives the GPU's SMs and sets the ceiling before its worker starts; no unit sets, counts or lifts a cap, and none
  // is queued behind a device synchronise
  const std::string bs = body_of(cmd, "bool Model::vision_beside_start(int sms, comm::Ring& ring) {");
  {
    const size_t full_at = bs.find("comm::set_main_grid_full("), bes_at = bs.find("comm::set_main_grid_beside("), th_at = bs.find("std::thread(");
    check(full_at != std::string::npos && bes_at != std::string::npos && th_at != std::string::npos && full_at < bes_at && bes_at < th_at,
          "vision_beside_start gives comm the GPU's SMs and sets the static ceiling before its worker starts");
  }
  check(cmd.find("main_grid_arm(") == std::string::npos && cmd.find("main_grid_units(") == std::string::npos &&
            cmd.find("DSGB10_MAIN_GRID_PINNED") == std::string::npos,
        "model/vit_cmd.cu sets no cap per unit, counts no live units and pins nothing: no timed path is left");
  {
    const std::string gb = read("comm/grid_blocks.h");
    check(gb.find("main_grid_arm") == std::string::npos && gb.find("main_grid_units") == std::string::npos && gb.find("linger") == std::string::npos &&
              gb.find("pinned") == std::string::npos && gb.find("idle_ns") == std::string::npos && gb.find("clamp_capture_blocks") == std::string::npos,
          "comm/grid_blocks.h holds one ceiling: no arm, no unit count, no linger, no pin, no second clamp for captures");
  }
  for (const char* q : {"void Model::vision_run_beside_unit(", "void Model::vision_run_beside("}) {
    const std::string b = body_of(cmd, q);
    check(!b.empty() && b.find("cudaDeviceSynchronize()") == std::string::npos && b.find("V.q.push_back(") != std::string::npos,
          std::string(q) + ": queues its job with no device synchronise");
  }
  // the leases' goals (tenant 2's size, the work areas' take and give-back after the linger) follow the clock during a decoding run
  // too: a run of long replies lasts minutes, and the run pauses for a change only when lend_begin_id sees one wanted (goals set only at
  // the loop's top would keep the work areas taken while decoders run, until the next request ends the run)
  {
    const std::string sv = read("server/serve.cpp");
    const std::string pd = body_of(sv, "  bool lend_pause_due(double now = -1, lendpace::Why* why = nullptr) {");
    const std::string lt = body_of(sv, "  void lease_tick() {");
    const std::string lg = body_of(sv, "  void lease_goals(double t) {");
    const size_t g_at = pd.find("lease_goals("), b_at = pd.find("lend_begin_id(");
    check(!pd.empty() && g_at != std::string::npos && b_at != std::string::npos && g_at < b_at,
          "a decoding run's pause check sets the leases' goals by the clock before it asks whether a change is wanted");
    check(lt.find("lease_goals(") != std::string::npos, "the loop's lease_tick sets them the same way");
    // ... and an image request waiting for its lease's grant or its admission pauses the run the same way (st.lease_due)
    check(pd.find("st.lease_due = ") != std::string::npos, "a decoding run's pause check asks whether an image request's lease is due (grant or admission)");
    auto writes = [](const std::string& src, const std::string& what) {
      size_t n = 0;
      for (size_t at = src.find(what); at != std::string::npos; at = src.find(what, at + 1)) ++n;
      return n;
    };
    check(!lg.empty() && writes(sv, "work_goal_mib_ = ") == writes(lg, "work_goal_mib_ = ") && writes(sv, "media_goal_mib_ = ") == writes(lg, "media_goal_mib_ = "),
          "the goals are written in lease_goals only (one rule, run from both places)");
  }
  // the DONE line's decode time ends at the request's DONE: a request that ends inside a batch is sent its DONE then (done_sent), and
  // finish() runs only when the run ends (measured to the run's end, an image request's 8 tokens 70-90 ms apart would log the other
  // decoders' 40 s run as its decode time, while its DONE frame's decode_us is right)
  {
    const std::string sv = read("server/serve.cpp");
    size_t sent = 0, stamped = 0;
    for (size_t at = sv.find("f.done_sent = true"); at != std::string::npos; at = sv.find("f.done_sent = true", at + 1)) {
      ++sent;
      const size_t eol = sv.find('\n', at), next = sv.find('\n', eol + 1);
      if (sv.substr(at, next - at).find("f.t_done = ") != std::string::npos) ++stamped;
    }
    const std::string fin = body_of(sv, "  void finish(Flight& f, uint32_t why) {");
    const size_t td = fin.find("const double t_dec"), line_end = fin.find('\n', td);
    check(sent >= 3 && stamped == sent, "every in-batch DONE stamps its time (f.t_done): " + std::to_string(stamped) + " of " + std::to_string(sent));
    check(td != std::string::npos && fin.substr(td, line_end - td).find("t_done") != std::string::npos,
          "finish()'s DONE line measures the decode to the DONE's time when it went out inside a batch, not to the run's end");
  }
  // a collective captured into a step graph takes the encoder's fixed ceiling while beside decode is on; the fixed
  // 40-block all-reduces need 40 SMs outside the green context, so --vit-beside-sms leaves at least that many or the start is refused
  {
    comm::set_main_grid_full(48);
    comm::set_main_grid_beside(40);
    check(comm::clamp_main_blocks(48) == 40, "a collective captured into a graph takes the encoder's fixed ceiling, the same as an eager one (40: 48 -> " +
                                                 std::to_string(comm::clamp_main_blocks(48)) + ")");
    comm::set_main_grid_full(48);
    check(comm::clamp_main_blocks(48) == 48, "no encoder beside decode: a captured collective takes the whole GPU");
    check(comm::kMainFixedGrid == 40 && comm::beside_sms_ok(48, 8) && !comm::beside_sms_ok(48, 9) && !comm::beside_sms_ok(48, 48) &&
              comm::beside_sms_max(48) == 8,
          "--vit-beside-sms: 8 of 48 SMs leaves the 40 the fixed all-reduces need; 9 or more does not (at most " +
              std::to_string(comm::beside_sms_max(48)) + ")");
    const std::string cs2 = read("comm/collectives.cu"), pf2 = read("kernels/prefill.cu"), fu = read("model/fused.cu");
    auto n_of = [](const std::string& s, const std::string& w) {
      size_t n = 0;
      for (size_t at = s.find(w); at != std::string::npos; at = s.find(w, at + 1)) ++n;
      return n;
    };
    const std::string lb = body_of(cs2, "int launch_blocks(int blocks, cudaStream_t st) {");
    check(!lb.empty() && lb.find("cudaStreamIsCapturing") == std::string::npos && lb.find("clamp_main_blocks(") != std::string::npos,
          "comm::launch_blocks: the one ceiling, captured or eager (it does not ask whether its stream is capturing)");
    check(n_of(cs2, "clamp_main_blocks(") == n_of(lb, "clamp_main_blocks(") && n_of(cs2, "launch_blocks(blocks, st)") >= 6 &&
              n_of(cs2, "grid_for(bytes, st)") + n_of(cs2, "grid_for(nbytes, st)") >= 5 && pf2.find("comm::launch_blocks(blocks, st)") != std::string::npos,
          "every main collective's launch takes its blocks through launch_blocks with its stream (the bulk ones, grid_for's, moe_combine_rs)");
    check(fu.find("static_assert(kArGrid <= comm::kMainFixedGrid") != std::string::npos, "fused.cu's fixed all-reduce grid is held to kMainFixedGrid");
    const std::string ms = read("server/main.cpp");
    const size_t ref = ms.find("comm::beside_sms_ok("), start = ms.find("m.vision_beside_start(");
    check(ref != std::string::npos && start != std::string::npos && ref < start, "main refuses a --vit-beside-sms that leaves too few SMs, before the encoder starts");
    const std::string bs2 = body_of(cmd, "bool Model::vision_beside_start(int sms, comm::Ring& ring) {");
    check(bs2.find("comm::set_main_grid_beside(") != std::string::npos && bs2.find("graphs_drop(") != std::string::npos,
          "vision_beside_start sets the captured ceiling and drops step graphs captured before it");
  }
  {  // the reader answers a kStage itself when the engine lends nothing, and queues none
    const std::string sv = read("server/serve.cpp");
    const size_t at = sv.find("h.type == fe::kStage"), q = sv.find("stages_.push_back(", at), ans = sv.find("staged_without_leases(", at);
    check(at != std::string::npos && ans != std::string::npos && q != std::string::npos && ans < q,
          "without --leases the reader answers a kStage at once (staged_without_leases) before any queueing");
  }
  {  // a pixel SUBMIT with no lease in the book (after the kStages read before it are taken) ends at once,
     // and one waiting whose lease went (refused, closed) leaves the wait to end too: none waits forever pinning the work areas
    const std::string sv = read("server/serve.cpp");
    const size_t ad = sv.find("if (o_.leases && (rq.h.flags & fe::kFlagPixels)) {");
    const std::string adm = ad == std::string::npos ? "" : sv.substr(ad, 2200);
    check(adm.find("lease_stages()") != std::string::npos && adm.find("no image memory lease") != std::string::npos,
          "admission takes the kStages read before the SUBMIT, then ends a pixel request with no lease (DONE error)");
    const std::string ld = body_of(sv, "  bool lease_due_now() {");
    check(ld.find("!id ||") != std::string::npos, "a waiting request whose lease went is due (the run pauses, the loop ends it)");
    check(body_of(sv, "  void lease_tick() {").find("lease_stages();") != std::string::npos, "lease_tick takes the kStages through lease_stages too");
  }
  {  // a refused grow of tenant 2 (no room for the sum) turns its goal to the first waiting ask
    const std::string sv = read("server/serve.cpp");
    const std::string lg2 = body_of(sv, "  void lease_goals(double t) {");
    check(lg2.find("media_one_ ? table_.book().want_first_bytes() : table_.book().want_bytes()") != std::string::npos,
          "lease_goals steers tenant 2 to the first waiting ask while the sum is refused");
    const std::string is2 = member_of(sv, "  void image_short(bool media, bool groups, double t) {");
    check(is2.find("media_one_ = true") != std::string::npos, "image_short: tenant 2's grow refused for room -> one ask at a time (imgroom FirstAlone)");
  }
  {
    const std::string sv = read("server/serve.cpp");
    const std::string lt = member_of(sv, "  void lend_tick() {");
    const std::string rc = member_of(sv, "  void room_changed() {");
    check(rc.find("media_next_ = 0") != std::string::npos && rc.find("work_next_ = 0") != std::string::npos, "room_changed asks image staging and the work areas again");
    const size_t done = lt.find("if (st == M::kLendDone || st == M::kLendFailed) {");
    check(done != std::string::npos && lt.find("room_changed();", done) != std::string::npos && lt.find("room_changed();", done) < lt.find("if (st == M::kLendPending)", done),
          "a tenant's change that ended (done or failed) is a room event");
    check(member_of(sv, "  void settle_windows() {").find("room_changed();") != std::string::npos, "a settle of owed groups is a room event");
    check(member_of(sv, "  void lease_goals(double t) {").find("room_changed();") != std::string::npos, "image goals that fell are a room event");
    check(member_of(sv, "  void loan_policy(double t) {").find("if (rowsloan::came_free(loan_held(), loan_used_, loan_in_use())) loan_used_ = false, room_changed();") != std::string::npos,
          "the end of the row set's last reader is a room event, the set held and idle is none");
  }
  {  // the limits in the server: tenant 2's want holds rank 0's headroom; a down helper refuses what waits on it; a grant that
     // waits for a raised limit pauses the run once the next read-back is due; the limits' target follows tenant 2's goal (its linger)
    const std::string sv = read("server/serve.cpp"), cl = read("server/memlimit_client.h"), mn = read("server/main.cpp");
    const std::string lg3 = body_of(sv, "  void lease_goals(double t) {");
    check(lg3.find("memlimit::tenant_want(") != std::string::npos, "lease_goals: tenant 2's want through memlimit::tenant_want (rank 0's headroom)");
    const std::string lt3 = body_of(sv, "  void lease_tick() {");
    check(lt3.find("limiter_down_") != std::string::npos && lt3.find("media_goal_mib_") != std::string::npos,
          "lease_tick: a down helper refuses the waiting asks; the limits' target follows tenant 2's goal, not the bare want");
    check(body_of(sv, "  bool lease_due_now() {").find("limits_at_") != std::string::npos, "lease_due_now: an ask waiting on a raised limit pauses once its read-back is due");
    check(cl.find("applied_tenant_of(") != std::string::npos && cl.find("s_counts(") != std::string::npos && cl.find("down(") != std::string::npos,
          "the limiter's coverage, its S and its down state through memlimit.h's rules");
    check(mn.find("int media_idle_mib = memlimit::kMediaIdleMibDefault;") != std::string::npos, "--media-idle-mib's default from memlimit.h");
  }
  {  // no early give-back at the read's end at all: a lease's F, E and W and the work areas are held to the request's DONE (its
     // lease_end): a resume that reads again, a live --extend crossing, a whole-frame request all find their images and the areas still
     // there. The guard that stays: an encode with no work
     // areas held ends the request, never dies on every rank
    const std::string sv = read("server/serve.cpp"), tb = read("server/lease_table.h");
    check(sv.find("kStagedReadEnded") == std::string::npos && sv.find("kMayReadAgain") == std::string::npos && sv.find("lease_read_ended(") == std::string::npos &&
              sv.find("may_cross") == std::string::npos && sv.find("images_let_go") == std::string::npos,
          "serve.cpp gives nothing back at a read's end (no kStagedReadEnded, kMayReadAgain, may_cross, let-go images)");
    check(tb.find("read_ended(") == std::string::npos, "the lease table has no read's end: a lease ends once, at its request's end");
    const std::string vs = body_of(sv, "  int vit_step(Reader& r, int R) {");
    check(vs.find("vision_state() != 1") != std::string::npos, "vit_step: an encode with no work areas held ends the request (never a die)");
  }
  {  // the engine thread waits for the encoder's queue only where numbers move (LendOps::vacate, which
     // a tenant's grow, a window's open and the prefill loan's take reach), never on every lend command, poll, settle or window close
    const std::string tn = read("model/tenant.cu"), lo = read("model/lend_ops.h"), wn = read("model/window.cu");
    check(body_of(tn, "int Model::Impl::tenant_lend(int id, int phase, int64_t mib, bool capped) {").find("vit_drain(") == std::string::npos,
          "tenant_lend drains nothing itself (a begin, a poll, tenant 2's outside grow)");
    check(lo.find("vit_drain(") == std::string::npos, "LendOps::vacate waits for no encoder: it writes only its own slots (the output slots replace a drain there)");
    check(body_of(wn, "int Model::Impl::lend_settle() {").find("vit_drain(") == std::string::npos &&
              body_of(wn, "int Model::Impl::window_open(int f) {").find("vit_drain(") == std::string::npos &&
              body_of(wn, "int Model::Impl::window_close(int f) {").find("vit_drain(") == std::string::npos,
          "settle, window open and window close drain nothing themselves (a settle and a close grow the pool; an open moves through vacate)");
  }
  {  // the reader allocates a frame's buffer only after its head is judged: a SUBMIT refused unread, and a kPixels frame
     // not expected (never asked, already here, or of another length), take no buffer of their size
    const std::string sv = read("server/serve.cpp");
    const std::string fr = body_of(sv, "  bool frame(const ConnP& c) {");
    const size_t ru = fr.find("return refuse_unread("), ex = fr.find("c->pulls.expects("), al = fr.find("p.resize(h.size)");
    check(fr.find("std::vector<char> p(h.size)") == std::string::npos && ru != std::string::npos && ex != std::string::npos &&
              al != std::string::npos && ru < al && ex < al,
          "Io::frame: the buffer (p.resize(h.size)) only after the SUBMIT's head check and the kPixels head's expects()");
  }
  {  // the server keeps its leases in ONE lease::Table (lease_table.h): no book, id maps or encoder set of its own; every
     // effect the table returns is applied in one place; kReconcile reaches it in order with the kStages
    const std::string sv = read("server/serve.cpp");
    check(sv.find("lease::Book book_") == std::string::npos && sv.find("lease_of_") == std::string::npos &&
              sv.find("lease_ids_") == std::string::npos && sv.find("encoders_") == std::string::npos,
          "serve.cpp keeps no lease tables of its own (book_, lease_of_, lease_ids_, encoders_ gone)");
    check(sv.find("lease::Table table_") != std::string::npos && sv.find("void apply_lease_effects() {") != std::string::npos,
          "the leases are one lease::Table, its effects applied in apply_lease_effects");
    check(sv.find("h.type == fe::kReconcile") != std::string::npos && sv.find("table_.reconcile(") != std::string::npos &&
              sv.find("table_.tick(") != std::string::npos,
          "kReconcile is read and fed to the table in order; the table's clock runs (the SUBMIT-less bound)");
  }
  {  // every post+wait kernel's grid is within the static SM budget (the SMs beside decode leaves, at least
     // comm::kMainFixedGrid): comm's through launch_blocks, the fixed ones held to it at compile time (fused.cu's, sample.cu's)
    const std::string sm = read("model/sample.cu"), fu2 = read("model/fused.cu");
    check(sm.find("static_assert(sample_grid<kMaxRows>() <= comm::kMainFixedGrid") != std::string::npos,
          "sample.cu's grid-barrier sample kernel is held to the budget");
    check(fu2.find("static_assert(kRanks <= comm::kMainFixedGrid") != std::string::npos, "fused.cu's all-gather of the attention pack is held to it");
  }
  {  // an encoder unit has a deadline: the watchdog aborts past it, the main thread's and the worker's stacks first;
     // a fault switch freezes one rank's encoder worker before a unit (its peers' gathers spin), for the main-never-waits test
    const std::string lw = read("common/last_words.h"), cm = read("server/cmd.cpp"), ms2 = read("server/main.cpp");
    check(lw.find("SIGUSR2") != std::string::npos, "last_words: a thread's stack on SIGUSR2 (the watchdog asks for it)");
    check(cm.find("an image encoder unit") != std::string::npos && cm.find("pthread_kill(") != std::string::npos && cm.find("unit_started") != std::string::npos,
          "the watchdog: an encoder unit past its deadline aborts, the stacks asked for first");
    const std::string wl2 = body_of(cmd, "void Model::Impl::vit_beside_loop() {");
    check(wl2.find("vit.job_t0 = ") != std::string::npos && wl2.find("DSGB10_VIT_FREEZE") != std::string::npos,
          "the worker stamps each job's start (the deadline's clock) and, in fault builds, freezes on DSGB10_VIT_FREEZE");
    check(ms2.find("wd.unit_started = ") != std::string::npos, "main hands the watchdog the encoder's job clock");
  }
  {  // images are served only with --leases and the encoder beside decode, else the start is refused; with the
     // helper, every worker's limit goes to its idle line before the store is sized
    const std::string ms3 = read("server/main.cpp");
    check(ms3.find("images_mode_ok(") != std::string::npos && ms3.find("refuse_start(\"the start is refused: images need") != std::string::npos,
          "main refuses images without --leases and the encoder beside decode");
    check(ms3.find("lease::images_untested(") != std::string::npos, "main refuses images in the settings they were not tested in");
    const size_t settle = ms3.find("memlimit::settle_idle("), sized = ms3.find("alloc_seal::open();");
    check(settle != std::string::npos && sized != std::string::npos && settle < sized, "main settles the workers' limits at idle before the sizing read");
  }
  {  // the encoder beside decode writes only memory it owns (output slots in its work area, tenant 3); the engine
     // thread copies an image's quarter rows into the store when its job is done (kCmdVitCopy, every rank in order), so nothing that moves or
     // frees the store's numbers waits for the encoder: no drain in img_free nor in LendOps::vacate
    const std::string st2 = read("model/state.cu"), lo2 = read("model/lend_ops.h"), sv = read("server/serve.cpp"), cm2 = read("server/cmd.cpp");
    check(body_of(st2, "void Model::Impl::img_free(int key) {").find("vit_drain(") == std::string::npos, "img_free does not drain the encoder");
    check(lo2.find("vit_drain(") == std::string::npos, "LendOps::vacate does not drain the encoder");
    const std::string rb = body_of(cmd, "void Model::vision_run_beside(int key, int span, int row0, int nh, int nw, const uint8_t* pixels) {");
    const std::string ru = body_of(cmd, "void Model::vision_run_beside_unit(int key, const VitUnitImage* im, int n, const uint8_t* const* pixels) {");
    check(rb.find("out_place(") != std::string::npos && ru.find("out_place(") != std::string::npos && rb.find("img_row(") == std::string::npos &&
              ru.find("img_row(") == std::string::npos,
          "a job queued beside decode writes into an output slot of the work area, never into the store's rows");
    const std::string cp = body_of(cmd, "void Model::Impl::vit_copy(int key, int span) {");
    check(cp.find("cudaMemcpyAsync(") != std::string::npos && cp.find("img_row(") != std::string::npos && cp.find("out_ev[") != std::string::npos,
          "vit_copy: the job's rows from its slot into the store on the engine's stream, the slot's event recorded");
    check(sv.find("kCmdVitCopy") != std::string::npos && body_of(sv, "  int beside_settle(Flight& f, bool wait, bool with_loads = false) {").find("kCmdVitCopy") != std::string::npos,
          "rank 0 issues kCmdVitCopy when a job is done (beside_settle)");
    check(cm2.find("c.op == kCmdVitCopy") != std::string::npos, "ranks 1-3 run kCmdVitCopy in order");
  }
  {  // the output slots never deadlock: given in turn whatever their state, the fifth job would wait for the first's copy, which the
     // engine issues only after its drain of the worker (the read going whole or in place, the stop). So a job is queued only into a free
     // slot (model/vit_slots.h take() refuses; rank 0 asks vision_out_free() first and a reader without one waits,
     // pull_waits), the worker never waits for a slot, every pass copies out the done jobs of every reader (beside_sweep in il_pass), and
     // beside_settle copies before it drains. The unit deadline counts the whole job (job_t0 before anything the worker waits for)
    const std::string sv = read("server/serve.cpp"), vc = read("model/vit_cmd.cu");
    const std::string vb = member_of(sv, "  int vit_beside(Reader& r, int R) {");
    const size_t fr = vb.find("vision_out_free()"), is = vb.find("issue(c);");
    check(fr != std::string::npos && is != std::string::npos && fr < is, "vit_beside queues a job only when an output slot is free (vision_out_free before its issue)");
    check(member_of(sv, "  bool pull_waits(const Long& X) const {").find("slot_wait") != std::string::npos,
          "a reader waiting for an output slot reads nothing until one is free (pull_waits: slot_wait)");
    const std::string bs = member_of(sv, "  int beside_settle(Flight& f, bool wait, bool with_loads = false) {");
    const size_t cp1 = bs.find("beside_copy("), dr = bs.find("vision_drain(");
    check(cp1 != std::string::npos && dr != std::string::npos && cp1 < dr, "beside_settle copies the done jobs out before it drains the worker");
    check(member_of(sv, "  void il_pass() {").find("beside_sweep()") != std::string::npos, "every interleaved pass copies out every reader's done jobs (beside_sweep)");
    const std::string lp = body_of(vc, "void Model::Impl::vit_beside_loop() {");
    check(lp.find("vit.out.ready(j.slot, j.use); });") == std::string::npos, "the encoder's worker never waits for an output slot");
    const size_t t0 = lp.find("vit.job_t0 = "), rd = lp.find("vit.out.ready(");
    check(t0 != std::string::npos && rd != std::string::npos && t0 < rd, "the unit deadline counts the whole job: job_t0 is set before the worker looks at its slot");
    const std::string sh = read("model/vit_slots.h");
    check(sh.find("return -1;") != std::string::npos, "vit_slots.h take() refuses when no slot is free");
    // the slot wait must end during the decoders' run it was given: the copies that free a slot are issued only by the next pass
    // (beside_sweep), and that pass comes only when the run ends, which pull_waits decides (pause_wanted: pixels_wait). So the wait ends
    // when a job in a slot is done (Model::vision_out_due), not only when a slot is free (pull::slot_waits); and a read that has queued
    // images of its own waits for the last of them, not for the slot (pull::beside_wait's no_slot)
    const std::string pw = member_of(sv, "  bool pull_waits(const Long& X) const {");
    check(pw.find("pull::slot_waits(") != std::string::npos && pw.find("vision_out_due()") != std::string::npos,
          "a reader waiting for an output slot stops waiting when a job in a slot is done (pull_waits: pull::slot_waits, vision_out_due)");
    check(std::regex_search(vb, std::regex(R"(pull::beside_wait\([^;]*no_slot\))")),
          "vit_beside tells beside_wait which image found no slot (the read waits for its own queued images first)");
    check(vc.find("bool Model::vision_out_due() const {") != std::string::npos, "the model says whether a job in an output slot is done (vision_out_due)");
  }
  {  // stored image results (model/img_results.h): a load is a job of the worker that every rank votes on whatever its own read said, and nothing on the
     // engine's loop waits for the SSD: the loop only looks the key up, queues the job and later copies it out
    const std::string sv = read("server/serve.cpp"), vc = read("model/vit_cmd.cu");
    const std::string ld = body_of(vc, "int Model::Impl::vit_load_on(const Vit::Job& j) {");
    const size_t vote = ld.find("allgather_host("), ret = ld.find("return ");
    check(!ld.empty() && vote != std::string::npos && ret != std::string::npos && vote < ret && ld.find("allgather_host(", vote + 1) == std::string::npos,
          "a stored image's load votes once, before it returns, on every path: a rank whose rows were not whole still takes part (no hang)");
    check(ld.find("comm::kCallVit") != std::string::npos && ld.find("all[r] == 1") != std::string::npos, "its vote is the image encoder's site and any rank's no is every rank's");
    for (const char* head : {"  bool res_try_load(Reader& r, int i) {", "  int res_wait(Reader& r, int R) {"}) {
      const std::string b = member_of(sv, head);
      check(!b.empty() && b.find("vision_drain(") == std::string::npos && b.find("sleep") == std::string::npos && b.find("rw->wait") == std::string::npos &&
                b.find(".read(") == std::string::npos && b.find("wait_for(") == std::string::npos,
            std::string("the loop waits for no read of the SSD: ") + head);
    }
    check(vc.find("vit_drain(0, true);  // the encode jobs queued beside decode end first; a stored image's load is not waited for") != std::string::npos &&
              vc.find("vit_drain(0, true);  // in place: what was queued beside decode goes first") != std::string::npos,
          "an encode in place waits for the encode jobs only, never for a stored image's load");
    const std::string cp2 = body_of(vc, "void Model::Impl::vit_copy(int key, int span) {");
    check(cp2.find("result_release(oj.rkey, ok)") != std::string::npos && cp2.find("res_save(") != std::string::npos,
          "the copy of a job releases a load's entry (dropped on every rank when the vote said no) and stores an armed encode's");
    const std::string rs = body_of(vc, "void Model::Impl::res_save(int key, int span, int row0, int rows, Vit::Keep keep, bool in_place) {");
    const size_t sy = rs.find("cudaStreamSynchronize"), ip = rs.find("in_place");
    check(!rs.empty() && rs.find("cudaHostAlloc") == std::string::npos && rs.find("cudaEventSynchronize") == std::string::npos && sy != std::string::npos && ip != std::string::npos &&
              ip < sy && rs.find("cudaStreamSynchronize", sy + 1) == std::string::npos,
          "storing an image holds no pinned memory and waits for the GPU only in place (the stream is idle after the vote), never for a job beside decode");
    check(cp2.find(", false);") != std::string::npos && vc.find("kept[(size_t)i] = res_keep(bytes)") != std::string::npos,
          "a job beside decode has its rows copied out of its slot by the worker (heap, capped), and vit_copy hands them over without a stream wait");
  }
  {  // the engine's slot count is the tested one (model/vit_slots.h kOutSlots, vit_slots_test: a piece's jobs fit)
    check(read("model/model.h").find("kVitOutSlots = vitslots::kOutSlots;") != std::string::npos,
          "Model::kVitOutSlots is model/vit_slots.h's kOutSlots (the count vit_slots_test checks against a piece's jobs)");
  }
  {
    const std::string lg = member_of(read("server/serve.cpp"), "  void lease_goals(double t) {");
    check(lg.find("want_bytes() + ") != std::string::npos && lg.find("reserve_want()") != std::string::npos,
          "tenant 2's goal is the asks (lease_goals; reserve_want, 0 under the rule)");
  }
  {  // the media worker's memory with leases: its line outside the store is its idle line on every rank (rank 0 and ranks 1-3); what a
     // request needs beyond it is lent with the request's lease
    const std::string mm = read("server/main.cpp");
    size_t n = 0;
    for (size_t at = mm.find("a.media_mib, media_lent_mib)"); at != std::string::npos; at = mm.find("a.media_mib, media_lent_mib)", at + 1)) ++n;
    check(n == 2, "main sets the media worker's line from its idle line with leases, on rank 0 and on ranks 1-3 (" + std::to_string(n) + " of 2)");
  }
  {  // tenant 2's goal and the limits' target come from memlimit::media_steer, and kCmdLimits carries the target, not the goal
    const std::string sv = read("server/serve.cpp");
    check(sv.find("memlimit::media_steer(") != std::string::npos && sv.find("c.pos0 = (int32_t)media_limit_mib_;") != std::string::npos,
          "the limits are set to tenant 2's wanted size (media_steer's limit_mib), and its goal follows what they cover");
  }

  {  // the encoder beside decode turned off at the start (some rank has no green context): each rank destroys its streams and green
     // context, and the main collectives' ceiling goes back to the whole GPU only after every rank has (a host all-gather): a rank whose
     // green context still holds its SMs would leave a full-width grid-barrier collective never all resident
    const std::string vc = read("model/vit_cmd.cu");
    const std::string off = body_of(vc, "void Model::vision_beside_off(");
    check(off.find("cuGreenCtxDestroy(") != std::string::npos && off.find("cuStreamDestroy(") != std::string::npos,
          "vision_beside_off destroys the encoder's streams and its green context");
    const size_t ag = off.find("allgather_host("), full = off.find("set_main_grid_full(");
    check(ag != std::string::npos && full != std::string::npos && ag < full,
          "the main collectives' ceiling goes back to the whole GPU only after every rank released its green context");
  }
  {  // a planned stop answers the requests waiting for their lease (DONE) and ends every open lease with its terminal frame
    const std::string sv = read("server/serve.cpp");
    check(sv.find("{&ready_, &held_, &wait_, &lease_wait_}") != std::string::npos, "the stop ends the requests waiting for their lease too");
    check(sv.find("table_.stop();") != std::string::npos, "the stop ends every lease still open with its terminal frame");
  }

  {  // every entry that queues an image beside decode checks that the work area covers the output slots it writes
    const std::string vc = read("model/vit_cmd.cu");
    check(body_of(vc, "void Model::vision_run_beside(int key, int span, int row0, int nh, int nw, const uint8_t* pixels) {").find("vision_area_bytes()") != std::string::npos,
          "vision_run_beside checks the work area's size against the output slots' layout, as the unit's entry does");
  }
  {  // a lease is held to its request's DONE: the book has no read's end and nothing asks whether a request may read again
    const std::string ls = read("server/lease.h");
    check(ls.find("void read_ended(") == std::string::npos && ls.find("bool read_ended") == std::string::npos,
          "lease::Book keeps no read's end (a lease's F, E and W are held to its request's DONE)");
    check(ls.find("inline bool may_encode(") == std::string::npos, "no may_encode with a read's-end arm: a request may encode until its end");
  }
  {  // the held sessions at the connect: right after kCaps, before the reader reads any SUBMIT of the connection, and never before the
     // kept sessions are loaded (the reader waits for the server's first list)
    const std::string sv = read("server/serve.cpp");
    const size_t caps = sv.find("frames::caps_frame(hi.version"), held = sv.find("frames::held_frame(ver");
    check(caps != std::string::npos && held != std::string::npos && caps < held, "the HELLO's answer sends kHeld right after kCaps");
    check(sv.find("held_list_.answer(") != std::string::npos, "the reader answers a protocol-9 connect through held::List's answer (held_test: its behaviour)");
    check(sv.find("const bool drops = frames::wants_dropped(hi.version, hi);") != std::string::npos &&
              sv.find("drops ? std::shared_ptr<void>(c) : nullptr") != std::string::npos,
          "the reader keeps a connection for kDropped only when its HELLO asked (kHelloDropped)");
    check(sv.find("frames::caps_frame(hi.version, max_image_rows_, lease_caps_, drops)") != std::string::npos,
          "CAPS says kDropped follows exactly when the HELLO asked");
    size_t n_drop = 0, n_pub = 0;
    for (size_t at = sv.find("frames::dropped_frame("); at != std::string::npos; at = sv.find("frames::dropped_frame(", at + 1)) ++n_drop;
    for (size_t at = sv.find("publish_held();"); at != std::string::npos; at = sv.find("publish_held();", at + 1)) ++n_pub;
    const size_t body = sv.find("void publish_held() {"), body_end = sv.find("\n  }\n", body), drop_at = sv.find("frames::dropped_frame(");
    const size_t loop_fn = sv.find("  void loop() {"), top = sv.find("      publish_held();", loop_fn), first_run = sv.find("il_pass();", loop_fn);
    check(n_drop == 1 && body != std::string::npos && drop_at > body && drop_at < body_end,
          "kDropped is built in one place, publish_held (" + std::to_string(n_drop) + " places)");
    check(n_pub == 2 && top != std::string::npos && first_run != std::string::npos && top < first_run,
          "publish_held runs at the start and at the top of the loop only, before the pass's run (" + std::to_string(n_pub) + " calls)");
    const size_t rep = sv.find("fe::DoneTail report_of("), rep_push = sv.find("reported_kept_.push_back(f.rq.h.session_id);", rep);
    check(rep != std::string::npos && rep_push != std::string::npos && rep_push < sv.find("\n  }\n", rep) &&
              sv.find("}, &note, &reported_kept_);") != std::string::npos && sv.find("reported_kept_.clear();") != std::string::npos,
          "a DONE's kept session is noted (report_of) and counted at the next rebuild (a session made and dropped between two is told too)");
    const size_t kept = sv.find("s.load_kept();"), pub = sv.find("s.publish_held();"), loop = sv.find("s.loop();");
    check(kept != std::string::npos && pub != std::string::npos && loop != std::string::npos && kept < pub && pub < loop,
          "the server lists its held sessions once the kept ones are loaded, before it serves");
  }
  {  // the "no piece keeps the gap" line is wired
    const std::string sv = read("server/serve.cpp");
    check(sv.find("il::gap_state(piece_fits_, sr, il_cost_, sz)") != std::string::npos && sv.find("serve: no piece of a long prompt keeps the gap") != std::string::npos &&
              sv.find("serve: a long prompt's pieces keep the gap again") != std::string::npos,
          "the server logs when no piece keeps the gap, and when pieces keep it again");
  }
  {  // the gap's budget for a burst
    const std::string sv = read("server/serve.cpp");
    const size_t ctor = sv.find("il_(o.interleave) {"), bg = sv.find("std::getenv(\"DSGB10_BURST_GAP\")");
    check(ctor != std::string::npos && bg != std::string::npos && bg > ctor && bg < ctor + 2500 && sv.find("serve: DSGB10_BURST_GAP=%d:") != std::string::npos,
          "DSGB10_BURST_GAP is read at the server's start and printed there");
    check(sv.find("if (il_.burst_gap) return;  // the gap's budget reads a burst's prompts in its units") != std::string::npos,
          "with it on, the burst rule's whole reads of queued brief readers are off");
    check(sv.find("if (il::read_whole(il_, rows, whole_ms(f, rows, resume), edge + sp)) return true;") != std::string::npos,
          "an arrival is read whole only when it fits what this gap has left");
    check(sv.find("const il::Unit u = il::burst_unit(sr, il_cost_, r.pos, r.n, r.ced, be, sp, budget_ran_);") != std::string::npos &&
              sv.find("owe(il::burst_window_ms(st, sp, edge_ms(step_ms()), step_ms()));") != std::string::npos,
          "a brief reader's unit is the gap's budget, and the decoders run (the edge) when nothing more fits");
    check(sv.find("Long& P = burst_reader(") != std::string::npos, "the next brief reader is the one with the fewest rows left (il::burst_pick)");
    check(sv.find("else if (!il::decode_now(il_.burst_gap, true, true, 1e3 * (now_s() - f.t_tok), (double)o_.wait_bound_ms)) {") != std::string::npos,
          "value 2: a run holds a burst's members until the burst is read or their wait reaches the bound");
  }
  {  // the gap's budget's fixes
    const std::string sv = read("server/serve.cpp");
    check(sv.find("return il::spent_since_ms(now_s(), decoders_runnable());") != std::string::npos, "the time spent counts from the sessions that can run (il::spent_since_ms)");
    check(sv.find("if (il::decoders_first(il_.burst_gap, budget, budget_ran_, sp)) {") != std::string::npos, "a unit outside the budget after the budget's units waits for the decoders' run");
    check(sv.find("if (L.joining && !rot_.empty() && il_.burst_gap) {") != std::string::npos && sv.find("if (il::decoders_first(il_.burst_gap, false, budget_ran_, sp)) {") != std::string::npos,
          "a join's unit after the budget's units waits for the decoders' run too");
    size_t began = 0;
    for (size_t at = sv.find("burst_began("); at != std::string::npos; at = sv.find("burst_began(", at + 1)) ++began;
    check(began == 4, "passes are counted at every begin with the budget, long prompts' too (the front, the yield, the second and third: " + std::to_string(began) + ")");
    check(sv.find("const double oldest = il::oldest_tok(decoders_runnable());") != std::string::npos,
          "the edge's silence is measured against the sessions the next run can take (a held member is not one)");
    check(sv.find("il::third_reader(push_->brief, brief_ != nullptr, budget_on)") != std::string::npos &&
              sv.find("const int k = budget_on ? il::burst_pick(v) : 0;") != std::string::npos &&
              sv.find("if (const int b = il::burst_pick(v); b >= 0) k = at[(size_t)b];") != std::string::npos,
          "with the budget the front, the second and the third reader begin by fewest rows");
    check(sv.find("il::gap_state(piece_fits_, sr, il_cost_, sz)") != std::string::npos, "the gap line keeps its state with a margin (il::gap_state)");
    check(sv.find("!il::control_taken(name, e)") != std::string::npos && sv.find("is not a value it takes") != std::string::npos,
          "a control set to a value it does not take is named at the start");
  }
  {  // the run's edge
    const std::string sv = read("server/serve.cpp"), cm = read("server/cmd.cpp");
    const size_t ctor = sv.find("il_(o.interleave) {"), re = sv.find("std::getenv(\"DSGB10_RUN_EDGE\")");
    check(ctor != std::string::npos && re != std::string::npos && re > ctor && re < ctor + 3500 && sv.find("serve: DSGB10_RUN_EDGE=%d:") != std::string::npos,
          "DSGB10_RUN_EDGE is read at the server's start and printed there");
    size_t direct = 0;
    for (size_t at = sv.find("edge_.value("); at != std::string::npos; at = sv.find("edge_.value(", at + 1)) ++direct;
    check(direct == 1 && sv.find("return edge_.value(step_ms, first_ms_, il_.edge_measured);") != std::string::npos,
          "every charge of the edge goes through edge_ms (the measured form with bit 1)");
    check(sv.find("il::edge_silence_ms(il_.edge_measured, now, pend_.pre, pend_.oldest)") != std::string::npos,
          "the edge's silence is measured against the oldest last token with bit 1");
    check(sv.find("window_steps_ = il_.window_counted && o_.turn_rule") != std::string::npos && sv.find("c.flags |= kBatchWindow;") != std::string::npos,
          "bit 2: the window's count goes into the run's command, flagged as the window's");
    size_t wq = 0;
    for (size_t at = cm.find("window_q"); at != std::string::npos; at = cm.find("window_q", at + 1)) ++wq;
    const size_t def = cm.find("const bool window_q = (c.flags & kBatchWindow) != 0;"), loop = cm.find("auto may_launch", def);
    size_t sml = 0;
    for (size_t at = cm.find("turns::solo_may_launch(launched, c.turn_steps)"); at != std::string::npos; at = cm.find("turns::solo_may_launch(launched, c.turn_steps)", at + 1)) ++sml;
    check(sml == 4 && cm.find("turns::solo_feeds_last(by_count)") != std::string::npos &&
              sv.find("if (o_.spec && window_steps_ > 0) c.turn_steps = window_steps_;") != std::string::npos &&
              sv.find(": pause || e.why == kEndPause") != std::string::npos,
          "a lone run's window is counted (spec_loop: its launches and its end; decode_one: the count and the end as a pause)");
    check(sv.find("serve: req %llu run of one: %d steps of %d counted, %s") != std::string::npos, "a counted lone run says its steps after it (detail log)");
    check(sv.find("return il::short_turn_whole(budget_ran_, sp) && il::read_whole_now(") != std::string::npos &&
              sv.find("il::burst_unit(sr, il_cost_, r.pos, r.n, r.ced, be, sp, budget_ran_)") != std::string::npos,
          "the budget's floor piece and a short turn's whole read ask whether a budgeted unit ran (not the time spent)");
    check(sv.find("if (b == Begin::Began && beside) budget_ran_ = true;") != std::string::npos &&
              sv.find("if (s.decoders && il_.burst_gap) budget_ran_ = true;") == std::string::npos,
          "an admission marks the gap only when it read a prompt whole (begin_whole)");
    check(sv.find("budget_ran_ = false;  // the decoders ran") != std::string::npos && sv.find("budget_ran_ = false;  // no session can run") != std::string::npos &&
              sv.find("il::decoders_first(il_.burst_gap, budget, budget_ran_, sp)") != std::string::npos,
          "a unit outside the budget asks whether a budgeted unit ran since the last run (cleared at every run's end, an empty one too), not the time spent");
    check(def != std::string::npos && loop != std::string::npos && wq == 3,
          "nothing between two decode steps: the loop reads one flag taken before it, in its two end kinds only (turns::ends_paused)");
  }
  {  // the old sizing's test control exists only in fault builds
    const std::string sv = read("server/serve.cpp");
    const size_t c = sv.find("DSGB10_PIECE_ONE_STEP"), f = sv.rfind("#ifdef DSGB10_TEST_FAULTS", c);
    check(c != std::string::npos && f != std::string::npos && sv.find("#endif", f) > c, "DSGB10_PIECE_ONE_STEP is read in fault builds only");
  }
  std::printf("preload_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
