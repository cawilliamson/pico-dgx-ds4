// server/admission_ops.h: the state operations of a request's admission, for every combination of what the server decides. The list is the one the server built
// inline before the function existed (reference() below is that code, line for line, with the conversation's id left out), plus one op, kStConv, for a session made for the
// request; it never holds more than a command does (host only).
#include <cstdio>
#include <string>
#include <vector>

#include "server/admission_ops.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

using srv::StateOp;
using namespace srv;

// the server's admission as it was written inline (serve.cpp before admission_ops.h), over the same decisions
std::vector<StateOp> reference(const admission::In& in, int32_t* fork_base) {
  std::vector<StateOp> v, pv;
  *fork_base = -1;
  const bool src = in.has_src;
  const int s = in.slot;
  if (in.slot_other) {
    std::vector<StateOp>& to = in.src_live ? pv : v;
    to.insert(to.end(), in.persist.begin(), in.persist.end());
    if (!in.src_live) v.push_back({kStRelease, 0, s, 0});
  }
  v.push_back({kStReserve, in.img_extra, s, in.need});
  v.insert(v.end(), pv.begin(), pv.end());
  v.push_back({kStAttach, in.s_h, s, src ? std::max(in.q, 1) : 0});
  v.push_back({kStFactor, in.s_h, s, in.fac});
  if (src) {
    if (in.q > 0 && (!in.src_live || !in.src_is_s)) v.push_back({kStLoad, in.src_h, in.q, 0});
    if (in.how == admission::kHowSnap) v.push_back({kStRestore, in.src_h, in.snap, 0});
    if (in.how == admission::kHowEnd) v.push_back({kStRestoreEnd, in.src_h, 0, 0});
    if (!in.src_is_s) v.push_back({kStCopySnaps, in.src_h, in.s_h, in.q}), *fork_base = in.src_h;
    else v.push_back({kStDrop, in.s_h, in.q, 0});
  }
  return v;
}

bool same(const StateOp& a, const StateOp& b) { return a.op == b.op && a.h == b.h && a.a == b.a && a.b == b.b; }
}  // namespace

int main() {
  size_t combos = 0, equal = 0, fits = 0, conv_once = 0, conv_none = 0, conv_after_factor = 0, conv_value = 0, fork_same = 0;
  size_t most = 0;
  const uint64_t conv = 0x1122334455667788ull;
  for (const bool slot_other : {false, true})
    for (const int np : {0, 1, 2})
      for (const bool src_live : {false, true})
        for (const bool has_src : {false, true})
          for (const bool src_is_s : {false, true})
            for (const int how : {0, 1, 2, 3})
              for (const int q : {0, 1, 5000})
                for (const bool new_session : {false, true}) {
                  if (!slot_other && np > 0) continue;
                  if (!has_src && src_is_s) continue;
                  admission::In in;
                  in.slot_other = slot_other, in.src_live = src_live, in.has_src = has_src, in.src_is_s = src_is_s;
                  in.slot = 2, in.need = 70000, in.img_extra = 3, in.s_h = 41, in.new_session = new_session, in.conv = conv;
                  in.src_h = src_is_s ? 41 : 17, in.q = q, in.how = how, in.snap = 8192, in.fac = 32;
                  for (int i = 0; i < np; ++i) in.persist.push_back({i == 0 ? kStSave : kStSnapEnd, 9, 100 + i, 200 + i});
                  int32_t fb = -2, rb = -2;
                  const std::vector<StateOp> v = admission::build(in, &fb);
                  const std::vector<StateOp> r = reference(in, &rb);
                  ++combos;
                  most = std::max(most, v.size());
                  fits += v.size() <= (size_t)kMaxOps;
                  fork_same += fb == rb;
                  std::vector<StateOp> w;
                  size_t nconv = 0, at = 0;
                  for (size_t i = 0; i < v.size(); ++i) {
                    if (v[i].op == kStConv) {
                      ++nconv, at = i;
                      conv_value += v[i].h == 41 && ((uint64_t)(uint32_t)v[i].a | (uint64_t)(uint32_t)v[i].b << 32) == conv;
                    } else {
                      w.push_back(v[i]);
                    }
                  }
                  bool eq = w.size() == r.size();
                  for (size_t i = 0; eq && i < w.size(); ++i) eq = same(w[i], r[i]);
                  equal += eq;
                  conv_once += new_session && nconv == 1;
                  conv_none += !new_session && nconv == 0;
                  conv_after_factor += new_session && nconv == 1 && at > 0 && v[at - 1].op == kStFactor;
                }
  std::printf("  %zu combinations; the most operations in one: %zu (kMostOps %d, kMaxOps %d)\n", combos, most, admission::kMostOps, kMaxOps);
  check(equal == combos, "every list is the inline list of before, but for the conversation's id: same operations, same order, same fields");
  check(fits == combos && most == (size_t)admission::kMostOps, "no list holds more than a command does, and the most it holds is the constant's");
  check(conv_once > 0 && conv_once == conv_none && conv_once + conv_none == combos, "the id is one operation for a session made for the request and none for another");
  check(conv_after_factor == conv_once && conv_value == conv_once, "it follows the factor, names the session, and carries the whole 64-bit id");
  check(fork_same == combos, "the fork's base is named as before");
  std::printf("%s\n", fails ? "FAILED" : "admission_ops_test: all checks passed");
  return fails ? 1 : 0;
}
