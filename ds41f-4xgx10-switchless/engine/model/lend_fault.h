// DSGB10_LEND_FAIL=rank:R,step:B|C|back|win[,skip:N][,tenant:T][,count:C]: the tenants' hand-over fault of a
// test build (DSGB10_TEST_FAULTS): rank R fails step S of tenant T's changes (default 1, the Engram cache) at
// that step's occurrences N+1 to N+C (default once). Host only (tests/lend_test.cpp).
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace model::lend {

struct LendFault {
  bool ok = false;
  int rank = -1, skip = 0, tenant = 1, count = 1;
  char step[16] = {};
};
inline LendFault parse_lend_fault(const char* env) {
  LendFault f;
  if (!env || std::sscanf(env, "rank:%d,step:%15[^,]", &f.rank, f.step) != 2) return f;
  f.ok = true;
  if (const char* k = std::strstr(env, "skip:")) f.skip = std::max(0, std::atoi(k + 5));
  if (const char* k = std::strstr(env, "tenant:")) f.tenant = std::atoi(k + 7);
  if (const char* k = std::strstr(env, "count:")) f.count = std::max(1, std::atoi(k + 6));
  return f;
}
inline bool lend_fault_fires(const LendFault& f, int seen) { return seen >= f.skip && seen < f.skip + f.count; }

}  // namespace model::lend
