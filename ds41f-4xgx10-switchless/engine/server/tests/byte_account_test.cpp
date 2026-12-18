// common/byte_account.h on the host: the parse of /proc/meminfo and /proc/PID/status texts, the account's parts (GPU, processes,
// kernel, held: each byte in use is counted once; an allocation moves its own line only), the remainder (CUDA's in-use figure minus the system's)
// and its bound, a GB10 sample placed exactly once, and the table's shape. Reads this machine's /proc once, for a sanity check of the reader only.
#include <cstdio>
#include <string>

#include "common/byte_account.h"

namespace ba = byte_account;

static int fails = 0;
static void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}

int main() {
  const char* mi =
      "MemTotal:       124974080 kB\nMemFree:         2000000 kB\nMemAvailable:   30000000 kB\nShmem:             100000 kB\n"
      "Slab:              900000 kB\nKernelStack:        30000 kB\nPageTables:         50000 kB\nSwapCached: 0 kB\n";
  ba::Sample s;
  ba::parse_meminfo(mi, &s);
  check(s.total == 124974080ull << 10 && s.avail == 30000000ull << 10 && s.slab == 900000ull << 10 && s.kernel_stack == 30000ull << 10 &&
            s.page_tables == 50000ull << 10 && s.shmem == 100000ull << 10,
        "the meminfo text is read key by key (Shmem is not SwapCached, Slab is not SReclaimable)");
  check(ba::parse_vmrss("Name:\tx\nVmPeak:\t 99 kB\nVmRSS:\t  1234 kB\nVmSwap:\t0 kB\n") == 1234ull << 10, "VmRSS is read");
  check(ba::parse_vmrss("Name:\tx\n") == 0, "a status with no VmRSS reads 0");

  s.device_used = (uint64_t)ba::used_of(s), s.own_rss = 3ull << 30, s.others_rss = 4ull << 30;  // as on a GB10: CUDA's in-use figure equals the system's
  const int64_t used = ba::used_of(s);
  check(used == (int64_t)(s.total - s.avail) && ba::explained_of(s) == used,
        "used = MemTotal - MemAvailable; GPU + processes + kernel + held place every byte of it once");
  check(ba::unexplained_of(s) == (int64_t)s.device_used - used, "the remainder is CUDA's in use less the system's");
  // a GPU allocation: free memory falls by 2 GiB and so does MemAvailable; no meminfo field holds it
  ba::Sample t = s;
  t.free -= 2ull << 30, t.avail -= 2ull << 30;
  check(ba::gpu_of(t) == ba::gpu_of(s) + (2ll << 30) && t.anon == s.anon && ba::held_of(t) == ba::held_of(s),
        "a GPU allocation raises the GPU line by exactly its size and no other");
  // a process's allocation: AnonPages grows by 2 GiB from free memory
  ba::Sample u = s;
  u.free -= 2ull << 30, u.avail -= 2ull << 30, u.anon += 2ull << 30;
  check(ba::gpu_of(u) == ba::gpu_of(s) && u.anon == s.anon + (2ull << 30) && ba::explained_of(u) == ba::used_of(u),
        "a process's allocation raises the processes' line, not the GPU's");
  // page cache that can be given back: Cached grows from free memory, MemAvailable stays
  ba::Sample c = s;
  c.free -= 1ull << 30, c.cached += 1ull << 30;
  check(ba::gpu_of(c) == ba::gpu_of(s) && ba::held_of(c) == ba::held_of(s) && ba::used_of(c) == ba::used_of(s),
        "page cache the kernel can give back is in no line");
  // CUDA counts 2 GiB that the system does not: the remainder moves by exactly that
  ba::Sample w = s;
  w.device_used += 2ull << 30;
  check(ba::unexplained_of(w) == ba::unexplained_of(s) + (2ll << 30), "a gap between CUDA's counter and the system's raises the remainder by its size");
  const uint64_t bound = (uint64_t)(ba::unexplained_of(s) < 0 ? -ba::unexplained_of(s) : ba::unexplained_of(s)) + (1ull << 30);
  check(ba::within(s, bound) && !ba::within(w, bound - (1ull << 29)), "the bound holds for the account and breaks for a remainder that grew past it");
  check(ba::within(w, 0), "an unset bound (0) bounds nothing");
  ba::Sample v = s;
  v.device_used -= 8ull << 30;
  check(ba::unexplained_of(v) < ba::unexplained_of(s) && !ba::within(v, 1ull << 20), "the bound is two-sided: CUDA counting less fails it too");

  // GB10 (unified memory): CUDA's in-use figure is the system's own counter, every process's (main.cpp reads dtotal - dfree). A sample
  // as a Spark gives it must be placed exactly once: nothing left over, nothing counted twice.
  const char* gb =
      "MemTotal:       127617024 kB\nMemFree:          4300000 kB\nMemAvailable:    5650000 kB\nBuffers:            9000 kB\n"
      "Cached:          2100000 kB\nSwapCached:            0 kB\nAnonPages:       1900000 kB\nShmem:           1450000 kB\n"
      "Slab:              700000 kB\nKernelStack:        40000 kB\nPageTables:         30000 kB\n";
  ba::Sample g;
  ba::parse_meminfo(gb, &g);
  g.device_used = (uint64_t)ba::used_of(g), g.own_rss = 2600000ull << 10, g.others_rss = 900000ull << 10;
  check(ba::unexplained_of(g) == 0, "GB10: CUDA's in use is the system's; the account places it once, the remainder is 0");

  ba::Sample all[4] = {s, t, u, v};
  const std::string tab = ba::table(all, 4);
  check(tab.find("unexplained remainder") != std::string::npos && tab.find("GPU memory") != std::string::npos && tab.find("MemAvailable") != std::string::npos &&
            tab.find("byte account") != std::string::npos,
        "the table has the remainder as its own row");

  const ba::Sample live = ba::read_system(0);
  check(live.total > 0 && live.avail > 0 && live.avail <= live.total && live.own_rss > 0, "this machine's /proc is readable by the reader (sanity of the reader only)");

  std::printf("%s byte_account_test: %d failed\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
