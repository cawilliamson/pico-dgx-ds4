// The byte account of a Spark once ready: what the system says is in use, split into holders that do not overlap, and what CUDA's
// own counter says beside it. Measured, never summed from the engine's own lines alone. Host only (tests/byte_account_test.cpp).
//
//   used      = MemTotal - MemAvailable
//   GPU       = MemTotal - (MemFree + Buffers + Cached + SwapCached + AnonPages + Slab + KernelStack + PageTables): on unified memory
//               the GPU's allocations are in no meminfo field (the driver holds them)
//   processes = AnonPages (every process's anonymous memory; a process's file and shared pages are in Cached)
//   kernel    = Slab + KernelStack + PageTables
//   held      = MemFree + Buffers + Cached + SwapCached - MemAvailable (cache and shared memory the kernel cannot give back)
//   GPU + processes + kernel + held = used, every byte once.
//   unexplained = CUDA's in-use figure (total minus free) - used: on a GB10 CUDA's counter is system-wide, so the
//                           processes and the kernel are not added to it again; a soak must keep this value flat.
#pragma once
#include <dirent.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace byte_account {

// One rank's reading, bytes. Plain numbers: it goes through one host all-gather.
struct Sample {
  uint64_t total = 0, avail = 0, free = 0, buffers = 0, cached = 0, swap_cached = 0, anon = 0;
  uint64_t slab = 0, kernel_stack = 0, page_tables = 0, shmem = 0;
  uint64_t device_used = 0;  // cudaMemGetInfo: total less free
  uint64_t own_rss = 0;      // this process's resident host memory
  uint64_t others_rss = 0;   // every other process's
};

inline uint64_t meminfo_kb(const char* text, const char* key) {
  const size_t n = std::strlen(key);
  for (const char* p = text; (p = std::strstr(p, key)); p += n) {
    if ((p == text || p[-1] == '\n') && p[n] == ':') {
      unsigned long long kb = 0;
      if (std::sscanf(p + n + 1, " %llu kB", &kb) == 1) return (uint64_t)kb << 10;
    }
  }
  return 0;
}

// The system's part from /proc/meminfo's text (a missing line is 0).
inline void parse_meminfo(const char* text, Sample* s) {
  s->total = meminfo_kb(text, "MemTotal"), s->avail = meminfo_kb(text, "MemAvailable");
  s->slab = meminfo_kb(text, "Slab"), s->kernel_stack = meminfo_kb(text, "KernelStack");
  s->page_tables = meminfo_kb(text, "PageTables"), s->shmem = meminfo_kb(text, "Shmem");
  s->free = meminfo_kb(text, "MemFree"), s->buffers = meminfo_kb(text, "Buffers"), s->cached = meminfo_kb(text, "Cached");
  s->swap_cached = meminfo_kb(text, "SwapCached"), s->anon = meminfo_kb(text, "AnonPages");
}

// VmRSS of a /proc/PID/status text, bytes (0: none)
inline uint64_t parse_vmrss(const char* status) { return meminfo_kb(status, "VmRSS"); }

inline std::string slurp(const char* path) {
  std::string out;
  if (FILE* f = std::fopen(path, "r")) {
    char b[8192];
    size_t n;
    while ((n = std::fread(b, 1, sizeof b - 1, f)) > 0) out.append(b, n);
    std::fclose(f);
  }
  return out;
}

// Reads the system's part and every process's resident memory from /proc: this process's into own_rss, the rest into others_rss.
inline Sample read_system(uint64_t device_used) {
  Sample s;
  parse_meminfo(slurp("/proc/meminfo").c_str(), &s);
  s.device_used = device_used;
  const long self = (long)getpid();
  if (DIR* d = opendir("/proc")) {
    while (const dirent* e = readdir(d)) {
      char* end = nullptr;
      const long pid = std::strtol(e->d_name, &end, 10);
      if (!end || *end || pid <= 0) continue;
      char path[64];
      std::snprintf(path, sizeof path, "/proc/%ld/status", pid);
      const uint64_t rss = parse_vmrss(slurp(path).c_str());
      (pid == self ? s.own_rss : s.others_rss) += rss;
    }
    closedir(d);
  }
  return s;
}

inline int64_t used_of(const Sample& s) { return (int64_t)s.total - (int64_t)s.avail; }
inline int64_t kernel_of(const Sample& s) { return (int64_t)(s.slab + s.kernel_stack + s.page_tables); }
inline int64_t gpu_of(const Sample& s) {
  return (int64_t)s.total - (int64_t)(s.free + s.buffers + s.cached + s.swap_cached + s.anon) - kernel_of(s);
}
inline int64_t held_of(const Sample& s) { return (int64_t)(s.free + s.buffers + s.cached + s.swap_cached) - (int64_t)s.avail; }
// the parts: GPU + processes + kernel + held, each byte in use counted once
inline int64_t explained_of(const Sample& s) { return gpu_of(s) + (int64_t)s.anon + kernel_of(s) + held_of(s); }
// what CUDA counts as in use beyond the system's in-use figure (signed): 0 when the two counters agree, as they do on a GB10
inline int64_t unexplained_of(const Sample& s) { return (int64_t)s.device_used - used_of(s); }

// Whether the remainder is inside `bound` bytes either way (the bound is set from the first soak: 0 = not set, nothing is bounded).
inline bool within(const Sample& s, uint64_t bound) {
  if (bound == 0) return true;
  const int64_t u = unexplained_of(s);
  return (u < 0 ? -u : u) <= (int64_t)bound;
}

// The start table's block: one row a kind of memory, a column a rank, GiB.
inline std::string table(const Sample* all, int n) {
  constexpr double gib = 1073741824.0;
  std::string o = "byte account, GiB by rank 0-" + std::to_string(n - 1) + " (measured at ready; MemTotal, MemAvailable, /proc):\n";
  char b[160];
  const auto row = [&](const char* label, auto f) {
    std::snprintf(b, sizeof b, "  %-52s", label);
    o += b;
    for (int r = 0; r < n; ++r) {
      std::snprintf(b, sizeof b, " %7.2f", (double)f(all[r]) / gib);
      o += b;
    }
    o += "\n";
  };
  row("MemTotal", [](const Sample& s) { return (int64_t)s.total; });
  row("MemAvailable", [](const Sample& s) { return (int64_t)s.avail; });
  row("in use (MemTotal - MemAvailable)", [](const Sample& s) { return used_of(s); });
  row("  GPU memory (in no meminfo field: the driver's)", gpu_of);
  row("  processes' anonymous memory (AnonPages)", [](const Sample& s) { return (int64_t)s.anon; });
  row("  kernel (Slab + KernelStack + PageTables)", kernel_of);
  row("  cache and shared memory held (not available)", held_of);
  row("this process, resident (inside the lines above)", [](const Sample& s) { return (int64_t)s.own_rss; });
  row("the other processes, resident (inside them too)", [](const Sample& s) { return (int64_t)s.others_rss; });
  row("CUDA's in use (total less free)", [](const Sample& s) { return (int64_t)s.device_used; });
  row("unexplained remainder: CUDA's less in use (signed)", unexplained_of);
  return o;
}

}  // namespace byte_account
