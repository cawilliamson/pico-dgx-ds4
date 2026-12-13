// vit::load_kernels and comm::load_kernels load every kernel they name, so that none is loaded at its first launch inside a run
// whose kernels must overlap (CUDA's lazy loading; CUDA Programming Guide, "Lazy Loading").
//   vit_load_test [--child]
// Under lazy loading (the default, and the engine's) the first call of each must take the loads and a second only the lookups:
// first - second well above the lookups alone. The control runs this binary again with CUDA_MODULE_LOADING=EAGER (every kernel
// loaded when the context starts): there the first call costs what the second does, so the difference this test reads is the
// loading and nothing else. One GPU, no ring; run it with the engine stopped (it makes a CUDA context).
#include <cuda.h>
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "comm/collectives.h"
#include "common/check.h"
#include "vision/vit_overlap.h"

namespace {

struct Reading {
  int lazy = -1;                       // 1 lazy, 0 eager
  double vit1 = 0, vit2 = 0, comm1 = 0, comm2 = 0;  // ms of the first and second call of each
  int nvit = 0, ncomm = 0;
};

Reading measure() {
  Reading r;
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaFree(nullptr));  // the context
  CUmoduleLoadingMode mode;
  if (cuModuleGetLoadingMode(&mode) != CUDA_SUCCESS) die("cuModuleGetLoadingMode failed");
  r.lazy = mode == CU_MODULE_LAZY_LOADING ? 1 : 0;
  r.nvit = vit::load_kernels(&r.vit1);
  vit::load_kernels(&r.vit2);
  r.ncomm = comm::load_kernels(&r.comm1);
  comm::load_kernels(&r.comm2);
  return r;
}

void print(const char* tag, const Reading& r) {
  std::printf("%s: loading %s; vit %d kernels %.3f ms then %.3f ms; comm %d kernels %.3f ms then %.3f ms\n", tag,
              r.lazy ? "lazy" : "eager", r.nvit, r.vit1, r.vit2, r.ncomm, r.comm1, r.comm2);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--child") == 0) {
    const Reading r = measure();
    std::printf("CHILD %d %.6f %.6f %.6f %.6f %d %d\n", r.lazy, r.vit1, r.vit2, r.comm1, r.comm2, r.nvit, r.ncomm);
    return 0;
  }
  // the control first, in a process of its own (the loading mode is read when CUDA starts)
  int fd[2];
  if (pipe(fd) != 0) die("pipe");
  const pid_t pid = fork();
  if (pid == 0) {
    dup2(fd[1], 1);
    close(fd[0]);
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    execl("/proc/self/exe", argv[0], "--child", (char*)nullptr);
    _exit(127);
  }
  close(fd[1]);
  std::string out;
  char buf[256];
  for (ssize_t n; (n = read(fd[0], buf, sizeof buf)) > 0;) out.append(buf, (size_t)n);
  int status = 0;
  waitpid(pid, &status, 0);
  Reading e;
  const size_t at = out.find("CHILD ");
  if (at == std::string::npos || std::sscanf(out.c_str() + at, "CHILD %d %lf %lf %lf %lf %d %d", &e.lazy, &e.vit1, &e.vit2, &e.comm1, &e.comm2, &e.nvit,
                                                       &e.ncomm) != 7)
    die("the eager child printed no reading: %s", out.c_str());
  const Reading l = measure();
  if (std::getenv("CUDA_MODULE_LOADING")) std::printf("note: CUDA_MODULE_LOADING=%s is set here\n", std::getenv("CUDA_MODULE_LOADING"));
  print("this process", l);
  print("control (CUDA_MODULE_LOADING=EAGER)", e);
  int fails = 0;
  auto expect = [&](bool ok, const std::string& what) {
    if (!ok) fails++;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  };
  expect(l.lazy == 1, "this process loads lazily (the engine's default): there is something to load ahead");
  expect(e.lazy == 0, "the control's context loaded every kernel at its start");
  // the loads: the excess of the first call over the second, here against the control's (which loads nothing)
  const double lv = l.vit1 - l.vit2, lc = l.comm1 - l.comm2, ev = e.vit1 - e.vit2, ec = e.comm1 - e.comm2;
  expect(lv > 4 * std::max(ev, 0.01) && lc > 4 * std::max(ec, 0.01),
         "the first call of each loaded its kernels (its excess over the second call is more than 4 times the control's)");
  expect(l.vit2 < 0.5 * l.vit1 && l.comm2 < 0.5 * l.comm1, "a second call only looks the kernels up (under half the first)");
  std::printf("%s\n", fails ? "FAILED" : "all ok");
  return fails ? 1 : 0;
}
