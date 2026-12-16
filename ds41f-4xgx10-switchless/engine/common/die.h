// The engine's fatal error: the message to stderr, then abort. A host test installs a handler (die_handler) that throws, so
// "the process ended here" is something a test can observe; the engine installs none. A start the engine refuses (refuse_start) is
// not a fault: its message, then a normal exit with kStartRefusedExit.
#pragma once
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>

// The exit status of a refused start: sysexits.h's EX_CONFIG (systemd shows it as "CONFIG"), so a unit can tell it from a fault
// (RestartPreventExitStatus=78) and a test from a crash
inline constexpr int kStartRefusedExit = 78;

using DieHandler = void (*)(const std::string& message);
inline DieHandler g_die_handler = nullptr;

// The rank, set once at the start: the fatal line then begins with the rank and the wall time, which a worker's log otherwise
// lacks. -1 (a tool, a test): no prefix. A handler (tests) is called with the message alone.
inline int g_die_rank = -1;
inline void die_set_rank(int rank) { g_die_rank = rank; }
inline void die_prefix(char* out, size_t n) {
  if (g_die_rank < 0) {
    if (n) out[0] = 0;
    return;
  }
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  tm t;
  time_t sec = ts.tv_sec;
  localtime_r(&sec, &t);
  std::snprintf(out, n, "rank %d %02d:%02d:%02d.%03d: ", g_die_rank, t.tm_hour, t.tm_min, t.tm_sec, (int)(ts.tv_nsec / 1000000));
}

// printf's format checking on every call (compile time only: -Wformat names a mismatch at its call site)
[[noreturn]] inline void die(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
[[noreturn]] inline void die(const char* fmt, ...) {
  if (g_die_handler) {
    va_list ap;
    va_start(ap, fmt);
    va_list cp;
    va_copy(cp, ap);
    const int n = std::vsnprintf(nullptr, 0, fmt, cp);
    va_end(cp);
    std::string msg((size_t)(n > 0 ? n : 0), '\0');
    std::vsnprintf(msg.data(), msg.size() + 1, fmt, ap);
    va_end(ap);
    g_die_handler(msg);
  }
  char pre[48];
  die_prefix(pre, sizeof pre);
  std::fputs(pre, stderr);
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fputc('\n', stderr);
  std::abort();
}

// A start the engine refuses (its memory cannot hold what the options ask for): the message to stderr as die() writes it, then
// a normal exit with kStartRefusedExit. Not abort: a refusal is the engine doing its job, not a fault, and must not leave a core
// or read as a crash ("dumped core" in systemd's line). A handler (tests) is called as die() calls it.
[[noreturn]] inline void refuse_start(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
[[noreturn]] inline void refuse_start(const char* fmt, ...) {
  if (g_die_handler) {
    va_list ap;
    va_start(ap, fmt);
    va_list cp;
    va_copy(cp, ap);
    const int n = std::vsnprintf(nullptr, 0, fmt, cp);
    va_end(cp);
    std::string msg((size_t)(n > 0 ? n : 0), '\0');
    std::vsnprintf(msg.data(), msg.size() + 1, fmt, ap);
    va_end(ap);
    g_die_handler(msg);
  }
  char pre[48];
  die_prefix(pre, sizeof pre);
  std::fputs(pre, stderr);
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fputc('\n', stderr);
  // what the start wrote before it refused (the store table) reaches the log first; _Exit, not exit: no static destructor runs
  // beside threads (the ring's, CUDA's) that are still alive, as abort ran none
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(kStartRefusedExit);
}
