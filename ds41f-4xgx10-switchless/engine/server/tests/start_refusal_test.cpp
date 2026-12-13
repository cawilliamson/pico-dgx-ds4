// common/die.h refuse_start: a start the engine refuses ends with its message and a normal exit (kStartRefusedExit), never abort.
// Through die() (an abort) systemd would read a refused start as "dumped core". A child process
// calls refuse_start after writing a line to stdout (as main.cpp writes the store table before it refuses); the parent checks
// the child exited (not a signal) with kStartRefusedExit, that the message reached stderr with its arguments, and that the stdout
// line was not lost. Host only: no engine, no GPU.
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <string>

#include "common/die.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}

std::string read_all(int fd) {
  std::string s;
  char buf[4096];
  ssize_t n;
  while ((n = read(fd, buf, sizeof buf)) > 0) s.append(buf, (size_t)n);
  return s;
}
}  // namespace

int main() {
  int out[2], err[2];
  if (pipe(out) != 0 || pipe(err) != 0) {
    std::printf("FAIL pipe\n");
    return 1;
  }
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    // the child: no core file if it aborts (a build whose refuse_start aborts), stdout and stderr into the pipes, stdout line-buffered as main.cpp
    // sets it, and a rank prefix as the engine's
    rlimit none{0, 0};
    setrlimit(RLIMIT_CORE, &none);
    dup2(out[1], 1);
    dup2(err[1], 2);
    close(out[0]);
    close(err[0]);
    setvbuf(stdout, nullptr, _IOFBF, 1 << 16);  // fully buffered: the table must still reach the log
    std::printf("the store table (rank 0)\n");
    die_set_rank(0);
    refuse_start("the start is refused: the store of %d numbers cannot hold %s", 84, "one conversation");
  }
  close(out[1]);
  close(err[1]);
  const std::string o = read_all(out[0]), e = read_all(err[0]);
  int st = 0;
  waitpid(pid, &st, 0);
  check(!WIFSIGNALED(st), WIFSIGNALED(st) ? ("a refused start is not a crash: it ended by signal " + std::to_string(WTERMSIG(st))).c_str()
                                          : "a refused start is not a crash: no signal");
  check(WIFEXITED(st) && WEXITSTATUS(st) == kStartRefusedExit,
        ("a refused start exits normally with " + std::to_string(kStartRefusedExit) + " (exited " + std::to_string(WIFEXITED(st)) +
         ", status " + std::to_string(WIFEXITED(st) ? WEXITSTATUS(st) : -1) + ")")
            .c_str());
  check(e.find("the start is refused: the store of 84 numbers cannot hold one conversation") != std::string::npos &&
            e.rfind("rank 0 ", 0) == 0,
        ("its message on stderr, with the rank's prefix: " + e).c_str());
  check(o.find("the store table (rank 0)") != std::string::npos,
        ("what it wrote to stdout before refusing is not lost: [" + o + "]").c_str());
  std::printf("%s\n", fails ? "start_refusal_test: FAIL" : "start_refusal_test: PASS");
  return fails ? 1 : 0;
}
