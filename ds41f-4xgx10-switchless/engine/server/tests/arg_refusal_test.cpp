// A bad argument refuses the start (refuse_start: the message, then exit kStartRefusedExit, which the unit
// does not restart), never a crash through die(). Reads main.cpp (ENGINE_SRC); then a child that refuses as
// the parse does exits 78 with the message. Host only.
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "common/die.h"

#ifndef ENGINE_SRC
#error "ENGINE_SRC: the engine's source directory"
#endif

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
std::string slurp(const std::string& p) {
  std::ifstream f(p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
int count(const std::string& s, const std::string& w) {
  int n = 0;
  for (size_t i = s.find(w); i != std::string::npos; i = s.find(w, i + 1)) ++n;
  return n;
}
std::string body(const std::string& src, const std::string& head) {
  const size_t b = src.find(head);
  if (b == std::string::npos) return "";
  const size_t e = src.find("\n}\n", b);
  return src.substr(b, e == std::string::npos ? std::string::npos : e - b + 3);
}
}  // namespace

int main() {
  const std::string src = slurp(std::string(ENGINE_SRC) + "/server/main.cpp");
  check(!src.empty(), "server/main.cpp read");
  const std::string p = body(src, "Args parse(int argc, char** argv) {");
  check(!p.empty(), "parse() found");
  check(count(p, "die(") == 0, "parse(): no die() on a bad argument (" + std::to_string(count(p, "die(")) + " left): each ends in refuse_start");
  check(count(p, "refuse_start(") >= 30, "parse(): its checks refuse the start (" + std::to_string(count(p, "refuse_start(")) + " refuse_start)");
  check(p.find("refuse_start(\"--disk-tag: at most 32 of a-z, 0-9, _ and -\")") != std::string::npos,
        "--disk-tag's check (an upper-case tag) refuses the start");
  const std::string m = body(src, "int main(int argc, char** argv) {");
  const size_t e0 = m.find("model::exact::env_error"), e1 = m.find("model::rowattn::env_error");
  const std::string env = e0 == std::string::npos || e1 == std::string::npos ? "" : m.substr(e0, m.find('\n', e1) - e0);
  check(!env.empty() && count(env, "refuse_start(") == 3 && count(env, "die(") == 0,
        "the DSGB10_* settings out of range (exact, copy, row attention) refuse the start");

  auto line_of = [](const std::string& t, const std::string& w) {
    const size_t at = t.find(w);
    if (at == std::string::npos) return std::string();
    const size_t b = t.rfind('\n', at) + 1;
    return t.substr(b, t.find('\n', at) - b);
  };
  auto call_of = [](const std::string& t, const std::string& w) {
    const size_t at = t.find(w);
    if (at == std::string::npos) return std::string();
    size_t b = at;
    for (int k = 0; k < 3 && b > 0; ++k) b = t.rfind('\n', b - 1);
    return t.substr(b, at - b + w.size());
  };
  for (const char* w : {"copy drafting settings differ between the ranks", "the Gumbel sampler settings differ between the ranks",
                        "the prompt attention's settings differ between the ranks", "DSGB10_MIX_SPLIT differs between the ranks",
                        "--engram-vram require: the display reservation is not available", "unknown mode %s"}) {
    const std::string c = call_of(src, w);
    check(!c.empty() && c.rfind("refuse_start(") != std::string::npos && c.rfind("refuse_start(") > (c.rfind("die(") == std::string::npos ? 0 : c.rfind("die(")),
          std::string("refuses the start: ") + w);
  }
  check(line_of(src, "model::exact::wide_disagree(all").find("refuse_start(") != std::string::npos,
        "refuses the start: the exact wide steps' settings differ between the ranks");
  const std::string sv = slurp(std::string(ENGINE_SRC) + "/server/serve.cpp");
  check(line_of(sv, "snapshots per prefill chunk").find("refuse_start(") != std::string::npos,
        "refuses the start: more snapshots a prefill chunk than the engine keeps (--snap-every)");
  const std::string vd = call_of(src, "the vision weight files are not one set");
  check(!vd.empty() && vd.find("refuse_start(") != std::string::npos && vd.find("die(") == std::string::npos,
        "refuses the start: the vision files are not one set");
  check(src.find("the vision weight files are not one set: a different or damaged file") != std::string::npos &&
            line_of(src, "the vision weight files are not one set").find("digests of ranks 0-3") != std::string::npos,
        "the vision check says a different or damaged file and prints the four digests");
  check(src.find("copy drafting settings differ between the ranks") != std::string::npos &&
            src.find("a different or damaged file", src.find("copy drafting settings differ between the ranks")) <
                src.find("\n", src.find("table file hash", src.find("copy drafting settings differ between the ranks"))) + 400,
        "the copy table's check says a different or damaged file beside its hashes");

  std::fflush(stdout);
  int fd[2];
  if (pipe(fd) != 0) return 2;
  const pid_t pid = fork();
  if (pid == 0) {
    close(fd[0]);
    dup2(fd[1], 2);
    refuse_start("--disk-tag: at most 32 of a-z, 0-9, _ and -");
  }
  close(fd[1]);
  std::string err;
  char buf[512];
  ssize_t n;
  while ((n = read(fd[0], buf, sizeof buf)) > 0) err.append(buf, (size_t)n);
  int st = 0;
  waitpid(pid, &st, 0);
  check(WIFEXITED(st) && WEXITSTATUS(st) == kStartRefusedExit, "a refused start exits 78 (not a signal, no core)");
  check(err.find("--disk-tag: at most 32") != std::string::npos, "its message reaches stderr");

  std::printf("arg_refusal_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
