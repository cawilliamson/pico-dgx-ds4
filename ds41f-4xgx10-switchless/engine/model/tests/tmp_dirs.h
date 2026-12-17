// The directories a host test makes under /tmp, removed when the test ends (a registered directory, whole, at exit) or when a guard goes out of scope.
// A test that made them and left them behind would fill /tmp with tens of thousands of small directories per run.
#pragma once
#include <stdlib.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace tmpdirs {

inline std::vector<std::string>& registered() {
  static std::vector<std::string> v;
  return v;
}
struct AtExit {
  AtExit() { (void)registered(); }  // made first, so the list outlives this when both are destroyed at exit
  ~AtExit() {
    for (const std::string& d : registered()) {
      std::error_code ec;
      std::filesystem::remove_all(d, ec);
    }
  }
};
inline AtExit g_at_exit;  // destroyed when the test's main returns or exit() is called

// makes a directory with mkdtemp(template) and registers it for removal at exit; the test ends with a message if it cannot be made
inline std::string make(const char* tmpl) {
  std::string t = tmpl;
  if (!mkdtemp(t.data())) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  registered().push_back(t);
  return t;
}
// a directory that goes when the guard does
struct Guard {
  std::string dir;
  ~Guard() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

}  // namespace tmpdirs
