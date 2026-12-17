// The disk tier's file header and head scan (disk_file.h).
#include "model/disk_file.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace model::diskfile {

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Aligned {  // a page-aligned buffer (O_DIRECT)
  void* p = nullptr;
  explicit Aligned(size_t n) {
    if (posix_memalign(&p, 4096, n)) p = nullptr;
  }
  ~Aligned() { std::free(p); }
  Aligned(const Aligned&) = delete;
  Aligned& operator=(const Aligned&) = delete;
};

// the file opened for reading with O_DIRECT where the file system supports it (-1 with errno set when it cannot be opened)
int open_read(const std::string& path, bool* direct) {
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_DIRECT);
  *direct = fd >= 0;
  if (fd < 0 && errno == EINVAL) fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  return fd;
}

bool pread_all(int fd, void* buf, size_t n, size_t off) {
  uint8_t* p = (uint8_t*)buf;
  while (n) {
    const ssize_t r = pread(fd, p, n, (off_t)off);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    p += r, off += (size_t)r, n -= (size_t)r;
  }
  return true;
}

}  // namespace

fileheader::FileRead read_header(const std::string& path) {
  fileheader::FileRead out;
  bool direct = false;
  const int fd = open_read(path, &direct);
  if (fd < 0) {
    out.why = path + ": " + std::strerror(errno);
    return out;
  }
  Aligned a(fileheader::kCopyBytes), b(fileheader::kCopyBytes);
  if (!a.p || !b.p) {
    close(fd);
    out.why = "no memory for the header's pages";
    return out;
  }
  // a copy that cannot be read (a short file) is a bad copy, like a torn one
  std::memset(a.p, 0, fileheader::kCopyBytes), std::memset(b.p, 0, fileheader::kCopyBytes);
  const bool ra = pread_all(fd, a.p, fileheader::kCopyBytes, fileheader::kCopyAOff);
  const bool rb = pread_all(fd, b.p, fileheader::kCopyBytes, fileheader::kCopyBOff);
  close(fd);
  if (!ra) std::memset(a.p, 0, fileheader::kCopyBytes);
  if (!rb) std::memset(b.p, 0, fileheader::kCopyBytes);
  out.pick = fileheader::pick((const uint8_t*)a.p, (const uint8_t*)b.p);
  if (!out.pick.ok) {
    out.why = std::string("the file's header has no good copy (copy A: ") + fileheader::reading_name(out.pick.a) + ", copy B: " +
              fileheader::reading_name(out.pick.b) + ")";
    return out;
  }
  if (!fileheader::layout_ok(out.pick.header)) {
    out.why = "the file's blocks were written with other sizes (block " + std::to_string(out.pick.header.block_bytes) + ", data " +
              std::to_string(out.pick.header.data_bytes) + ", zone " + std::to_string(out.pick.header.zone_bytes) + ", head " +
              std::to_string(out.pick.header.head_words) + " words)";
    return out;
  }
  out.ok = true;
  return out;
}

bool write_header(int fd, const fileheader::FileHeader& h, std::string* why) {
  Aligned page(fileheader::kCopyBytes);
  if (!page.p) {
    *why = "no memory for the header's page";
    return false;
  }
  fileheader::pack(h, (uint8_t*)page.p);
  for (const size_t off : {fileheader::kCopyAOff, fileheader::kCopyBOff}) {
    const uint8_t* p = (const uint8_t*)page.p;
    size_t n = fileheader::kCopyBytes, at = off;
    while (n) {
      const ssize_t r = pwrite(fd, p, n, (off_t)at);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) {
        *why = std::string("writing the file's header: ") + (r < 0 ? std::strerror(errno) : "short write");
        return false;
      }
      p += r, at += (size_t)r, n -= (size_t)r;
    }
    if (fdatasync(fd) != 0) {  // copy A is on the disk before copy B is written
      *why = std::string("syncing the file's header: ") + std::strerror(errno);
      return false;
    }
  }
  return true;
}

bool scan(const std::string& path, size_t file_bytes, int in_flight, blockhead::ScanResult* out, std::string* why, const ReadFault& fault) {
  using namespace blockhead;
  *out = ScanResult();
  const size_t nblocks = file_bytes / kBlockBytes;
  out->blocks = nblocks > 1 ? nblocks - 1 : 0;
  bool direct = false;
  const int fd = open_read(path, &direct);
  if (fd < 0) {
    *why = path + ": " + std::strerror(errno);
    return false;
  }
  const int cached = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);  // for the second try, which goes through the page cache
  const double t0 = now_s();
  const int threads = std::max(1, in_flight);
  std::atomic<size_t> next{1};  // block 0 is the file's header
  std::atomic<size_t> failed{0};
  std::vector<std::vector<ScanHead>> found((size_t)threads);
  const auto run = [&](int t) {
    Aligned page(kPageBytes);
    if (!page.p) {
      failed += nblocks;
      return;
    }
    for (size_t b; (b = next.fetch_add(1)) < nblocks;) {
      const size_t at = b * kBlockBytes + kHeadOff;
      bool ok = !(fault && !fault(b, 0)) && pread_all(fd, page.p, kPageBytes, at);
      if (!ok) {  // once more, through the cache
        ok = cached >= 0 && !(fault && !fault(b, 1)) && pread_all(cached, page.p, kPageBytes, at);
        if (cached >= 0) posix_fadvise(cached, (off_t)at, (off_t)kPageBytes, POSIX_FADV_DONTNEED);
      } else if (!direct) {  // no O_DIRECT here: the page just read is not kept
        posix_fadvise(fd, (off_t)at, (off_t)kPageBytes, POSIX_FADV_DONTNEED);
      }
      if (!ok) {
        ++failed;
        continue;
      }
      BlockHead h;
      if (head_unpack((const uint8_t*)page.p, &h) == Reading::kOk && h.block == b) found[(size_t)t].push_back(scan_head_of(h, b));
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t) pool.emplace_back(run, t);
  run(0);
  for (auto& th : pool) th.join();
  close(fd);
  if (cached >= 0) close(cached);
  std::vector<ScanHead> all;
  for (auto& v : found) all.insert(all.end(), v.begin(), v.end());
  std::sort(all.begin(), all.end(), [](const ScanHead& x, const ScanHead& y) { return x.block < y.block; });
  for (const ScanHead& h : all) out->note(h);
  out->failed = failed.load();
  out->seconds = now_s() - t0;
  return true;
}

bool read_zones(const std::string& path, const std::vector<size_t>& blocks, int in_flight, std::vector<std::vector<uint8_t>>* out, std::vector<uint8_t>* ok, std::string* why) {
  out->assign(blocks.size(), {});
  ok->assign(blocks.size(), 0);
  if (blocks.empty()) return true;
  bool direct = false;
  const int fd = open_read(path, &direct);
  if (fd < 0) {
    *why = path + ": " + std::strerror(errno);
    return false;
  }
  std::atomic<size_t> next{0};
  const auto run = [&] {
    Aligned buf(blockhead::kAfterStampBytes);
    if (!buf.p) return;
    for (size_t i; (i = next.fetch_add(1)) < blocks.size();) {
      const size_t at = blocks[i] * blockhead::kBlockBytes + blockhead::kAfterStampOff;
      if (!pread_all(fd, buf.p, blockhead::kAfterStampBytes, at)) continue;
      (*out)[i].assign((uint8_t*)buf.p, (uint8_t*)buf.p + blockhead::kAfterStampBytes);
      (*ok)[i] = 1;
      if (!direct) posix_fadvise(fd, (off_t)at, (off_t)blockhead::kAfterStampBytes, POSIX_FADV_DONTNEED);  // no O_DIRECT here: the pages just read are not kept
    }
  };
  std::vector<std::thread> pool;
  const int threads = (int)std::min<size_t>((size_t)std::max(1, in_flight), blocks.size());
  for (int t = 1; t < threads; ++t) pool.emplace_back(run);
  run();
  for (auto& th : pool) th.join();
  close(fd);
  return true;
}

}  // namespace model::diskfile
