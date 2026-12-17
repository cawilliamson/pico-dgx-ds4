// The store's disk tier (spill.h).
#include "model/spill.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/log_detail.h"
#include "common/alloc_seal.h"
#include "common/check.h"
#include "model/disk_file.h"

namespace model::detail {

namespace {

constexpr size_t kReadBuf = 8 << 20;  // the largest block (an end snapshot with the drafter's) is ~6.1 MiB

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void mkdirs(const std::string& dir) {
  for (size_t i = 1; i <= dir.size(); ++i)
    if (i == dir.size() || dir[i] == '/') {
      const std::string d = dir.substr(0, i);
      if (mkdir(d.c_str(), 0700) != 0 && errno != EEXIST) die("spill: mkdir %s: %s", d.c_str(), std::strerror(errno));
    }
}

void io_all(bool wr, int fd, uint8_t* buf, size_t n, size_t off, const std::string& path) {
  while (n) {
    const ssize_t r = wr ? pwrite(fd, buf, n, (off_t)off) : pread(fd, buf, n, (off_t)off);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) die("spill: %s %zu bytes at %zu of %s: %s", wr ? "write" : "read", n, off, path.c_str(),
                    r < 0 ? std::strerror(errno) : "end of file");
    buf += r, off += (size_t)r, n -= (size_t)r;
  }
}

}  // namespace

SpillFile::SpillFile(const std::string& base, size_t bytes, size_t staging, bool reuse, const fileheader::FileHeader& header) {
  const alloc_seal::Scoped seal(alloc_seal::kSide);
  const size_t cut = base.rfind('/');
  const std::string dir = cut == std::string::npos ? "." : base.substr(0, cut);
  mkdirs(dir);
  struct stat ds;
  if (stat(dir.c_str(), &ds) == 0 && ds.st_uid == getuid() && (ds.st_mode & 077)) chmod(dir.c_str(), 0700);
  path_ = base + ".spill";
  size_ = bytes / kPoolGrain * kPoolGrain;
  if (reuse) {  // the sessions a planned stop kept: the file as it is (kept_check looked at it just now)
    fd_ = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_DIRECT);
    if (fd_ < 0 && errno == EINVAL) direct_ = false, fd_ = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    struct stat fs;
    if (fd_ < 0 || fstat(fd_, &fs) != 0 || !S_ISREG(fs.st_mode) || fs.st_uid != getuid() || (fs.st_mode & 0777) != 0600 ||
        (size_t)fs.st_size != size_) {
      unlink((base + ".index").c_str());  // the next start is a clean one
      die("spill: cannot reuse %s, which changed since it was checked", path_.c_str());
    }
  } else {
    unlink(path_.c_str());  // nothing persists from an earlier run
    fd_ = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
    if (fd_ < 0 && errno == EINVAL) {  // a filesystem without O_DIRECT: the page cache, dropped after use
      direct_ = false;
      fd_ = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    }
    if (fd_ < 0) die("spill: open %s: %s", path_.c_str(), std::strerror(errno));
    const int e = posix_fallocate(fd_, 0, (off_t)size_);  // the space is reserved: no write finds the disk full
    if (e) die("spill: reserving %.1f GiB for %s: %s", size_ / 1073741824.0, path_.c_str(), std::strerror(e));
    // block 0 is the file's header: copy A, synced, copy B, synced, before anything else is written
    std::string why;
    if (!diskfile::write_header(fd_, header, &why)) die("spill: %s: %s", path_.c_str(), why.c_str());
    // the file's entry in its directory is made durable too: a file synced does not always bring its name with it
    const int dfd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0 || fsync(dfd) != 0) std::printf("spill: syncing the directory %s after making %s failed: %s\n", dir.c_str(), path_.c_str(), std::strerror(errno));
    if (dfd >= 0) close(dfd);
  }
  staging = std::max<size_t>(staging / kPoolGrain * kPoolGrain, 2 * kReadBuf);
  CUDA_CHECK(cudaHostAlloc(&stage_, staging, cudaHostAllocMapped));  // mapped for the device: an image's kernels write their block here (stage)
  stage_pool_.size = staging;
  stage_pool_.free.emplace(0, staging);
  for (int i = 0; i < 2; ++i) {
    CUDA_CHECK(cudaHostAlloc(&rbuf_[i], kReadBuf, cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreateWithFlags(&rev_[i], cudaEventDisableTiming));
  }
  slots_ = size_ / kPoolGrain;
  CUDA_CHECK(cudaHostAlloc(&sums_, 2 * slots_ * sizeof(uint64_t), cudaHostAllocDefault));
  // timed (the detail log reads copy and checksum times from them); three a flush until the writer ends it: 256 hold 85 flushes queued
  evs_.make("spill", cudaEventDefault, 256);
  th_ = std::thread([this] { writer(); });
  for (size_t i = 1; i < kReadsInFlight; ++i)
    readers_.emplace_back([this] {
      uint64_t seen = 0;
      std::unique_lock<std::mutex> l(rmu_);
      for (;;) {
        rcv_.wait(l, [&] { return rstop_ || rj_.gen != seen; });
        if (rstop_) return;
        seen = rj_.gen;
        l.unlock();
        take_reads();
        l.lock();
      }
    });
}

SpillFile::~SpillFile() {
  {
    std::lock_guard<std::mutex> l(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  sync_cv_.notify_all();
  if (th_.joinable()) th_.join();
  if (sync_th_.joinable()) sync_th_.join();
  {
    std::lock_guard<std::mutex> l(rmu_);
    rstop_ = true;
  }
  rcv_.notify_all();
  for (std::thread& t : readers_) t.join();  // the file is closed after the last sync has finished
  for (cudaEvent_t e : {pre_, start_}) evs_.put(e);
  for (int i = 0; i < 2; ++i) {
    cudaEventSynchronize(rev_[i]);
    cudaEventDestroy(rev_[i]);
    cudaFreeHost(rbuf_[i]);
  }
  cudaFreeHost(stage_);
  cudaFreeHost(sums_);
  if (fd_ >= 0) close(fd_);
  if (!keep_) unlink(path_.c_str());
}

bool SpillFile::grow(size_t bytes) {
  const alloc_seal::Scoped seal(alloc_seal::kSide);
  bytes = bytes / kPoolGrain * kPoolGrain;
  if (bytes <= size_) return true;
  if (!pending_.empty()) die("spill: a grow with writes not yet flushed");
  wait(seq_);  // the writer is idle: no write is between the file and staging
  const int e = posix_fallocate(fd_, (off_t)size_, (off_t)(bytes - size_));
  if (e == ENOSPC || e == EDQUOT) {
    if (ftruncate(fd_, (off_t)size_) != 0) die("spill: cutting %s back to %zu: %s", path_.c_str(), size_, std::strerror(errno));
    return false;
  }
  if (e) die("spill: reserving %.1f GiB more for %s: %s", (bytes - size_) / 1073741824.0, path_.c_str(), std::strerror(e));
  const size_t slots = bytes / kPoolGrain;
  uint64_t* fresh = nullptr;
  CUDA_CHECK(cudaHostAlloc(&fresh, 2 * slots * sizeof(uint64_t), cudaHostAllocDefault));
  std::memset(fresh, 0, 2 * slots * sizeof(uint64_t));
  std::memcpy(fresh, sums_, slots_ * sizeof(uint64_t));                              // sent
  std::memcpy(fresh + slots, sums_ + slots_, slots_ * sizeof(uint64_t));             // came back
  uint64_t* old = sums_;
  {
    std::lock_guard<std::mutex> l(mu_);
    sums_ = fresh, slots_ = slots, size_ = bytes;
  }
  cudaFreeHost(old);
  return true;
}

bool SpillFile::shrink(size_t bytes) {
  const alloc_seal::Scoped seal(alloc_seal::kSide);
  bytes = bytes / kPoolGrain * kPoolGrain;
  if (bytes >= size_) return true;
  if (!pending_.empty()) die("spill: a shrink with writes not yet flushed");
  wait(seq_);  // the writer is idle: no write is between the file and staging
  if (ftruncate(fd_, (off_t)bytes) != 0) return false;
  const size_t slots = bytes / kPoolGrain;
  uint64_t* fresh = nullptr;
  CUDA_CHECK(cudaHostAlloc(&fresh, 2 * slots * sizeof(uint64_t), cudaHostAllocDefault));
  std::memcpy(fresh, sums_, slots * sizeof(uint64_t));                              // sent
  std::memcpy(fresh + slots, sums_ + slots_, slots * sizeof(uint64_t));             // came back
  uint64_t* old = sums_;
  {
    std::lock_guard<std::mutex> l(mu_);
    sums_ = fresh, slots_ = slots, size_ = bytes;
  }
  cudaFreeHost(old);
  return true;
}

// A staging slot of `bytes` for the file's `off`, queued as a write of the flush that is open on st: its offset in staging. Waits while
// staging is full.
size_t SpillFile::slot(size_t n, size_t off, cudaStream_t st, std::shared_ptr<const blockhead::ZoneFill> fill) {
  if (off + n > size_) die("spill: a write of %zu bytes at %zu past the file's %zu", n, off, size_);
  if (fill && n != blockhead::kBlockBytes) die("spill: a zone for a write of %zu bytes, which is not a block", n);
  size_t at;
  for (;;) {
    {
      std::lock_guard<std::mutex> l(mu_);
      at = stage_pool_.take_off(n);
    }
    if (at != Pool::kNone) break;
    flush(st);  // what waits in staging goes to the writer, which then makes room
    std::unique_lock<std::mutex> l(mu_);
    cv_.wait(l, [&] { return q_.empty() || stage_pool_.largest() >= n; });
    if (q_.empty() && stage_pool_.largest() < n) die("spill: %zu bytes do not fit the staging buffer", n);
  }
  if (!pending_.empty() && pend_st_ != st) die("spill: a write on stream %p while writes of stream %p are not flushed", (void*)st, (void*)pend_st_);
  pend_st_ = st;
  if (pending_.empty()) {  // a flush's first write: timed from here
    start_ = evs_.get();
    CUDA_CHECK(cudaEventRecord(start_, st));
    batch_ = 0;
  }
  pending_.push_back(Job{++seq_, at, off, n, nullptr, false, std::move(fill)});
  batch_ += n;
  return at;
}

uint64_t SpillFile::write(const void* src, size_t bytes, size_t off, cudaStream_t st, std::shared_ptr<const blockhead::ZoneFill> fill) {
  const size_t n = Pool::round(bytes);
  const size_t at = slot(n, off, st, std::move(fill));
  CUDA_CHECK(cudaMemcpyAsync(stage_ + at, src, n, cudaMemcpyDeviceToHost, st));
  return seq_;
}

// The slot itself, for a caller whose kernels on st write the block where it is written from: no copy to staging. The memory is pinned and
// mapped for the device; the kernels must be queued on st before the flush (its event is what the writer waits for).
void* SpillFile::stage(size_t bytes, size_t off, cudaStream_t st, uint64_t* seq, std::shared_ptr<const blockhead::ZoneFill> fill) {
  const size_t n = Pool::round(bytes);
  const size_t at = slot(n, off, st, std::move(fill));
  *seq = seq_;
  return stage_ + at;
}

void SpillFile::begin(cudaStream_t st) {
  if (pre_) return;
  pre_ = evs_.get();
  CUDA_CHECK(cudaEventRecord(pre_, st));
}

bool SpillFile::room(size_t bytes) {
  std::lock_guard<std::mutex> l(mu_);
  return stage_pool_.largest() >= Pool::round(bytes);
}

void SpillFile::flush(cudaStream_t st) {
  if (pending_.empty()) return;
  if (pend_st_ != st) die("spill: a flush on stream %p of writes queued on stream %p", (void*)st, (void*)pend_st_);
  pend_st_ = nullptr;
  const cudaEvent_t ev = evs_.get();
  CUDA_CHECK(cudaEventRecord(ev, st));
  for (auto& j : pending_) j.ev = ev;
  Job& l = pending_.back();
  l.last = true;
  l.pre = pre_, l.start = start_, l.batch = batch_;
  pre_ = start_ = nullptr;
  {
    std::lock_guard<std::mutex> l(mu_);
    q_.insert(q_.end(), pending_.begin(), pending_.end());
  }
  pending_.clear();
  cv_.notify_all();
}

void SpillFile::wait(uint64_t seq) {
  if (!pending_.empty() && seq >= pending_.front().seq) die("spill: waiting for write %llu before its flush", (unsigned long long)seq);
  std::unique_lock<std::mutex> l(mu_);
  cv_.wait(l, [&] { return done_ >= seq; });
}

void SpillFile::sync() {
  if (!pending_.empty()) die("spill: a sync with writes not yet flushed");
  wait(seq_);
  if (fdatasync(fd_) != 0) die("spill: fdatasync %s: %s", path_.c_str(), std::strerror(errno));
}

void SpillFile::start_sync(int ms, size_t bytes) {
  if (ms <= 0 || sync_th_.joinable()) return;
  {
    std::lock_guard<std::mutex> l(mu_);
    sync_ms_ = ms, sync_bytes_ = bytes;
  }
  sync_th_ = std::thread([this] { syncer(); });
}

void SpillFile::note_written(size_t bytes) {
  std::lock_guard<std::mutex> l(mu_);
  if (sync_ms_ <= 0) return;
  if (unsynced_bytes_ == 0 && first_unsynced_s_ == 0) first_unsynced_s_ = now_s();
  unsynced_bytes_ += bytes;
  if (sync_bytes_ && unsynced_bytes_ >= sync_bytes_) sync_cv_.notify_one();
}

void SpillFile::set_gate(std::shared_ptr<WriteGate> gate) {
  std::lock_guard<std::mutex> l(mu_);
  gate_ = std::move(gate);
}

void SpillFile::raise_header(const model::fileheader::FileHeader& h) {
  std::string why;
  if (!diskfile::write_header(fd_, h, &why)) die("spill: %s: %s", path_.c_str(), why.c_str());
}

SpillFile::SyncStats SpillFile::sync_stats() {
  std::lock_guard<std::mutex> l(mu_);
  SyncStats s = sync_stats_;
  s.synced_seq = synced_;
  s.oldest_unsynced_s = first_unsynced_s_ > 0 ? now_s() - first_unsynced_s_ : 0;
  return s;
}

// Every `sync_ms_` if something was written since the last sync, or after `sync_bytes_` bytes: the writes finished so far (`done_`, read under the lock) are durable once the
// fdatasync that follows returns; the lock is not held across it. A write that finished during the sync is in the next one.
void SpillFile::syncer() {
  std::unique_lock<std::mutex> l(mu_);
  for (;;) {
    sync_cv_.wait_for(l, std::chrono::milliseconds(sync_ms_), [&] { return stop_ || (sync_bytes_ && unsynced_bytes_ >= sync_bytes_); });
    if (done_ == synced_ && unsynced_bytes_ == 0) {
      if (stop_) return;
      continue;
    }
    if (stop_ && !keep_) return;  // a file that is going away is not synced
    const uint64_t upto = done_, bytes = unsynced_bytes_;
    unsynced_bytes_ = 0, first_unsynced_s_ = 0;
    l.unlock();
    if (sync_hook) sync_hook();
    const double t0 = now_s();
    if (fdatasync(fd_) != 0) die("spill: fdatasync %s: %s", path_.c_str(), std::strerror(errno));
    const double dt = now_s() - t0;
    l.lock();
    synced_ = std::max(synced_, upto);
    ++sync_stats_.syncs, sync_stats_.ns_sum += (uint64_t)(dt * 1e9), sync_stats_.ns_max = std::max<uint64_t>(sync_stats_.ns_max, (uint64_t)(dt * 1e9));
    sync_stats_.bytes_sum += bytes, sync_stats_.bytes_max = std::max<uint64_t>(sync_stats_.bytes_max, bytes);
    cv_.notify_all();
    if (stop_) return;
  }
}

void SpillFile::read(void* dst, size_t bytes, size_t off, cudaStream_t st) {
  const size_t n = Pool::round(bytes);
  if (n > kReadBuf || off + n > size_) die("spill: a read of %zu bytes at %zu", n, off);
  const int b = rnext_;
  rnext_ ^= 1;
  CUDA_CHECK(cudaEventSynchronize(rev_[b]));  // its last copy has left the buffer
  io_all(false, fd_, rbuf_[b], n, off, path_);
  CUDA_CHECK(cudaMemcpyAsync(dst, rbuf_[b], n, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaEventRecord(rev_[b], st));
  if (!direct_) posix_fadvise(fd_, (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
}

// The blocks of the current read_many job, one at a time to whoever asks (the caller and the helpers), until none is left
void SpillFile::take_reads() {
  for (;;) {
    size_t i, off, stride;
    uint8_t* dst;
    {
      std::lock_guard<std::mutex> l(rmu_);
      if (rj_.next >= rj_.n) return;
      i = rj_.next++, off = rj_.offs[i], stride = rj_.stride, dst = rj_.base + i * stride;
    }
    if (read_hook) read_hook();
    io_all(false, fd_, dst, stride, off, path_);
    if (!direct_) posix_fadvise(fd_, (off_t)off, (off_t)stride, POSIX_FADV_DONTNEED);
    std::lock_guard<std::mutex> l(rmu_);
    if (++rj_.done == rj_.n) rdone_.notify_all();
  }
}

void SpillFile::read_many(const size_t* offs, size_t n, size_t bytes, cudaStream_t st, const std::function<void(size_t, const uint8_t*)>& each) {
  const size_t stride = Pool::round(bytes);
  if (!n) return;
  if (n * stride > kReadBuf) die("spill: %zu reads of %zu bytes do not fit the read buffer", n, stride);
  for (size_t i = 0; i < n; ++i)
    if (offs[i] + stride > size_) die("spill: a read of %zu bytes at %zu", stride, offs[i]);
  CUDA_CHECK(cudaEventSynchronize(rev_[0]));  // the last copies out of the buffer are done
  {
    std::lock_guard<std::mutex> l(rmu_);
    rj_.offs = offs, rj_.n = n, rj_.stride = stride, rj_.base = rbuf_[0], rj_.next = rj_.done = 0, ++rj_.gen;
  }
  rcv_.notify_all();
  take_reads();
  {
    std::unique_lock<std::mutex> l(rmu_);
    rdone_.wait(l, [&] { return rj_.done == rj_.n; });
  }
  for (size_t i = 0; i < n; ++i) each(i, rbuf_[0] + i * stride);
  CUDA_CHECK(cudaEventRecord(rev_[0], st));
}

void SpillFile::writer() {
  cudaEvent_t waited = nullptr;
  double t_landed = 0;
  for (;;) {
    Job j;
    size_t run = 1, bytes = 0;  // j and the jobs of its flush that follow it both in the file and in staging: one write (kMergeMax bytes at most)
    struct Zone {
      size_t at, off;  // the block's place in staging and in the file
      std::shared_ptr<const blockhead::ZoneFill> fill;
    };
    std::vector<Zone> fills;  // the zones of the run's blocks
    std::shared_ptr<WriteGate> gate;
    {
      std::unique_lock<std::mutex> l(mu_);
      cv_.wait(l, [&] { return stop_ || !q_.empty(); });
      if (q_.empty()) return;  // stopping, and every flushed write is in the file
      const Job first = q_.front();
      bytes = first.n;
      while (run < q_.size()) {
        const Job& a = q_[run - 1];
        const Job& b = q_[run];
        if (a.last || b.ev != a.ev || b.at != a.at + a.n || b.off != a.off + a.n || bytes + b.n > kMergeMax) break;
        bytes += b.n, ++run;
      }
      for (size_t k = 0; k < run; ++k)
        if (q_[k].fill) fills.push_back({q_[k].at, q_[k].off, q_[k].fill});
      j = q_[run - 1];  // the run's last job: its seq is the one done, and the flush's log and events are its when it is the flush's last
      j.at = first.at, j.off = first.off, j.n = bytes;
      gate = gate_;
    }
    if (j.ev != waited) {
      CUDA_CHECK(cudaEventSynchronize(j.ev));  // the blocks are in staging (copied there, or made there by the stream's kernels)
      waited = j.ev;
      t_landed = now_s();
    }
    // every block's zone is complete in its own slot: the stream is done with the slot (the event), and nobody reads it before this write
    const uint64_t wall = (uint64_t)std::time(nullptr);  // the time of these writes; it is kept in each block's head and read by nothing that decides
    for (const Zone& z : fills)
      if (!blockhead::fill_zone(stage_ + z.at + blockhead::kHeadOff, *z.fill, wall, (uint32_t)(z.off / blockhead::kBlockBytes)))
        die("spill: the zone of the block at staging %zu does not fit its pages", z.at);
    if (gate) gate->wait_clear(j.off, j.n);  // waits until a stored result's write on these bytes (its entry was dropped and the blocks handed on) has ended
    io_all(true, fd_, stage_ + j.at, j.n, j.off, path_);
    if (!direct_) {
      fdatasync(fd_);
      posix_fadvise(fd_, (off_t)j.off, (off_t)j.n, POSIX_FADV_DONTNEED);
    }
    if (j.last) {
      if (g_log_detail) {  // common/log_detail.h
        float sum_ms = 0, copy_ms = 0;
        if (j.pre) CUDA_CHECK(cudaEventElapsedTime(&sum_ms, j.pre, j.start));
        CUDA_CHECK(cudaEventElapsedTime(&copy_ms, j.start, j.ev));
        const double w = now_s() - t_landed;
        std::printf("spill: %.1f MiB to staging in %.2f ms on the stream (%.1f GB/s; checksums before it %.2f ms), "
                    "then to the file in %.1f ms (%.2f GB/s)\n",
                    j.batch / 1048576.0, copy_ms, j.batch / std::max(1e-6, (double)copy_ms) / 1e6, sum_ms, 1e3 * w,
                    j.batch / std::max(1e-9, w) / 1e9);
      }
      for (cudaEvent_t e : {j.pre, j.start, j.ev})
        evs_.put(e);
      waited = nullptr;
    }
    {
      std::lock_guard<std::mutex> l(mu_);
      for (size_t k = 0; k < run; ++k) {
        stage_pool_.give_off(q_.front().at, q_.front().n);
        q_.pop_front();
      }
      done_ = j.seq;
      if (sync_ms_ > 0) {  // the sync thread's account: what is written and not yet synced
        if (unsynced_bytes_ == 0 && first_unsynced_s_ == 0) first_unsynced_s_ = now_s();
        unsynced_bytes_ += j.n;
        if (sync_bytes_ && unsynced_bytes_ >= sync_bytes_) sync_cv_.notify_one();
      }
    }
    cv_.notify_all();
  }
}

}  // namespace model::detail
