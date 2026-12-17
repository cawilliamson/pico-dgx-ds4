// The file side of stored image results (img_results.h): an entry's blocks written and read back by pread and pwrite on a descriptor of its own (O_DIRECT where
// the file system takes it). A read checks the head, the zone's key and the sum of the data before a byte is used; a ResultWriter thread does the writes. Host only.
#pragma once
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "model/block_head.h"
#include "model/img_results.h"
#include "model/write_gate.h"

namespace model::resio {

namespace bh = ::model::blockhead;
namespace ir = ::model::imgres;

// a block-sized buffer on a 4 KiB boundary (what O_DIRECT needs)
struct Aligned {
  uint8_t* p = nullptr;
  Aligned() {
    void* q = nullptr;
    if (posix_memalign(&q, 4096, bh::kBlockBytes) != 0) q = nullptr;
    p = static_cast<uint8_t*>(q);
  }
  ~Aligned() { free(p); }
  Aligned(const Aligned&) = delete;
  Aligned& operator=(const Aligned&) = delete;
};

enum class Verdict { kOk, kRead, kHead, kPlace, kKey, kSum };
inline const char* name(Verdict v) {
  switch (v) {
    case Verdict::kOk: return "ok";
    case Verdict::kRead: return "unreadable";
    case Verdict::kHead: return "bad head";
    case Verdict::kPlace: return "another block's or another write's";
    case Verdict::kKey: return "another key";
    case Verdict::kSum: return "sum differs";
  }
  return "?";
}

class ResultIO {
 public:
  // The file at `path`, opened for reading and writing: with O_DIRECT if the file system takes it, otherwise without (a test's tmpfs)
  ResultIO(const std::string& path, uint32_t rank) : rank_(rank) {
    fd_ = ::open(path.c_str(), O_RDWR | O_DIRECT);
    if (fd_ >= 0) direct_ = true;
    else fd_ = ::open(path.c_str(), O_RDWR);
  }
  ~ResultIO() {
    if (fd_ >= 0) ::close(fd_);
  }
  ResultIO(const ResultIO&) = delete;
  ResultIO& operator=(const ResultIO&) = delete;
  bool ok() const { return fd_ >= 0; }
  bool direct() const { return direct_; }

  // Writes entry `k` under `save` and use number `used` into `blocks` (block numbers of the file, in order): `rows` is bytes_of(k.rows) bytes.
  // Returns false when a write fails. Every block is made whole (data, zone, zeros) in a buffer of its own, so nothing a buffer held before reaches the file.
  // `gate` (when given): each block is begun with it and ended with it; a gate that says no (the entry was dropped) stops the write there, and the result is false.
  bool write(const ir::Key& k, uint64_t save, uint64_t used, const std::vector<uint32_t>& blocks, const uint8_t* rows, uint64_t wall, WriteGate* gate = nullptr) {
    if (fd_ < 0 || blocks.size() != ir::blocks_for(k.rows)) return false;
    Aligned b;
    if (!b.p) return false;
    for (uint32_t i = 0; i < blocks.size(); ++i) {
      const uint32_t data = ir::data_in(k.rows, i);
      std::memset(b.p, 0, bh::kBlockBytes);
      std::memcpy(b.p, rows + (size_t)i * bh::kDataBytes, data);
      if (i == 0) ir::zone_pack(k, (uint32_t)blocks.size(), b.p + bh::kAfterStampOff);
      bh::BlockHead h = ir::head_for(k, save, used, rank_, blocks[i], i, (uint32_t)blocks.size(), data, ir::sum_data(b.p, data), wall);
      h.zone_len = i == 0 ? (uint32_t)ir::kZoneLen : 0;
      h.zone_sum = i == 0 ? bh::zone_sum_of(b.p + bh::kAfterStampOff, bh::kAfterStampBytes) : bh::empty_zone_sum();
      bh::head_pack(h, b.p + bh::kHeadOff);
      const size_t off = (size_t)blocks[i] * bh::kBlockBytes;
      if (gate && !gate->begin(off)) return false;
      const bool ok = full_write(b.p, off);
      if (gate) gate->end();
      if (!ok) return false;
    }
    return true;
  }

  // Reads the entry's rows into `out` (bytes_of(rows) bytes), checking every block. Returns kOk, or the first thing wrong (out is then not to be used).
  Verdict read(const ir::Entry& e, uint8_t* out) const {
    if (fd_ < 0) return Verdict::kRead;
    const uint32_t n = (uint32_t)e.blocks.size();
    if (n == 0 || n != ir::blocks_for(e.key.rows)) return Verdict::kHead;
    Aligned b;
    if (!b.p) return Verdict::kRead;
    bh::BlockHead first;
    for (uint32_t i = 0; i < n; ++i) {
      if (!full_read(b.p, (size_t)e.blocks[i] * bh::kBlockBytes)) return Verdict::kRead;
      bh::BlockHead h;
      if (bh::head_unpack(b.p + bh::kHeadOff, &h) != bh::Reading::kOk) return Verdict::kHead;
      const uint32_t data = ir::data_in(e.key.rows, i);
      if (h.block != e.blocks[i] || h.save != e.save || h.rank != rank_ || h.list != ir::kList || h.index != i || h.count != n || h.written != e.key.rows ||
          h.data != data || h.kind != (i == 0 ? bh::kImage : bh::kContinuation))
        return Verdict::kPlace;
      if (i == 0) {
        first = h;
        ir::Key k;
        uint32_t nb = 0;
        if (!bh::zone_ok(b.p + bh::kAfterStampOff, h) || h.zone_len != ir::kZoneLen) return Verdict::kHead;
        if (!ir::zone_unpack(b.p + bh::kAfterStampOff, h.zone_len, &k, &nb) || !(k == e.key) || nb != n) return Verdict::kKey;
      } else if (!ir::continues(first, h, i, e.blocks[i]) || h.zone_len != 0) {
        return Verdict::kPlace;
      }
      if (ir::sum_data(b.p, data) != h.wsum) return Verdict::kSum;
      std::memcpy(out + (size_t)i * bh::kDataBytes, b.p, data);
    }
    return Verdict::kOk;
  }

 private:
  bool full_write(const uint8_t* p, size_t off) const {
    size_t done = 0;
    while (done < bh::kBlockBytes) {
      const ssize_t w = ::pwrite(fd_, p + done, bh::kBlockBytes - done, (off_t)(off + done));
      if (w <= 0) return false;
      done += (size_t)w;
    }
    return true;
  }
  bool full_read(uint8_t* p, size_t off) const {
    size_t done = 0;
    while (done < bh::kBlockBytes) {
      const ssize_t r = ::pread(fd_, p + done, bh::kBlockBytes - done, (off_t)(off + done));
      if (r <= 0) return false;
      done += (size_t)r;
    }
    return true;
  }
  int fd_ = -1;
  bool direct_ = false;
  uint32_t rank_ = 0;
};

// The writes are made by one thread: an entry's rows are handed over (copied out of the GPU by the caller) and written in the order they came. Staging is the
// rows the writes hold: past `max_bytes` a write is refused (that image is not stored); nothing is kept aside, and a buffer lives from submit to its write.
class ResultWriter {
 public:
  // `on_written(bytes)`: called on the writer's thread, outside its lock, after an entry's blocks are written (the sync thread counts them). `gate`: shared with the spill
  // thread (write_gate.h); a writer made without one has its own.
  ResultWriter(ResultIO* io, size_t max_bytes, std::function<void(size_t)> on_written = nullptr, std::shared_ptr<WriteGate> gate = nullptr)
      : io_(io), max_(max_bytes), on_written_(std::move(on_written)), gate_(gate ? std::move(gate) : std::make_shared<WriteGate>()), th_([this] { run(); }) {}
  ~ResultWriter() {
    {
      std::lock_guard<std::mutex> l(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    th_.join();
  }
  ResultWriter(const ResultWriter&) = delete;
  ResultWriter& operator=(const ResultWriter&) = delete;

  // `rows` (n bytes) stay valid until `done`; `ready` runs first on the writer's thread (an event waited for). Returns false when over max_bytes: none is called,
  // and the entry is not written (the caller marks it failed).
  bool submit(const ir::Key& k, uint64_t save, uint64_t used, std::vector<uint32_t> blocks, const uint8_t* rows, size_t n, std::function<void()> ready,
              std::function<void()> done) {
    std::lock_guard<std::mutex> l(mu_);
    if (queued_bytes_ + n > max_) {
      ++refused_;
      return false;
    }
    queued_bytes_ += n;
    pending_.insert(save);
    q_.push_back({k, save, used, std::move(blocks), rows, n, std::move(ready), std::move(done)});
    cv_.notify_all();
    return true;
  }
  // the same with rows the writer owns (for tests)
  bool submit(const ir::Key& k, uint64_t save, uint64_t used, std::vector<uint32_t> blocks, std::vector<uint8_t>&& rows) {
    auto own = std::make_shared<std::vector<uint8_t>>(std::move(rows));
    return submit(k, save, used, std::move(blocks), own->data(), own->size(), nullptr, [own] {});
  }
  // The write of `save` is not there on this rank (no buffer to copy the rows into, or the staging was full), so a load of it says no at its vote
  void mark_failed(uint64_t save) {
    std::lock_guard<std::mutex> l(mu_);
    failed_.insert(save);
  }
  // Waits until the write of `save` has ended (at once when none is queued); returns false when it failed
  bool wait(uint64_t save) {
    std::unique_lock<std::mutex> l(mu_);
    cv_.wait(l, [&] { return !pending_.count(save); });
    return !failed_.count(save);
  }
  bool pending(uint64_t save) {
    std::lock_guard<std::mutex> l(mu_);
    return pending_.count(save) != 0;
  }
  // The entry of `save` is dropped (its blocks are free again): a write still queued is taken out and its buffer given back, one that is running starts no further block,
  // and the outcome kept for it is forgotten. Never waits for the file: a block already on its way is the spill thread's to wait for (gate()).
  void cancel(uint64_t save) {
    std::function<void()> done;
    {
      std::lock_guard<std::mutex> l(mu_);
      for (auto it = q_.begin(); it != q_.end(); ++it)
        if (it->save == save) {
          queued_bytes_ -= it->n, ++cancelled_n_;
          done = std::move(it->done);
          q_.erase(it);
          pending_.erase(save);
          break;
        }
      gate_->cancel(save);
      failed_.erase(save);
    }
    if (done) done();
    cv_.notify_all();
  }
  const std::shared_ptr<WriteGate>& gate() const { return gate_; }
  struct Stats {
    uint64_t written = 0, failed = 0, refused = 0, bytes = 0, cancelled = 0;
  };
  Stats stats() {
    std::lock_guard<std::mutex> l(mu_);
    return {written_, failed_n_, refused_, bytes_, cancelled_n_};
  }

 private:
  struct Job {
    ir::Key k;
    uint64_t save, used;
    std::vector<uint32_t> blocks;
    const uint8_t* rows;
    size_t n;
    std::function<void()> ready, done;
  };
  void run() {
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return stop_ || !q_.empty(); });
        if (q_.empty()) return;
        j = std::move(q_.front());
        q_.pop_front();
        gate_->running(j.save);  // under the lock: a cancel sees the job either in the queue or running
      }
      if (j.ready) j.ready();
      const bool ok = io_->write(j.k, j.save, j.used, j.blocks, j.rows, (uint64_t)std::time(nullptr), gate_.get());
      const bool cancelled = gate_->finished();
      if (j.done) j.done();
      if (ok && !cancelled && on_written_) on_written_(j.blocks.size() * bh::kBlockBytes);
      {
        std::lock_guard<std::mutex> l(mu_);
        queued_bytes_ -= j.n;
        pending_.erase(j.save);
        if (cancelled) ++cancelled_n_;  // its entry is gone: nothing keeps its outcome
        else if (ok) ++written_, bytes_ += j.n;
        else ++failed_n_, failed_.insert(j.save);
      }
      cv_.notify_all();
    }
  }
  ResultIO* io_;
  size_t max_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> q_;
  std::set<uint64_t> pending_, failed_;
  size_t queued_bytes_ = 0;
  uint64_t written_ = 0, failed_n_ = 0, refused_ = 0, bytes_ = 0, cancelled_n_ = 0;
  bool stop_ = false;
  std::function<void(size_t)> on_written_;
  std::shared_ptr<WriteGate> gate_;
  std::thread th_;  // last: it starts when everything above is made
};

}  // namespace model::resio
