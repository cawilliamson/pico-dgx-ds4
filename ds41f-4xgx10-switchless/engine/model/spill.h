// The session store's disk tier (state.cu): one file per rank, preallocated, that evicted sessions'
// blocks are written to and read back from. Writes leave the model's stream through pinned staging: the
// copy to staging is queued on the stream (after whatever wrote the block before), and a writer thread
// writes it out once that copy is done, so a block can be handed out again at once. Reads run on the
// caller's thread, each into one of two pinned buffers and from there to the device on the stream.
// A new file's first block is its header (file_header.h), two copies written and synced before anything else. Offsets and sizes are multiples of 64 KiB (the store's grain), so the file is opened O_DIRECT and
// the page cache stays out of it. Each block's checksum, taken on the device before it goes out and
// after it comes back (state.cu), lives in pinned memory by its offset. The writer thread logs each
// flush's time on the stream (checksums, copies to staging) and in the file. A block that carries a header zone (a ZoneFill given with the
// write) gets all 14 pages of its zone made by the writer thread, in the staging slot, after the event that says the block's data and
// sums have landed there and before the write: nothing a slot held before reaches the file. A planned stop keeps the
// file for the next start (state.cu, "kept sessions"): its sessions' blocks stay where they are, and the
// next run opens it as it is.
#pragma once
#include "model/ev_pool.h"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "model/block_head.h"
#include "model/store_core.h"
#include "model/write_gate.h"

namespace model::detail {

class SpillFile {
 public:
  // <base>.spill of `bytes`, with `staging` bytes of pinned memory for writes in flight; its directory
  // made (mode 0700: kept sessions are conversations). An earlier run's file is removed first, unless
  // `reuse` means the file is opened as it is (checked before: state.cu kept_check). A new file starts with `header` in both copies of block 0, and the directory
  // entry is made durable. Dies when the directory or the file cannot be made.
  SpillFile(const std::string& base, size_t bytes, size_t staging, bool reuse, const fileheader::FileHeader& header);
  // Waits for the writes in flight, then removes the file (unless keep()).
  ~SpillFile();
  SpillFile(const SpillFile&) = delete;
  SpillFile& operator=(const SpillFile&) = delete;

  // `bytes` of device memory at src to the file at `off`, after the work queued on st so far. Waits
  // while staging is full. Returns the write's number (wait() for it).
  // `fill`: the block's zone (a block of kBlockBytes whose last kZoneBytes are made by the writer thread; the data's own five sums are in
  // the zone's first page at blockhead::kSumsInPage when fill->take_sums: the stream puts them there, in the source, behind the work that
  // made them).
  uint64_t write(const void* src, size_t bytes, size_t off, cudaStream_t st, std::shared_ptr<const blockhead::ZoneFill> fill = nullptr);
  // A staging slot for `bytes` of the file at `off`, to be filled by kernels the caller queues on st after this call and before the flush:
  // the block is made where it is written from, with no copy to staging. Returns the slot (pinned host memory mapped for the device) and
  // the write's number in *seq. Waits while staging is full, as write() does.
  // `fill` as for write(): the stream's work puts the sums at the slot's zone, at blockhead::kSumsInPage, with a copy queued on st.
  void* stage(size_t bytes, size_t off, cudaStream_t st, uint64_t* seq, std::shared_ptr<const blockhead::ZoneFill> fill = nullptr);
  // Whether staging takes `bytes` more now, so that a write of them does not wait (the image writer asks first and queues less).
  bool room(size_t bytes);
  // The stream the writes not yet flushed were queued on (nullptr: none pending). Two writers on two streams each flush before they
  // return; a flush that finds the other's writes pending, or a write after them, stops the engine (an event recorded on the wrong
  // stream would let the writer read staging before its copy had landed).
  cudaStream_t pending_stream() const { return pend_st_; }
  // Marks st before the work that precedes the next writes (their checksums), to time it apart.
  void begin(cudaStream_t st);
  // Hands the writes since the last flush to the writer (they wait for one event recorded on st now).
  void flush(cudaStream_t st);
  // Until write `seq` is in the file.
  void wait(uint64_t seq);
  // Every write so far in the file and on the disk (fdatasync): before a planned stop's index.
  void sync();
  // A thread of its own that makes what the writer has written durable, with an fdatasync every `ms` milliseconds when anything was written since the last (0 means none), or at once
  // when `bytes` (0 means no bound) have been written since. It holds no lock while it syncs, so the writer, the stream and every caller go on; a write that lands during a sync waits
  // for the next. It is stopped, with its last sync finished, before the file is closed.
  void start_sync(int ms, size_t bytes);
  // Counts bytes written to this file by another thread on a descriptor of its own (the stored image results'): they are counted in the sync thread's account as the writer's own are,
  // with the wake-up when the bound is reached. A call takes the lock for the counters only.
  void note_written(size_t bytes);
  // The gate shared with that thread (write_gate.h): the writer waits at it, before each write, until no result write is on its bytes. It must be set before the first write that matters.
  void set_gate(std::shared_ptr<WriteGate> gate);
  // What the syncs have done since the thread started, and how long the oldest write that is not yet synced has waited (0 means none waits)
  struct SyncStats {
    uint64_t syncs = 0, ns_sum = 0, ns_max = 0, bytes_sum = 0, bytes_max = 0;  // syncs made, their time (sum, longest), the bytes written before each (sum, most)
    uint64_t synced_seq = 0;                                                  // the last write that is on the disk
    double oldest_unsynced_s = 0;
  };
  SyncStats sync_stats();
  // a test hook, called by the sync thread, outside every lock, just before each fdatasync
  std::function<void()> sync_hook;
  // The file stays when this is destroyed: a planned stop kept sessions in it.
  void keep() { keep_ = true; }
  // Reads `n` blocks of `bytes` with up to kReadsInFlight reads in flight (n at most what the first read buffer holds), then calls `each(i, host)` for block i in order, on this
  // thread, with the block's bytes in pinned memory that stays valid until `each` of the last block returns. The copies `each` queues on `st` are waited for before the next read.
  static constexpr size_t kReadsInFlight = 4;
  void read_many(const size_t* offs, size_t n, size_t bytes, cudaStream_t st, const std::function<void(size_t, const uint8_t*)>& each);
  std::function<void()> read_hook;  // a test hook, called before each read of read_many
  // writes the file's header anew: copy A, synced, then copy B, synced (used when the image encoder's number is raised)
  void raise_header(const model::fileheader::FileHeader& h);
  // `bytes` of the file at `off` to device memory at dst, queued on st (the read itself is done when
  // this returns; its buffer is read again only after the copy).
  void read(void* dst, size_t bytes, size_t off, cudaStream_t st);

  // The checksum slot of the block at file offset `off`: as it went out, or as it came back.
  uint64_t* sum(size_t off, bool back) { return sums_ + (back ? slots_ : 0) + off / kPoolGrain; }

  // The file made `bytes` long (rounded down to the store's grain), its space reserved, the checksum slots of the new range added
  // and every old slot kept as it is. Waits for the writes in flight first, so the caller has flushed and has no read or
  // checksum queued on its stream (its slots are moved). False, with nothing changed, when the disk has no room for it; dies
  // for any other reason. A size at or below the file's is a no-op that returns true.
  bool grow(size_t bytes);

  // The file cut to `bytes` (rounded down to the store's grain): its space is the disk's again, the checksum slots below the new
  // end are kept as they are and those past it go. Waits for the writes in flight first; the caller has flushed, holds no
  // block at or past `bytes` and has no read or checksum queued on its stream (its slots are moved). A size at or above the
  // file's is a no-op that returns true; false, with nothing changed, if the file cannot be cut.
  bool shrink(size_t bytes);

  const std::string& path() const { return path_; }
  size_t size() const { return size_; }
  bool direct() const { return direct_; }

 private:
  struct Job {
    uint64_t seq;
    size_t at, off, n;  // staging offset, file offset, bytes
    cudaEvent_t ev;
    bool last;  // the last job waiting for ev (it destroys it, and logs the flush)
    std::shared_ptr<const blockhead::ZoneFill> fill;  // the block's zone, made by the writer thread (null: the block is written as it lies)
    cudaEvent_t pre = nullptr, start = nullptr;  // the last job's: begin() and the first copy
    size_t batch = 0;                            // the last job's: the flush's bytes
  };
  static constexpr size_t kMergeMax = 64u << 20;  // the most the writer puts into one write of adjacent blocks
  size_t slot(size_t n, size_t off, cudaStream_t st, std::shared_ptr<const blockhead::ZoneFill> fill);
  void writer();
  void syncer();

  std::string path_;
  int fd_ = -1;
  size_t size_ = 0;
  bool direct_ = true;
  std::atomic<bool> keep_{false};  // read by the sync thread at the stop
  uint8_t* stage_ = nullptr;  // pinned
  Pool stage_pool_;           // offsets into stage_ (base null)
  uint8_t* rbuf_[2] = {};     // pinned read buffers of kReadBuf
  // read_many's helpers: kReadsInFlight - 1 threads that take blocks of the current job with the caller
  struct ReadJob {
    const size_t* offs = nullptr;
    size_t n = 0, stride = 0, next = 0, done = 0;
    uint8_t* base = nullptr;
    uint64_t gen = 0;
  } rj_;
  std::vector<std::thread> readers_;
  std::mutex rmu_;
  std::condition_variable rcv_, rdone_;
  bool rstop_ = false;
  void take_reads();
  cudaEvent_t rev_[2] = {};   // their last copies
  int rnext_ = 0;
  uint64_t* sums_ = nullptr;  // pinned: 2 x slots_, out then back
  size_t slots_ = 0;
  cudaEvent_t pre_ = nullptr, start_ = nullptr;  // the pending flush's (the caller's thread only)
  EvPool evs_;  // pre_, start_ and the flushes' events, made at the start and reused (ev_pool.h: never made on a request's path)
  size_t batch_ = 0;
  std::vector<Job> pending_;  // written to staging, not yet flushed (the caller's thread only)
  cudaStream_t pend_st_ = nullptr;  // their stream
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> q_;  // flushed, not yet written
  uint64_t seq_ = 0, done_ = 0;
  bool stop_ = false;
  std::thread th_;
  // the sync thread (start_sync): the writes' bytes since the last sync began, when the first of them landed, and the totals
  std::thread sync_th_;
  std::condition_variable sync_cv_;
  int sync_ms_ = 0;
  size_t sync_bytes_ = 0, unsynced_bytes_ = 0;
  std::shared_ptr<WriteGate> gate_;  // under mu_
  uint64_t synced_ = 0;
  double first_unsynced_s_ = 0;
  SyncStats sync_stats_;
};

}  // namespace model::detail
