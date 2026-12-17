// The server's token-id histories beyond their cap (--ids-host-mib): which idle conversations' ids leave memory (host only: no engine state; tested by tests/drift_test.cpp).
// A conversation's ids are 4 bytes per position in rank 0's memory. When the sum passes the cap, the least recently used idle conversations whose ids are all in
// the disk tier's list-3 pieces (and that are wholly out of the store's memory) are freed; they are read back from the pieces, each zone checked, before a request
// uses the conversation.
#pragma once
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

namespace idsmem {

constexpr uint64_t kIdBytes = 4;

// An idle conversation whose ids are in memory: its handle, the clock of its last use, its positions.
struct Cand {
  int handle = 0;
  uint64_t used = 0;
  uint64_t positions = 0;
};

// The handles whose ids go out when the ids in memory (`in_memory_bytes`, all conversations') pass `cap_bytes`: the least
// recently used first (the lowest handle on a tie), until what is left is within the cap. Only the candidates' own bytes can
// leave; a sum that stays over the cap with every candidate out is a running request's, which the cap does not touch.
// `budget` limits the call: at most about this many bytes go out in one call (always at least one conversation), and at most `max_files` conversations, so a
// call at a request's end stays short (4 MiB of 8 KB histories would be 512 of them); the idle call has neither limit.
// `need` and `need_files` (end_need, end_files): before the budget and the count are counted, up to `need_files` conversations go
// out while fewer than `need` bytes have gone: that is what the request that just ended brought in. So one call frees at most
// `need_files` + `max_files` conversations.
inline std::vector<int> pick_out(std::vector<Cand> c, uint64_t in_memory_bytes, uint64_t cap_bytes, uint64_t budget = UINT64_MAX,
                                 int max_files = INT_MAX, uint64_t need = 0, int need_files = 0) {
  std::vector<int> out;
  std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) { return a.used != b.used ? a.used < b.used : a.handle < b.handle; });
  uint64_t for_need = 0, gone = 0;  // bytes out on the need's account, and on the budget's
  int n_need = 0, n = 0;            // files on each
  for (const Cand& x : c) {
    if (in_memory_bytes <= cap_bytes) break;
    if (x.positions == 0) continue;
    if (for_need < need && n_need < need_files) {
      ++n_need, for_need += x.positions * kIdBytes;
    } else {
      if ((n > 0 && gone >= budget) || n >= std::max(1, max_files)) break;
      ++n, gone += x.positions * kIdBytes;
    }
    out.push_back(x.handle);
    in_memory_bytes -= std::min(in_memory_bytes, x.positions * kIdBytes);
  }
  return out;
}

// When the cap is enforced: whenever the engine idles, and at every request's end, so that a server that never idles
// (steady traffic: a decoder always rotating) keeps its cap too.
inline bool trim_due(bool idle, bool request_ended) {
  return idle || request_ended;
}
// What one call at a request's end may free: about one conversation of the 1M window (4 MiB of ids), in at most 8 conversations. The idle
// call frees everything over the cap. One conversation larger than the budget (a 4M-window history, 16 MiB) still goes alone.
constexpr uint64_t kEndBudget = 4ull << 20;
constexpr int kEndFiles = 8;
// What a request's end sends out before its budget and its file count are counted (pick_out's `need` and `need_files`): as many
// bytes as the request may have brought into memory, the buffers of its conversation's ids and of its fork base's (read back from the pieces
// at its start), in at most one conversation for each of the two. The budget alone does not keep up with every
// request: a fork of a conversation that was in a file brings in two histories, and a budget of 4 MiB sends out only one of 4 MiB or more.
// So one end frees at most 2 + kEndFiles conversations, and about its request's own bytes plus the budget, whatever is over the cap; what
// it leaves over the cap is sent out by the next ends, kEndFiles conversations each, and by the idle call for the rest.
inline uint64_t end_need(uint64_t own_bytes, uint64_t base_bytes) {
  return own_bytes + base_bytes;
}
inline int end_files(uint64_t own_bytes, uint64_t base_bytes) { return (own_bytes != 0) + (base_bytes != 0); }

// The whole pages inside a history's buffer that is about to be freed go back to the system now (MADV_DONTNEED). Freeing alone returns
// them only when malloc took the buffer from mmap: glibc raises its mmap threshold to the size of the largest mapped block freed (up to
// 32 MiB), after which buffers of a few MiB come from an arena, where a free page stays the process's until malloc_trim (which runs only
// at a checkpoint, while idle). The first and last 64 bytes are left alone (malloc's chunk headers sit next to them and its free list
// pointers in them). Returns the bytes given back.
inline size_t drop_pages(void* p, size_t bytes) {
  const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
  if (!p || pg == 0 || bytes < 128 + 2 * pg) return 0;
  const uintptr_t a = ((uintptr_t)p + 64 + pg - 1) & ~(pg - 1);
  const uintptr_t b = ((uintptr_t)p + bytes - 64) & ~(pg - 1);
  if (b <= a) return 0;
  return madvise((void*)a, (size_t)(b - a), MADV_DONTNEED) == 0 ? (size_t)(b - a) : 0;
}
// A history's memory, as the ids line counts it: what its buffer holds from malloc (its capacity), not only the positions in use. A
// history grows by push_back, which doubles the buffer: a 749K-position history can hold a buffer of 1M positions.
inline uint64_t held_bytes(const std::vector<int32_t>& v) {
  return (uint64_t)v.capacity() * kIdBytes;
}
// Frees the history, returning its pages first (drop_pages).
inline void free_history(std::vector<int32_t>* v) {
  drop_pages(v->data(), v->capacity() * kIdBytes);
  std::vector<int32_t>().swap(*v);
}

}  // namespace idsmem
