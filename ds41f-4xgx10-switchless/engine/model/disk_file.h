// The disk tier's file as the start reads it and the writer makes it, without a GPU: the file header's two copies and the scan of every block's
// head (file_header.h, head_scan.h). Host only; the offsets are the file's.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "model/file_header.h"
#include "model/head_scan.h"

namespace model::diskfile {

// The header of the file at `path`: both copies read (O_DIRECT where the file system takes it), the good one with the higher generation chosen,
// and the file's sizes compared with this build's. Not ok, with the reason, when the file cannot be read, has no good copy, or was written with other sizes.
fileheader::FileRead read_header(const std::string& path);

// Both copies written to the open file `fd`: copy A, fdatasync, copy B, fdatasync. `h.generation` goes in both. Returns false, with the reason, on an error.
bool write_header(int fd, const fileheader::FileHeader& h, std::string* why);

// Reads page 1 of every block of the file at `path` after block 0 (`file_bytes` / the block size of them), `in_flight` reads at a time. A head counts when
// it is valid and says it is the block it was read at (a block copied elsewhere is no head). A read that fails is tried once more (through the page
// cache, which a drive's own retry may answer where the direct read did not); one that fails twice is counted in out->failed, and its block holds no
// head; the largest save number or handle may be in it. Returns false, with the reason, when the file cannot be opened.
// `fault` (a test's) is called before each read, with the block and the attempt (0, 1); returning false makes that read fail.
using ReadFault = std::function<bool(size_t block, int attempt)>;
bool scan(const std::string& path, size_t file_bytes, int in_flight, blockhead::ScanResult* out, std::string* why, const ReadFault& fault = nullptr);

// Pages 3 to 14 (blockhead::kAfterStampBytes bytes: a list piece's ids, a marker's record) of each of `blocks` of the file at `path`, read together on one descriptor with `in_flight` reads
// at a time; ok[i] is 0 for an unreadable block. Returns false, with the reason, when the file cannot be opened. The caller checks the pages against the block's head (blockhead::zone_ok).
bool read_zones(const std::string& path, const std::vector<size_t>& blocks, int in_flight, std::vector<std::vector<uint8_t>>* out, std::vector<uint8_t>* ok, std::string* why);

}  // namespace model::diskfile
