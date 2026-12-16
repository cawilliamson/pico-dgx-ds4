// The engine's stream priorities (cudaDeviceGetStreamPriorityRange: lo is the least priority, hi the
// greatest; lower numbers win). The image encoder's streams are at lo and decode's main stream one level
// above it, so decode's waiting blocks go first; the side streams stay at hi. Step graphs captured from a
// stream follow its priority. The store's image stream (sg) is at the main stream's level, since the engine
// thread waits for it with the decoders stopped. No stream is made with flags only
// (server/tests/wiring_test.cpp). No CUDA: server/tests/stream_prio_test.cpp holds it.
#pragma once

namespace streamprio {

struct Prios {
  int encoder;
  int main;
  int imager;
  int side;
  bool above() const { return main < encoder; }
  // with two levels (or one) the main stream takes the side streams' greater level; the start line says it
  bool side_shares_main() const { return side == main; }
};

// lo: the least priority, hi: the greatest: the range is [hi, lo], hi <= lo
inline Prios stream_prios(int lo, int hi) {
  Prios p;
  p.encoder = lo;
  p.side = hi;
  p.main = hi < lo ? lo - 1 : lo;  // one level above the encoder
  p.imager = p.main;               // never below the main stream
  return p;
}

}  // namespace streamprio
