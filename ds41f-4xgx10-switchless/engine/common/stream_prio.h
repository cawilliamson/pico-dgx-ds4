// The engine's stream priorities. cudaDeviceGetStreamPriorityRange gives lo, the LEAST priority (the greatest number: the default, 0) and hi, the GREATEST (the
// smallest number); lower numbers win and a priority is a hint (no preemption of running work): "priority follows a convention where lower numbers represent higher priorities. '0'
// represents default priority" (CUDA Runtime API Reference, cudaStreamCreateWithPriority; Programming Guide 2.3.9.1 Stream Prioritization). The main stream used to be created with flags
// only (the default, 0 = lo) and the image encoder's streams at lo: equal, so the encoder queued beside decode's GEMVs, attention and all-reduces and delayed them by whole grids. The
// main stream is now one level above lo; the side streams (sa, sb, sr, sc: small kernels that go ahead of the main stream's queued CTAs) stay at hi. A graph captured from a stream
// takes its kernel nodes' priority from the stream ("priorities are only available on kernel nodes, and are copied from stream priority during stream capture"; with
// cudaGraphInstantiateFlagUseNodePriority the graph runs at the nodes' priorities: CUDA Runtime API Reference 13.5, Graph Management, cudaGraphInstantiate), so the step graphs follow `main`.
// No CUDA: server/tests/stream_prio_test.cpp holds it.
#pragma once

namespace streamprio {

struct Prios {
  int encoder;  // the image encoder's compute and gather streams
  int main;     // decode's main stream (the step graphs' main-stream nodes, eager kernels, the 40-block all-reduces)
  int side;     // the side streams
  bool above() const { return main < encoder; }  // decode's main stream is strictly above the encoder
};

// lo: the least priority, hi: the greatest: the range is [hi, lo], hi <= lo
inline Prios stream_prios(int lo, int hi) {
  Prios p;
  p.encoder = lo;
  p.side = hi;
  p.main = hi < lo ? lo - 1 : lo;  // one level above the encoder; with two levels it shares the side streams'; with one the encoder cannot yield
  return p;
}

}  // namespace streamprio
