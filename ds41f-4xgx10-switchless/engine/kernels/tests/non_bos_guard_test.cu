// GPU test for DSGB10_NON_BOS_GUARD router bias selection (ported from MiaAI-Lab commit 4dc2569,
// based on sgl-project/sglang#58929 by @yudian0504): rows with pos == 0 use the unmasked bias_bos,
// rows with pos > 0 use the masked non-BOS bias, and bias_bos == nullptr preserves default selection.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {

constexpr int kE = 384;
constexpr int kTopK = 6;
constexpr int kBosSink = 355;  // L15 BOS-sink expert

void check_row(const char* tag, const int* got, int row, bool expect_sink) {
  bool found = false;
  for (int k = 0; k < kTopK; ++k)
    if (got[row * kTopK + k] == kBosSink) found = true;
  if (found != expect_sink) {
    std::fprintf(stderr, "FAIL %s row %d: expect_sink=%d got=[%d,%d,%d,%d,%d,%d]\n", tag, row, (int)expect_sink,
                 got[row * kTopK + 0], got[row * kTopK + 1], got[row * kTopK + 2], got[row * kTopK + 3],
                 got[row * kTopK + 4], got[row * kTopK + 5]);
    std::exit(1);
  }
}

}  // namespace

int main() {
  dsk::oea_init();
  const int M = 8;
  std::vector<float> logits((size_t)M * kE, 0.0f);
  for (int r = 0; r < M; ++r) {
    for (int e = 0; e < kE; ++e) logits[(size_t)r * kE + e] = -5.0f + 0.01f * (float)(e % 16);
    logits[(size_t)r * kE + kBosSink] = 10.0f;  // dominant unless masked
  }
  std::vector<float> bias_bos(kE, 0.0f);
  std::vector<float> bias_masked(kE, 0.0f);
  bias_masked[kBosSink] = -10000.0f;
  std::vector<int32_t> pos = {0, 1, 2, 0, 5, 6, 7, 8};

  float *d_logits = nullptr, *d_bias_bos = nullptr, *d_bias_masked = nullptr, *d_wts = nullptr;
  int *d_idx = nullptr;
  int32_t* d_pos = nullptr;
  CUDA_CHECK(cudaMalloc(&d_logits, logits.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_bias_bos, kE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_bias_masked, kE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_idx, (size_t)M * kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_wts, (size_t)M * kTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_pos, (size_t)M * sizeof(int32_t)));
  CUDA_CHECK(cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bias_bos, bias_bos.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bias_masked, bias_masked.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice));

  std::vector<int> h_idx((size_t)M * kTopK);
  auto verify = [&](const char* tag, bool guarded) {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_idx.data(), d_idx, h_idx.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (int r = 0; r < M; ++r) check_row(tag, h_idx.data(), r, guarded ? (pos[r] == 0) : true);
  };

  // 1. router_topk: guarded vs unguarded
  dsk::router_topk(d_logits, d_bias_masked, M, kE, d_idx, d_wts, 1.5f, nullptr, d_bias_bos, d_pos);
  verify("router_topk_guarded", true);
  dsk::router_topk(d_logits, d_bias_bos, M, kE, d_idx, d_wts, 1.5f, nullptr);
  verify("router_topk_unguarded", false);

  // 2. router_topk_oea (wide & narrow) with OEA off
  dsk::router_topk_oea(d_logits, d_bias_masked, M, kE, d_idx, d_wts, 1.5f, nullptr, nullptr, nullptr, false,
                       d_bias_bos, d_pos);
  verify("router_topk_oea_wide_off", true);
  dsk::router_topk_oea(d_logits, d_bias_masked, M, kE, d_idx, d_wts, 1.5f, nullptr, nullptr, nullptr, true,
                       d_bias_bos, d_pos);
  verify("router_topk_oea_narrow_off", true);

  // 3. router_topk_oea with OEA on (multi-session path)
  dsk::oea_set(true);
  dsk::router_topk_oea(d_logits, d_bias_masked, M, kE, d_idx, d_wts, 1.5f, nullptr, nullptr, nullptr, false,
                       d_bias_bos, d_pos);
  verify("router_topk_oea_wide_on", true);

  std::printf("PASS non_bos_guard_test (5 cases)\n");
  return 0;
}
