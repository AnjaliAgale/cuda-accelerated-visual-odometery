// Parallel RANSAC hypothesis scoring: one block per hypothesis, threads stride over the
// correspondences, block reduction of the inlier count. Arithmetic uses explicit
// round-to-nearest intrinsics in the same order as vo::isInlierF, which stops the compiler
// fusing multiply-adds (FMA), so the counts are bit-identical to the CPU scorer.
#include <cstring>
#include <memory>
#include <vector>

#include "cuda_common.cuh"
#include "vo/backend.hpp"

namespace vo::cuda {
namespace {

constexpr int kThreads = 256;
static_assert(sizeof(Hypothesis) == 12 * sizeof(float), "Hypothesis must be 12 packed floats");

__global__ void scoreKernel(const float* __restrict__ H, const float* __restrict__ X, const float* __restrict__ Y,
                            const float* __restrict__ Z, const float* __restrict__ U, const float* __restrict__ V,
                            const float* __restrict__ T2, int n, Intrinsics K, int* __restrict__ counts) {
  __shared__ float h[12];
  __shared__ int warpSums[kThreads / 32];
  if (threadIdx.x < 12) h[threadIdx.x] = H[blockIdx.x * 12 + threadIdx.x];
  __syncthreads();
  int c = 0;
  for (int i = threadIdx.x; i < n; i += kThreads) {
    const float x = X[i], y = Y[i], z = Z[i];
    const float xc = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(h[0], x), __fmul_rn(h[1], y)), __fmul_rn(h[2], z)), h[9]);
    const float yc = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(h[3], x), __fmul_rn(h[4], y)), __fmul_rn(h[5], z)), h[10]);
    const float zc = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(h[6], x), __fmul_rn(h[7], y)), __fmul_rn(h[8], z)), h[11]);
    if (!(zc > 0.01f)) continue;
    const float iz = __fdiv_rn(1.0f, zc);
    const float du = __fsub_rn(__fadd_rn(__fmul_rn(__fmul_rn(K.fx, xc), iz), K.cx), U[i]);
    const float dv = __fsub_rn(__fadd_rn(__fmul_rn(__fmul_rn(K.fy, yc), iz), K.cy), V[i]);
    c += __fadd_rn(__fmul_rn(du, du), __fmul_rn(dv, dv)) < T2[i] ? 1 : 0;
  }
  for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xffffffffu, c, off);
  if ((threadIdx.x & 31) == 0) warpSums[threadIdx.x >> 5] = c;
  __syncthreads();
  if (threadIdx.x == 0) {
    int s = 0;
    for (int w = 0; w < kThreads / 32; ++w) s += warpSums[w];
    counts[blockIdx.x] = s;
  }
}

class CudaScorer final : public IHypothesisScorer {
 public:
  CudaScorer() { VO_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
  ~CudaScorer() override { cudaStreamDestroy(stream_); }
  const char* name() const override { return "cuda"; }

  void score(const std::vector<Hypothesis>& hyps, const std::vector<Correspondence>& corr, const Intrinsics& K,
             float thPx, std::vector<int>& counts) override {
    const int nh = static_cast<int>(hyps.size()), n = static_cast<int>(corr.size());
    counts.assign(nh, 0);
    if (nh == 0 || n == 0) return;
    // Structure-of-arrays staging (pinned) -> one contiguous upload.
    soa_.ensure(static_cast<size_t>(6) * n);
    float* s = soa_.get();
    const float th2 = thPx * thPx;
    for (int i = 0; i < n; ++i) {
      s[i] = static_cast<float>(corr[i].p3.x());
      s[n + i] = static_cast<float>(corr[i].p3.y());
      s[2 * n + i] = static_cast<float>(corr[i].p3.z());
      s[3 * n + i] = static_cast<float>(corr[i].uv.x());
      s[4 * n + i] = static_cast<float>(corr[i].uv.y());
      s[5 * n + i] = th2 * (corr[i].scale * corr[i].scale);
    }
    hH_.ensure(static_cast<size_t>(12) * nh);
    std::memcpy(hH_.get(), hyps.data(), sizeof(Hypothesis) * nh);
    dSoa_.ensure(static_cast<size_t>(6) * n);
    dH_.ensure(static_cast<size_t>(12) * nh);
    dCounts_.ensure(nh);
    hCounts_.ensure(nh);
    VO_CUDA_CHECK(cudaMemcpyAsync(dSoa_.get(), s, sizeof(float) * 6 * n, cudaMemcpyHostToDevice, stream_));
    VO_CUDA_CHECK(cudaMemcpyAsync(dH_.get(), hH_.get(), sizeof(float) * 12 * nh, cudaMemcpyHostToDevice, stream_));
    const float* d = dSoa_.get();
    scoreKernel<<<nh, kThreads, 0, stream_>>>(dH_.get(), d, d + n, d + 2 * n, d + 3 * n, d + 4 * n, d + 5 * n, n, K,
                                              dCounts_.get());
    VO_CUDA_LAUNCH_CHECK();
    VO_CUDA_CHECK(cudaMemcpyAsync(hCounts_.get(), dCounts_.get(), sizeof(int) * nh, cudaMemcpyDeviceToHost, stream_));
    VO_CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (int h = 0; h < nh; ++h) counts[h] = hCounts_.get()[h];
  }

 private:
  cudaStream_t stream_{};
  PinnedBuffer<float> soa_, hH_;
  PinnedBuffer<int> hCounts_;
  DeviceBuffer<float> dSoa_, dH_;
  DeviceBuffer<int> dCounts_;
};

}  // namespace
}  // namespace vo::cuda

namespace vo {
std::unique_ptr<IHypothesisScorer> makeCudaScorer() { return std::make_unique<cuda::CudaScorer>(); }
}  // namespace vo
