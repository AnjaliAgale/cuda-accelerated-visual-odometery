// Brute-force Hamming matcher: one thread per query descriptor, train descriptors streamed
// through shared memory in tiles of 128. Uses __popc on 32-bit XOR words.
// Same admissibility test and tie-breaking (lowest train index) as the CPU matcher.
#include <cstring>
#include <memory>
#include <vector>

#include "cuda_common.cuh"
#include "vo/backend.hpp"

namespace vo::cuda {
namespace {

constexpr int kTile = 128;

__global__ void nnKernel(const uint4* __restrict__ qd, const float2* __restrict__ qp, const int* __restrict__ qo,
                         int nq, const uint4* __restrict__ td, const float2* __restrict__ tp,
                         const int* __restrict__ to, int nt, MatchConstraint c, bool reversed,
                         int3* __restrict__ out) {
  __shared__ uint4 sd[kTile * 2];
  __shared__ float2 sp[kTile];
  __shared__ int so[kTile];
  const int qi = blockIdx.x * kTile + threadIdx.x;
  const bool active = qi < nq;
  uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
  float2 pq = make_float2(0.f, 0.f);
  int oq = 0;
  if (active) { a0 = qd[2 * qi]; a1 = qd[2 * qi + 1]; pq = qp[qi]; oq = qo[qi]; }
  int best = 1 << 20, second = 1 << 20, bestIdx = -1;

  for (int base = 0; base < nt; base += kTile) {
    const int j = base + threadIdx.x;
    if (j < nt) {
      sd[2 * threadIdx.x] = td[2 * j];
      sd[2 * threadIdx.x + 1] = td[2 * j + 1];
      sp[threadIdx.x] = tp[j];
      so[threadIdx.x] = to[j];
    }
    __syncthreads();
    const int m = min(kTile, nt - base);
    if (active) {
      for (int jj = 0; jj < m; ++jj) {
        if (!admissible(c, reversed, pq.x, pq.y, oq, sp[jj].x, sp[jj].y, so[jj])) continue;
        const uint4 b0 = sd[2 * jj], b1 = sd[2 * jj + 1];
        const int d = __popc(a0.x ^ b0.x) + __popc(a0.y ^ b0.y) + __popc(a0.z ^ b0.z) + __popc(a0.w ^ b0.w) +
                      __popc(a1.x ^ b1.x) + __popc(a1.y ^ b1.y) + __popc(a1.z ^ b1.z) + __popc(a1.w ^ b1.w);
        if (d < best) { second = best; best = d; bestIdx = base + jj; }
        else if (d < second) { second = d; }
      }
    }
    __syncthreads();
  }
  if (active) out[qi] = make_int3(bestIdx, best, second);
}

class CudaMatcher final : public IMatcher {
 public:
  CudaMatcher() { VO_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
  ~CudaMatcher() override { cudaStreamDestroy(stream_); }
  const char* name() const override { return "cuda"; }

  void nn(const Features& q, const Features& t, const MatchConstraint& c, bool reversed,
          std::vector<NnResult>& out) override {
    const int nq = static_cast<int>(q.size()), nt = static_cast<int>(t.size());
    out.assign(nq, NnResult{});
    if (nq == 0) return;
    upload(q, qd_, qp_, qo_, hp_, ho_);
    if (nt > 0) upload(t, td_, tp_, to_, hp_, ho_);
    res_.ensure(nq);
    hRes_.ensure(nq);
    nnKernel<<<divUp(nq, kTile), kTile, 0, stream_>>>(qd_.get(), qp_.get(), qo_.get(), nq, td_.get(), tp_.get(),
                                                       to_.get(), nt, c, reversed, res_.get());
    VO_CUDA_LAUNCH_CHECK();
    VO_CUDA_CHECK(cudaMemcpyAsync(hRes_.get(), res_.get(), sizeof(int3) * nq, cudaMemcpyDeviceToHost, stream_));
    VO_CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (int i = 0; i < nq; ++i) {
      const int3 r = hRes_.get()[i];
      out[i].bestIdx = r.x;
      out[i].best = r.y;
      out[i].second = r.z;
    }
  }

 private:
  // Note: each call uploads both descriptor sets (~64 KB each). Keeping features resident on
  // the GPU between stages is the Tier-2 optimisation (see docs/DESIGN.md).
  void upload(const Features& f, DeviceBuffer<uint4>& d, DeviceBuffer<float2>& p, DeviceBuffer<int>& o,
              std::vector<float2>& hp, std::vector<int>& ho) {
    const int n = static_cast<int>(f.size());
    CV_Assert(f.desc.rows == n && f.desc.cols == kDescBytes && f.desc.isContinuous());
    d.ensure(static_cast<size_t>(n) * 2);
    p.ensure(n);
    o.ensure(n);
    hp.resize(n);
    ho.resize(n);
    for (int i = 0; i < n; ++i) {
      hp[i] = make_float2(f.kps[i].x, f.kps[i].y);
      ho[i] = f.kps[i].octave;
    }
    VO_CUDA_CHECK(cudaMemcpyAsync(d.get(), f.desc.data, static_cast<size_t>(n) * kDescBytes,
                                  cudaMemcpyHostToDevice, stream_));
    VO_CUDA_CHECK(cudaMemcpyAsync(p.get(), hp.data(), sizeof(float2) * n, cudaMemcpyHostToDevice, stream_));
    VO_CUDA_CHECK(cudaMemcpyAsync(o.get(), ho.data(), sizeof(int) * n, cudaMemcpyHostToDevice, stream_));
    // Pageable source buffers: wait before the host vectors are reused by the next upload.
    VO_CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  cudaStream_t stream_{};
  DeviceBuffer<uint4> qd_, td_;
  DeviceBuffer<float2> qp_, tp_;
  DeviceBuffer<int> qo_, to_;
  DeviceBuffer<int3> res_;
  PinnedBuffer<int3> hRes_;
  std::vector<float2> hp_;
  std::vector<int> ho_;
};

}  // namespace
}  // namespace vo::cuda

namespace vo {
std::unique_ptr<IMatcher> makeCudaMatcher() { return std::make_unique<cuda::CudaMatcher>(); }
}  // namespace vo
