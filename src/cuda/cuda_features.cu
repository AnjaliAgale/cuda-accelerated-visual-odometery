// CUDA feature front-end: pyramid (fused shared-memory blur + downsample), FAST-9 score,
// NMS + best-corner-per-cell selection (one warp per cell), orientation + rBRIEF (one warp
// per keypoint). Output is bit-identical to vo::cpu (except rare atan2 bin flips).
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "cuda_common.cuh"
#include "vo/backend.hpp"
#include "vo/cuda_api.hpp"
#include "vo/features/cpu_features.hpp"
#include "vo/features/shared.hpp"

namespace vo::cuda {
namespace {

constexpr int kMaxLevels = 8;
constexpr int kBlurTileW = 32, kBlurTileH = 8;

struct LevelInfo {
  int off[kMaxLevels];  // byte offset of each level in the packed image buffers
  int w[kMaxLevels];
  int h[kMaxLevels];
  int n;
};

struct DevKp {
  int lx, ly, octave, score, angleBin;
};

__device__ __forceinline__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// ---------------------------------------------------------------- blur / pyramid
// Fused separable blur: the (TILE_H+4) x (TILE_W+4) input tile with clamped halo is staged in
// shared memory, the horizontal pass writes (TILE_H+4) x TILE_W partial sums to shared memory,
// the vertical pass produces the output. If `next` is non-null, even pixels are also written
// to the next pyramid level (downsample by 2), saving a separate kernel and a global read.
__global__ void blurFusedKernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int w,
                                int h, uint8_t* __restrict__ next, int wn, int hn) {
  __shared__ int sIn[kBlurTileH + 4][kBlurTileW + 4];
  __shared__ int sH[kBlurTileH + 4][kBlurTileW];
  const int bx = blockIdx.x * kBlurTileW, by = blockIdx.y * kBlurTileH;
  const int tid = threadIdx.y * kBlurTileW + threadIdx.x;
  constexpr int nThreads = kBlurTileW * kBlurTileH;

  for (int i = tid; i < (kBlurTileH + 4) * (kBlurTileW + 4); i += nThreads) {
    const int r = i / (kBlurTileW + 4), c = i % (kBlurTileW + 4);
    const int gy = clampi(by - 2 + r, 0, h - 1), gx = clampi(bx - 2 + c, 0, w - 1);
    sIn[r][c] = __ldg(src + gy * w + gx);
  }
  __syncthreads();
  for (int i = tid; i < (kBlurTileH + 4) * kBlurTileW; i += nThreads) {
    const int r = i / kBlurTileW, c = i % kBlurTileW;
    sH[r][c] = sIn[r][c] + 4 * sIn[r][c + 1] + 6 * sIn[r][c + 2] + 4 * sIn[r][c + 3] + sIn[r][c + 4];
  }
  __syncthreads();
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int x = bx + tx, y = by + ty;
  if (x >= w || y >= h) return;
  const int v = sH[ty][tx] + 4 * sH[ty + 1][tx] + 6 * sH[ty + 2][tx] + 4 * sH[ty + 3][tx] + sH[ty + 4][tx];
  const uint8_t out = static_cast<uint8_t>((v + 128) >> 8);
  dst[y * w + x] = out;
  if (next && !(x & 1) && !(y & 1) && (x >> 1) < wn && (y >> 1) < hn) next[(y >> 1) * wn + (x >> 1)] = out;
}

// Naive two-pass version (for learning / comparison): every tap is a global (L1-cached) load.
__global__ void blurHKernel(const uint8_t* __restrict__ src, int* __restrict__ tmp, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const uint8_t* r = src + y * w;
  tmp[y * w + x] = r[clampi(x - 2, 0, w - 1)] + 4 * r[clampi(x - 1, 0, w - 1)] + 6 * r[x] +
                   4 * r[clampi(x + 1, 0, w - 1)] + r[clampi(x + 2, 0, w - 1)];
}
__global__ void blurVKernel(const int* __restrict__ tmp, uint8_t* __restrict__ dst, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const int v = tmp[clampi(y - 2, 0, h - 1) * w + x] + 4 * tmp[clampi(y - 1, 0, h - 1) * w + x] +
                6 * tmp[y * w + x] + 4 * tmp[clampi(y + 1, 0, h - 1) * w + x] +
                tmp[clampi(y + 2, 0, h - 1) * w + x];
  dst[y * w + x] = static_cast<uint8_t>((v + 128) >> 8);
}

// ---------------------------------------------------------------- FAST
__global__ void fastScoreKernel(const uint8_t* __restrict__ img, int* __restrict__ score, int w,
                                int h, int t, int border) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int s = 0;
  if (x >= border && x < w - border && y >= border && y < h - border) {
    int v[kFastCircle];
#pragma unroll
    for (int i = 0; i < kFastCircle; ++i) v[i] = __ldg(img + (y + fastDy(i)) * w + x + fastDx(i));
    s = fastScore(v, __ldg(img + y * w + x), t);
  }
  score[y * w + x] = s;
}

// One warp per cell: each lane tests ~cell^2/32 pixels for 3x3 NMS, the warp then reduces
// to the best survivor with the same deterministic ordering as the CPU (fastBeats).
__global__ void selectCellsKernel(const int* __restrict__ score, int w, int h, int cellSize, int cellsX,
                                  int cellsY, int octave, DevKp* __restrict__ kps, int* __restrict__ count,
                                  int capacity) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= cellsX * cellsY) return;
  const int cx = warp % cellsX, cy = warp / cellsX;
  int bestS = 0, bestIdx = -1;
  const int n = cellSize * cellSize;
  for (int p = lane; p < n; p += 32) {
    const int x = cx * cellSize + p % cellSize, y = cy * cellSize + p / cellSize;
    if (x >= w || y >= h) continue;
    const int idx = y * w + x;
    const int s = __ldg(score + idx);
    if (s == 0) continue;
    bool isMax = true;
    for (int dy = -1; dy <= 1 && isMax; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        if (!dx && !dy) continue;
        const int yy = y + dy, xx = x + dx;
        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
        const int sn = __ldg(score + yy * w + xx);
        if (sn && !fastBeats(s, idx, sn, yy * w + xx)) { isMax = false; break; }
      }
    if (isMax && (bestIdx < 0 || fastBeats(s, idx, bestS, bestIdx))) { bestS = s; bestIdx = idx; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const int os = __shfl_down_sync(0xffffffffu, bestS, off);
    const int oi = __shfl_down_sync(0xffffffffu, bestIdx, off);
    if (oi >= 0 && (bestIdx < 0 || fastBeats(os, oi, bestS, bestIdx))) { bestS = os; bestIdx = oi; }
  }
  if (lane == 0 && bestIdx >= 0) {
    const int slot = atomicAdd(count, 1);  // order is non-deterministic; host sorts canonically
    if (slot < capacity) kps[slot] = DevKp{bestIdx % w, bestIdx / w, octave, bestS, 0};
  }
}

// ---------------------------------------------------------------- ORB
// One warp per keypoint. Lane l (< 31) sums the intensity moments of patch row dv = l - 15,
// a warp-shuffle reduction gives m10/m01 to every lane, and lane j then computes descriptor
// byte j (8 rotated BRIEF tests): 32 lanes x 8 bits = 256 bits.
__global__ void orbKernel(const uint8_t* __restrict__ blurred, LevelInfo L, DevKp* __restrict__ kps,
                          const int* __restrict__ count, int capacity, const char4* __restrict__ pattern,
                          uint8_t* __restrict__ desc) {
  const int k = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int n = min(*count, capacity);
  if (k >= n) return;
  const DevKp kp = kps[k];
  const uint8_t* img = blurred + L.off[kp.octave];
  const int w = L.w[kp.octave];

  int m10 = 0, m01 = 0;
  if (lane < 2 * kOrbPatchRadius + 1) {
    const int dv = lane - kOrbPatchRadius;
    const int hw = orbRowHalfWidth(dv);
    const uint8_t* row = img + (kp.ly + dv) * w + kp.lx;
    for (int du = -hw; du <= hw; ++du) {
      const int I = __ldg(row + du);
      m10 += du * I;
      m01 += dv * I;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    m10 += __shfl_xor_sync(0xffffffffu, m10, off);
    m01 += __shfl_xor_sync(0xffffffffu, m01, off);
  }
  const int bin = angleBinFromMoments(m10, m01);
  const char4* pat = pattern + (bin * kBriefPairs + lane * 8);
  const uint8_t* c = img + kp.ly * w + kp.lx;
  uint8_t v = 0;
#pragma unroll
  for (int bit = 0; bit < 8; ++bit) {
    const char4 p = __ldg(pat + bit);
    const int a = __ldg(c + p.y * w + p.x);
    const int b = __ldg(c + p.w * w + p.z);
    v |= static_cast<uint8_t>((a < b) << bit);
  }
  desc[k * kDescBytes + lane] = v;
  if (lane == 0) kps[k].angleBin = bin;
}

LevelInfo makeLevels(int w, int h, int levels) {
  if (levels < 1 || levels > kMaxLevels) throw std::runtime_error("levels must be 1..8");
  LevelInfo L{};
  L.n = levels;
  int off = 0;
  for (int k = 0; k < levels; ++k) {
    L.w[k] = k ? L.w[k - 1] / 2 : w;
    L.h[k] = k ? L.h[k - 1] / 2 : h;
    L.off[k] = off;
    off += L.w[k] * L.h[k];
  }
  return L;
}
int totalPixels(const LevelInfo& L) { return L.off[L.n - 1] + L.w[L.n - 1] * L.h[L.n - 1]; }

void launchPyramid(const LevelInfo& L, uint8_t* dImg, uint8_t* dBlur, cudaStream_t s) {
  for (int k = 0; k < L.n; ++k) {
    const dim3 block(kBlurTileW, kBlurTileH), grid(divUp(L.w[k], kBlurTileW), divUp(L.h[k], kBlurTileH));
    uint8_t* next = k + 1 < L.n ? dImg + L.off[k + 1] : nullptr;
    blurFusedKernel<<<grid, block, 0, s>>>(dImg + L.off[k], dBlur + L.off[k], L.w[k], L.h[k], next,
                                           k + 1 < L.n ? L.w[k + 1] : 0, k + 1 < L.n ? L.h[k + 1] : 0);
    VO_CUDA_LAUNCH_CHECK();
  }
}

void launchFast(const uint8_t* img, int* score, int w, int h, int t, int border, cudaStream_t s) {
  const dim3 block(32, 8), grid(divUp(w, 32), divUp(h, 8));
  fastScoreKernel<<<grid, block, 0, s>>>(img, score, w, h, t, std::max(border, 3));
  VO_CUDA_LAUNCH_CHECK();
}

// ---------------------------------------------------------------- extractor
class CudaExtractor final : public IFeatureExtractor {
 public:
  explicit CudaExtractor(const FeatureParams& p) : p_(p) {
    VO_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    const OrbTables& T = orbTables();
    pattern_.ensure(T.rotated.size() / 4);
    VO_CUDA_CHECK(cudaMemcpy(pattern_.get(), T.rotated.data(), T.rotated.size(), cudaMemcpyHostToDevice));
  }
  ~CudaExtractor() override { cudaStreamDestroy(stream_); }
  const char* name() const override { return "cuda"; }

  void extract(const cv::Mat& img, Features& out, StageTimer* timer) override {
    CV_Assert(img.type() == CV_8UC1);
    configure(img.cols, img.rows);
    // Stage the image in pinned memory so the H2D copy is a true async DMA.
    for (int y = 0; y < img.rows; ++y) std::memcpy(hIn_.get() + y * img.cols, img.ptr(y), img.cols);

    evH2D_.start(stream_);
    VO_CUDA_CHECK(cudaMemcpyAsync(dImg_.get(), hIn_.get(), static_cast<size_t>(img.cols) * img.rows,
                                  cudaMemcpyHostToDevice, stream_));
    evH2D_.stop(stream_);

    evPyr_.start(stream_);
    launchPyramid(L_, dImg_.get(), dBlur_.get(), stream_);
    evPyr_.stop(stream_);

    evFast_.start(stream_);
    VO_CUDA_CHECK(cudaMemsetAsync(dCount_.get(), 0, sizeof(int), stream_));
    for (int k = 0; k < L_.n; ++k) {
      launchFast(dImg_.get() + L_.off[k], dScore_.get(), L_.w[k], L_.h[k], p_.fastThreshold, p_.border,
                 stream_);
      const int cx = divUp(L_.w[k], p_.cellSize), cy = divUp(L_.h[k], p_.cellSize);
      const int threads = 128, blocks = divUp(cx * cy * 32, threads);
      selectCellsKernel<<<blocks, threads, 0, stream_>>>(dScore_.get(), L_.w[k], L_.h[k], p_.cellSize, cx,
                                                         cy, k, dKps_.get(), dCount_.get(), capacity_);
      VO_CUDA_LAUNCH_CHECK();
    }
    evFast_.stop(stream_);

    evOrb_.start(stream_);
    {
      const int threads = 128, blocks = divUp(capacity_ * 32, threads);
      orbKernel<<<blocks, threads, 0, stream_>>>(dBlur_.get(), L_, dKps_.get(), dCount_.get(), capacity_,
                                                 pattern_.get(), dDesc_.get());
      VO_CUDA_LAUNCH_CHECK();
    }
    evOrb_.stop(stream_);

    // One download of a fixed, small upper bound (count + kps + descriptors): a single sync.
    evD2H_.start(stream_);
    VO_CUDA_CHECK(cudaMemcpyAsync(hCount_.get(), dCount_.get(), sizeof(int), cudaMemcpyDeviceToHost, stream_));
    VO_CUDA_CHECK(cudaMemcpyAsync(hKps_.get(), dKps_.get(), sizeof(DevKp) * capacity_, cudaMemcpyDeviceToHost,
                                  stream_));
    VO_CUDA_CHECK(cudaMemcpyAsync(hDesc_.get(), dDesc_.get(), static_cast<size_t>(kDescBytes) * capacity_,
                                  cudaMemcpyDeviceToHost, stream_));
    evD2H_.stop(stream_);
    VO_CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (timer) {
      timer->add("h2d", evH2D_.ms());
      timer->add("pyramid", evPyr_.ms());
      timer->add("fast", evFast_.ms());
      timer->add("orb", evOrb_.ms());
      timer->add("d2h", evD2H_.ms());
    }

    ScopedTimer ts(timer, "host_sort");
    const int n = std::min(*hCount_.get(), capacity_);
    std::vector<Keypoint> cand(n);
    for (int i = 0; i < n; ++i) {
      const DevKp& d = hKps_.get()[i];
      Keypoint& k = cand[i];
      k.lx = d.lx; k.ly = d.ly; k.octave = d.octave; k.score = d.score; k.angleBin = d.angleBin;
      k.x = static_cast<float>(d.lx << d.octave);
      k.y = static_cast<float>(d.ly << d.octave);
      k.angle = d.angleBin * (360.0f / kAngleBins);
    }
    const std::vector<int> order = cpu::canonicalOrder(cand);
    const int keep = p_.maxFeatures > 0 ? std::min(n, p_.maxFeatures) : n;
    out.kps.resize(keep);
    out.desc.create(keep, kDescBytes, CV_8U);
    for (int i = 0; i < keep; ++i) {
      out.kps[i] = cand[order[i]];
      std::memcpy(out.desc.ptr(i), hDesc_.get() + static_cast<size_t>(order[i]) * kDescBytes, kDescBytes);
    }
  }

 private:
  void configure(int w, int h) {
    if (w == w_ && h == h_) return;
    w_ = w; h_ = h;
    L_ = makeLevels(w, h, p_.levels);
    const int total = totalPixels(L_);
    dImg_.ensure(total);
    dBlur_.ensure(total);
    dScore_.ensure(static_cast<size_t>(w) * h);
    capacity_ = 0;
    for (int k = 0; k < L_.n; ++k) capacity_ += divUp(L_.w[k], p_.cellSize) * divUp(L_.h[k], p_.cellSize);
    dKps_.ensure(capacity_);
    dDesc_.ensure(static_cast<size_t>(capacity_) * kDescBytes);
    dCount_.ensure(1);
    hIn_.ensure(static_cast<size_t>(w) * h);
    hKps_.ensure(capacity_);
    hDesc_.ensure(static_cast<size_t>(capacity_) * kDescBytes);
    hCount_.ensure(1);
  }

  FeatureParams p_;
  cudaStream_t stream_{};
  int w_ = 0, h_ = 0, capacity_ = 0;
  LevelInfo L_{};
  DeviceBuffer<uint8_t> dImg_, dBlur_, dDesc_;
  DeviceBuffer<int> dScore_, dCount_;
  DeviceBuffer<DevKp> dKps_;
  DeviceBuffer<char4> pattern_;
  PinnedBuffer<uint8_t> hIn_, hDesc_;
  PinnedBuffer<DevKp> hKps_;
  PinnedBuffer<int> hCount_;
  EventTimer evH2D_, evPyr_, evFast_, evOrb_, evD2H_;
};

cv::Mat download(const uint8_t* d, int w, int h) {
  cv::Mat m(h, w, CV_8UC1);
  VO_CUDA_CHECK(cudaMemcpy(m.data, d, static_cast<size_t>(w) * h, cudaMemcpyDeviceToHost));
  return m;
}

cv::Mat contiguous(const cv::Mat& m) { return m.isContinuous() ? m : m.clone(); }

}  // namespace

// ---------------------------------------------------------------- test wrappers
void blur5(const cv::Mat& srcIn, cv::Mat& dst, bool naive) {
  const cv::Mat src = contiguous(srcIn);
  const int w = src.cols, h = src.rows;
  DeviceBuffer<uint8_t> dSrc, dDst;
  dSrc.ensure(static_cast<size_t>(w) * h);
  dDst.ensure(static_cast<size_t>(w) * h);
  VO_CUDA_CHECK(cudaMemcpy(dSrc.get(), src.data, static_cast<size_t>(w) * h, cudaMemcpyHostToDevice));
  if (naive) {
    DeviceBuffer<int> tmp;
    tmp.ensure(static_cast<size_t>(w) * h);
    const dim3 block(32, 8), grid(divUp(w, 32), divUp(h, 8));
    blurHKernel<<<grid, block>>>(dSrc.get(), tmp.get(), w, h);
    VO_CUDA_LAUNCH_CHECK();
    blurVKernel<<<grid, block>>>(tmp.get(), dDst.get(), w, h);
    VO_CUDA_LAUNCH_CHECK();
  } else {
    const dim3 block(kBlurTileW, kBlurTileH), grid(divUp(w, kBlurTileW), divUp(h, kBlurTileH));
    blurFusedKernel<<<grid, block>>>(dSrc.get(), dDst.get(), w, h, nullptr, 0, 0);
    VO_CUDA_LAUNCH_CHECK();
  }
  VO_CUDA_CHECK(cudaDeviceSynchronize());
  dst = download(dDst.get(), w, h);
}

void buildPyramid(const cv::Mat& imgIn, int levels, std::vector<cv::Mat>& level,
                  std::vector<cv::Mat>& blurred) {
  const cv::Mat img = contiguous(imgIn);
  const LevelInfo L = makeLevels(img.cols, img.rows, levels);
  DeviceBuffer<uint8_t> dImg, dBlur;
  dImg.ensure(totalPixels(L));
  dBlur.ensure(totalPixels(L));
  VO_CUDA_CHECK(cudaMemcpy(dImg.get(), img.data, img.total(), cudaMemcpyHostToDevice));
  launchPyramid(L, dImg.get(), dBlur.get(), 0);
  VO_CUDA_CHECK(cudaDeviceSynchronize());
  level.resize(levels);
  blurred.resize(levels);
  for (int k = 0; k < levels; ++k) {
    level[k] = download(dImg.get() + L.off[k], L.w[k], L.h[k]);
    blurred[k] = download(dBlur.get() + L.off[k], L.w[k], L.h[k]);
  }
}

void fastScoreMap(const cv::Mat& imgIn, int threshold, int border, cv::Mat& score) {
  const cv::Mat img = contiguous(imgIn);
  const int w = img.cols, h = img.rows;
  DeviceBuffer<uint8_t> dImg;
  DeviceBuffer<int> dScore;
  dImg.ensure(img.total());
  dScore.ensure(img.total());
  VO_CUDA_CHECK(cudaMemcpy(dImg.get(), img.data, img.total(), cudaMemcpyHostToDevice));
  launchFast(dImg.get(), dScore.get(), w, h, threshold, border, 0);
  VO_CUDA_CHECK(cudaDeviceSynchronize());
  score.create(h, w, CV_32S);
  VO_CUDA_CHECK(cudaMemcpy(score.data, dScore.get(), img.total() * sizeof(int), cudaMemcpyDeviceToHost));
}

}  // namespace vo::cuda

namespace vo {
std::unique_ptr<IFeatureExtractor> makeCudaExtractor(const FeatureParams& p) {
  return std::make_unique<cuda::CudaExtractor>(p);
}
}  // namespace vo
