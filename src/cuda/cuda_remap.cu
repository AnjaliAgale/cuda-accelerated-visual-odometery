// CUDA bilinear remap (stereo rectification / undistortion), bit-identical to vo::cpu::remapBilinear.
// One thread per output pixel. The maps are uploaded once (cuda::Remapper) and reused per frame,
// so a frame costs one H2D image copy, one kernel and one D2H copy.
//
// Learning notes:
//  - Reads from the source image are scattered (the map decides where), so they go through the
//    read-only data cache with __ldg. The two float maps are read perfectly coalesced.
//  - __float2int_rn rounds half to even, exactly like std::nearbyint on the host, and x*32 is
//    exact in float, so the fixed-point coordinates (and therefore the output) match bit for bit.
#include <cstdint>
#include <cstring>

#include "cuda_common.cuh"
#include "vo/cuda_api.hpp"
#include "vo/io/rectify.hpp"

namespace vo::cuda {
namespace {

__global__ void remapKernel(const uint8_t* __restrict__ src, int w, int h, const float* __restrict__ mapX,
                            const float* __restrict__ mapY, uint8_t* __restrict__ dst, int dw, int dh) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) return;
  const int i = y * dw + x;
  const int X = __float2int_rn(clampMapCoord(mapX[i]) * kRemapScale);
  const int Y = __float2int_rn(clampMapCoord(mapY[i]) * kRemapScale);
  // Same arithmetic as vo::remapBilinearPixel, written out so the scattered taps can use __ldg.
  const int x0 = X >> kRemapBits, y0 = Y >> kRemapBits;
  const int ax = X & (kRemapScale - 1), ay = Y & (kRemapScale - 1);
  int sum = 0;
#pragma unroll
  for (int dy = 0; dy < 2; ++dy) {
    const int yy = y0 + dy;
    const int wy = dy ? ay : kRemapScale - ay;
    if (yy < 0 || yy >= h || wy == 0) continue;
#pragma unroll
    for (int dx = 0; dx < 2; ++dx) {
      const int xx = x0 + dx;
      const int wx = dx ? ax : kRemapScale - ax;
      if (xx < 0 || xx >= w || wx == 0) continue;
      sum += wx * wy * static_cast<int>(__ldg(src + yy * w + xx));
    }
  }
  dst[i] = static_cast<uint8_t>((sum + (1 << (2 * kRemapBits - 1))) >> (2 * kRemapBits));
}

void launchRemap(const uint8_t* src, int w, int h, const float* mx, const float* my, uint8_t* dst, int dw, int dh,
                 cudaStream_t s) {
  const dim3 block(32, 8), grid(divUp(dw, 32), divUp(dh, 8));
  remapKernel<<<grid, block, 0, s>>>(src, w, h, mx, my, dst, dw, dh);
  VO_CUDA_LAUNCH_CHECK();
}

cv::Mat contiguousF(const cv::Mat& m) { return m.isContinuous() ? m : m.clone(); }

}  // namespace

struct Remapper::Impl {
  int dw = 0, dh = 0;
  DeviceBuffer<float> mx, my;
  DeviceBuffer<uint8_t> src, dst;
  PinnedBuffer<uint8_t> hIn, hOut;
  cudaStream_t stream{};
  EventTimer ev;
  Impl() { VO_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
  ~Impl() { cudaStreamDestroy(stream); }
};

Remapper::Remapper(const cv::Mat& mapXIn, const cv::Mat& mapYIn) : impl_(std::make_unique<Impl>()) {
  CV_Assert(mapXIn.type() == CV_32FC1 && mapYIn.type() == CV_32FC1 && mapXIn.size() == mapYIn.size());
  const cv::Mat mapX = contiguousF(mapXIn), mapY = contiguousF(mapYIn);
  impl_->dw = mapX.cols;
  impl_->dh = mapX.rows;
  const size_t n = mapX.total();
  impl_->mx.ensure(n);
  impl_->my.ensure(n);
  VO_CUDA_CHECK(cudaMemcpy(impl_->mx.get(), mapX.data, n * sizeof(float), cudaMemcpyHostToDevice));
  VO_CUDA_CHECK(cudaMemcpy(impl_->my.get(), mapY.data, n * sizeof(float), cudaMemcpyHostToDevice));
}

Remapper::~Remapper() = default;

void Remapper::apply(const cv::Mat& srcIn, cv::Mat& dst, float* kernelMs) {
  CV_Assert(srcIn.type() == CV_8UC1);
  Impl& I = *impl_;
  const size_t nIn = srcIn.total(), nOut = static_cast<size_t>(I.dw) * I.dh;
  I.src.ensure(nIn);
  I.dst.ensure(nOut);
  I.hIn.ensure(nIn);
  I.hOut.ensure(nOut);
  // Stage into pinned memory so the copy is a true async DMA transfer.
  for (int r = 0; r < srcIn.rows; ++r)
    std::memcpy(I.hIn.get() + static_cast<size_t>(r) * srcIn.cols, srcIn.ptr<uint8_t>(r), srcIn.cols);
  VO_CUDA_CHECK(cudaMemcpyAsync(I.src.get(), I.hIn.get(), nIn, cudaMemcpyHostToDevice, I.stream));
  I.ev.start(I.stream);
  launchRemap(I.src.get(), srcIn.cols, srcIn.rows, I.mx.get(), I.my.get(), I.dst.get(), I.dw, I.dh, I.stream);
  I.ev.stop(I.stream);
  VO_CUDA_CHECK(cudaMemcpyAsync(I.hOut.get(), I.dst.get(), nOut, cudaMemcpyDeviceToHost, I.stream));
  VO_CUDA_CHECK(cudaStreamSynchronize(I.stream));
  dst.create(I.dh, I.dw, CV_8UC1);
  std::memcpy(dst.data, I.hOut.get(), nOut);
  if (kernelMs) *kernelMs = I.ev.ms();
}

void remapBilinear(const cv::Mat& src, const cv::Mat& mapX, const cv::Mat& mapY, cv::Mat& dst) {
  Remapper r(mapX, mapY);
  r.apply(src, dst);
}

}  // namespace vo::cuda
