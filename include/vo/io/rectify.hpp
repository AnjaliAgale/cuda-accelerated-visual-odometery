#pragma once
// Stereo rectification / undistortion by remapping: dst(x,y) = src(mapX(x,y), mapY(x,y)).
// KITTI is already rectified (identity). EuRoC images are raw and distorted, so they go through
// this stage. Three backends:
//   opencv : cv::remap(INTER_LINEAR, BORDER_CONSTANT)          (reference A)
//   cpu    : own fixed-point bilinear remap                     (oracle for the kernel)
//   cuda   : own kernel, bit-identical to the cpu version       (src/cuda/cuda_remap.cu)
#include <cmath>
#include <cstdint>
#include <memory>

#include <opencv2/core.hpp>

#include "vo/core/config.hpp"
#include "vo/features/shared.hpp"  // VO_HD

namespace vo {

constexpr int kRemapBits = 5;               // 1/32 px sub-pixel precision (as OpenCV's INTER_BITS)
constexpr int kRemapScale = 1 << kRemapBits;

// One output pixel. Integer-exact once the fixed-point coordinates are known:
//   X = round_half_even(mx * 32)  (exact: multiplying by a power of two never rounds)
//   x0 = X >> 5 (floor), ax = X & 31, weights (32-ax)(32-ay) ... sum to 1024,
//   taps outside the image read 0 (BORDER_CONSTANT), result = (sum + 512) >> 10.
VO_HD uint8_t remapBilinearPixel(const uint8_t* src, int w, int h, int X, int Y) {
  const int x0 = X >> kRemapBits, y0 = Y >> kRemapBits;
  const int ax = X & (kRemapScale - 1), ay = Y & (kRemapScale - 1);
  int sum = 0;
  for (int dy = 0; dy < 2; ++dy) {
    const int y = y0 + dy;
    const int wy = dy ? ay : kRemapScale - ay;
    if (y < 0 || y >= h || wy == 0) continue;
    for (int dx = 0; dx < 2; ++dx) {
      const int x = x0 + dx;
      const int wx = dx ? ax : kRemapScale - ax;
      if (x < 0 || x >= w || wx == 0) continue;
      sum += wx * wy * static_cast<int>(src[y * w + x]);
    }
  }
  return static_cast<uint8_t>((sum + (1 << (2 * kRemapBits - 1))) >> (2 * kRemapBits));
}

// Maps far outside the image (e.g. NaN or huge values) are clamped so the integer conversion
// is well defined; such pixels read only zeros.
VO_HD float clampMapCoord(float v) {
  if (!(v > -64.f)) return -64.f;  // also catches NaN
  return v < 65536.f ? v : 65536.f;
}

namespace cpu {
// Own fixed-point bilinear remap. src CV_8UC1; mapX/mapY CV_32FC1 of the output size.
void remapBilinear(const cv::Mat& src, const cv::Mat& mapX, const cv::Mat& mapY, cv::Mat& dst,
                   int threads = 1);
}  // namespace cpu

class IRectifier {
 public:
  virtual ~IRectifier() = default;
  virtual const char* name() const = 0;
  virtual void apply(const cv::Mat& src, cv::Mat& dst) = 0;
};

// Throws std::runtime_error for Backend::Cuda in a build without CUDA.
std::unique_ptr<IRectifier> makeRectifier(Backend b, const cv::Mat& mapX, const cv::Mat& mapY,
                                          int threads = 1);

}  // namespace vo
