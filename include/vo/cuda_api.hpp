#pragma once
// Host-callable wrappers around individual CUDA kernels, for unit tests and micro-benchmarks.
// No CUDA headers here, so CPU-only code can include it. Only defined when VO_HAVE_CUDA.
#include <memory>
#include <vector>

#include <opencv2/core.hpp>

#include "vo/core/types.hpp"

namespace vo::cuda {

// Fused shared-memory blur (default) or the naive two-pass global-memory version.
void blur5(const cv::Mat& src, cv::Mat& dst, bool naive = false);

// Full pyramid; returns host copies of level images and blurred images.
void buildPyramid(const cv::Mat& img, int levels, std::vector<cv::Mat>& level,
                  std::vector<cv::Mat>& blurred);

// FAST-9 score map (CV_32S), identical to vo::cpu::fastScoreMap.
void fastScoreMap(const cv::Mat& img, int threshold, int border, cv::Mat& score);

// Bilinear remap, bit-identical to vo::cpu::remapBilinear (one-shot: uploads the maps each call).
void remapBilinear(const cv::Mat& src, const cv::Mat& mapX, const cv::Mat& mapY, cv::Mat& dst);

// Rectifier that keeps the maps on the device; apply() = H2D + kernel + D2H.
// kernelMs (optional) receives the kernel time measured with CUDA events.
class Remapper {
 public:
  Remapper(const cv::Mat& mapX, const cv::Mat& mapY);
  ~Remapper();
  Remapper(const Remapper&) = delete;
  Remapper& operator=(const Remapper&) = delete;
  void apply(const cv::Mat& src, cv::Mat& dst, float* kernelMs = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vo::cuda
