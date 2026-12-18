#include "vo/io/rectify.hpp"

#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#ifdef VO_HAVE_CUDA
#include "vo/cuda_api.hpp"
#endif

namespace vo {

namespace cpu {

void remapBilinear(const cv::Mat& srcIn, const cv::Mat& mapX, const cv::Mat& mapY, cv::Mat& dst,
                   int threads) {
  CV_Assert(srcIn.type() == CV_8UC1 && mapX.type() == CV_32FC1 && mapY.type() == CV_32FC1);
  CV_Assert(mapX.size() == mapY.size());
  const cv::Mat src = srcIn.isContinuous() ? srcIn : srcIn.clone();
  dst.create(mapX.size(), CV_8UC1);
  const int w = src.cols, h = src.rows, rows = dst.rows, cols = dst.cols;
  (void)threads;
#pragma omp parallel for num_threads(threads > 0 ? threads : 1) schedule(static)
  for (int y = 0; y < rows; ++y) {
    const float* mx = mapX.ptr<float>(y);
    const float* my = mapY.ptr<float>(y);
    uint8_t* out = dst.ptr<uint8_t>(y);
    for (int x = 0; x < cols; ++x) {
      // std::nearbyint uses the default round-half-to-even mode, like __float2int_rn on the GPU.
      const int X = static_cast<int>(std::nearbyint(clampMapCoord(mx[x]) * kRemapScale));
      const int Y = static_cast<int>(std::nearbyint(clampMapCoord(my[x]) * kRemapScale));
      out[x] = remapBilinearPixel(src.data, w, h, X, Y);
    }
  }
}

}  // namespace cpu

namespace {

class OpenCvRectifier final : public IRectifier {
 public:
  OpenCvRectifier(const cv::Mat& mx, const cv::Mat& my) : mx_(mx), my_(my) {}
  const char* name() const override { return "opencv"; }
  void apply(const cv::Mat& src, cv::Mat& dst) override {
    cv::remap(src, dst, mx_, my_, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
  }

 private:
  cv::Mat mx_, my_;
};

class CpuRectifier final : public IRectifier {
 public:
  CpuRectifier(const cv::Mat& mx, const cv::Mat& my, int threads) : mx_(mx), my_(my), threads_(threads) {}
  const char* name() const override { return "cpu"; }
  void apply(const cv::Mat& src, cv::Mat& dst) override { cpu::remapBilinear(src, mx_, my_, dst, threads_); }

 private:
  cv::Mat mx_, my_;
  int threads_;
};

#ifdef VO_HAVE_CUDA
class CudaRectifier final : public IRectifier {
 public:
  CudaRectifier(const cv::Mat& mx, const cv::Mat& my) : r_(mx, my) {}
  const char* name() const override { return "cuda"; }
  void apply(const cv::Mat& src, cv::Mat& dst) override { r_.apply(src, dst); }

 private:
  cuda::Remapper r_;
};
#endif

}  // namespace

std::unique_ptr<IRectifier> makeRectifier(Backend b, const cv::Mat& mapX, const cv::Mat& mapY, int threads) {
  switch (b) {
    case Backend::OpenCV: return std::make_unique<OpenCvRectifier>(mapX, mapY);
    case Backend::Cpu: return std::make_unique<CpuRectifier>(mapX, mapY, threads);
    case Backend::Cuda:
#ifdef VO_HAVE_CUDA
      return std::make_unique<CudaRectifier>(mapX, mapY);
#else
      throw std::runtime_error("CUDA rectifier requested, but this build has no CUDA (VO_WITH_CUDA=OFF)");
#endif
  }
  return nullptr;
}

}  // namespace vo
