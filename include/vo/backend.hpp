#pragma once
// Swappable stage interfaces. Each has an OpenCV (baseline A), own-CPU (baseline B)
// and CUDA implementation, so any single stage can be replaced and timed in isolation.
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "vo/core/config.hpp"
#include "vo/core/timer.hpp"
#include "vo/core/types.hpp"
#include "vo/features/shared.hpp"

namespace vo {

class IFeatureExtractor {
 public:
  virtual ~IFeatureExtractor() = default;
  virtual const char* name() const = 0;
  // img: CV_8UC1. Fills out.kps (canonical order) and out.desc (N x 32 CV_8U).
  // Sub-stage times (e.g. "pyramid", "fast", "orb") are added to timer if non-null.
  virtual void extract(const cv::Mat& img, Features& out, StageTimer* timer) = 0;
};

class IMatcher {
 public:
  virtual ~IMatcher() = default;
  virtual const char* name() const = 0;
  // Nearest + second-nearest neighbour for every query among admissible train features.
  // Ties resolve to the lowest train index.
  virtual void nn(const Features& query, const Features& train, const MatchConstraint& c,
                  bool reversed, std::vector<NnResult>& out) = 0;
};

// Camera pose hypothesis: x_cur = R * x_prev + t. Row-major R.
struct Hypothesis {
  std::array<float, 9> R;
  std::array<float, 3> t;
};

struct Intrinsics {
  float fx, fy, cx, cy;
};

class IHypothesisScorer {
 public:
  virtual ~IHypothesisScorer() = default;
  virtual const char* name() const = 0;
  // counts[h] = number of correspondences with squared reprojection error < (thPx * scale_i)^2.
  virtual void score(const std::vector<Hypothesis>& hyps, const std::vector<Correspondence>& corr,
                     const Intrinsics& K, float thPx, std::vector<int>& counts) = 0;
};

// Reference float scoring of one correspondence; the CUDA kernel reproduces these
// exact operations with non-contracting intrinsics, so counts match bit-for-bit.
// th2 = (thPx * scale)^2; scale is a power of two, so the product is exact.
inline bool isInlierF(const Hypothesis& h, float X, float Y, float Z, float u, float v,
                      const Intrinsics& K, float th2) {
  const float* R = h.R.data();
  const float xc = R[0] * X + R[1] * Y + R[2] * Z + h.t[0];
  const float yc = R[3] * X + R[4] * Y + R[5] * Z + h.t[1];
  const float zc = R[6] * X + R[7] * Y + R[8] * Z + h.t[2];
  if (!(zc > 0.01f)) return false;
  const float iz = 1.0f / zc;
  const float du = K.fx * xc * iz + K.cx - u;
  const float dv = K.fy * yc * iz + K.cy - v;
  return du * du + dv * dv < th2;
}

// ---- Factories ----
std::unique_ptr<IFeatureExtractor> makeOpenCvExtractor(const FeatureParams& p);
std::unique_ptr<IFeatureExtractor> makeCpuExtractor(const FeatureParams& p, int threads);
std::unique_ptr<IMatcher> makeOpenCvMatcher();
std::unique_ptr<IMatcher> makeCpuMatcher(int threads);
std::unique_ptr<IHypothesisScorer> makeCpuScorer(int threads);

// CUDA factories: throw std::runtime_error if built without CUDA (VO_HAVE_CUDA undefined).
std::unique_ptr<IFeatureExtractor> makeCudaExtractor(const FeatureParams& p);
std::unique_ptr<IMatcher> makeCudaMatcher();
std::unique_ptr<IHypothesisScorer> makeCudaScorer();

bool cudaAvailable();
std::string cudaDeviceSummary();  // name, CC, SMs, memory, driver/runtime; "" if none

}  // namespace vo
