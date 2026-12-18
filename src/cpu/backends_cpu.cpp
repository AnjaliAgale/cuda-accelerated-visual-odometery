// Baseline B (own CPU) and baseline A (OpenCV) implementations of the stage interfaces.
#include <algorithm>
#include <stdexcept>

#include <opencv2/features2d.hpp>

#include "vo/backend.hpp"
#include "vo/features/cpu_features.hpp"

namespace vo {
namespace {

// ---------------- Own CPU feature extractor ----------------
class CpuExtractor final : public IFeatureExtractor {
 public:
  CpuExtractor(const FeatureParams& p, int threads) : p_(p), threads_(std::max(1, threads)) {}
  const char* name() const override { return "cpu"; }

  void extract(const cv::Mat& img, Features& out, StageTimer* timer) override {
    {
      ScopedTimer t(timer, "pyramid");
      cpu::buildPyramid(img, p_.levels, level_, blurred_, threads_);
    }
    out.kps.clear();
    {
      ScopedTimer t(timer, "fast");
      for (int k = 0; k < p_.levels; ++k) {
        cpu::fastScoreMap(level_[k], p_.fastThreshold, p_.border, score_, threads_);
        cpu::selectCellMaxima(score_, p_.cellSize, k, out.kps);
      }
      cpu::sortAndCap(out.kps, p_.maxFeatures);
    }
    {
      ScopedTimer t(timer, "orb");
      cpu::describe(blurred_, out.kps, out.desc, threads_);
    }
  }

  const std::vector<cv::Mat>& levels() const { return level_; }

 private:
  FeatureParams p_;
  int threads_;
  std::vector<cv::Mat> level_, blurred_;
  cv::Mat score_;
};

// ---------------- OpenCV ORB extractor (baseline A) ----------------
class OpenCvExtractor final : public IFeatureExtractor {
 public:
  explicit OpenCvExtractor(const FeatureParams& p)
      : orb_(cv::ORB::create(p.maxFeatures, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31,
                             p.fastThreshold)) {}
  const char* name() const override { return "opencv"; }

  void extract(const cv::Mat& img, Features& out, StageTimer* timer) override {
    ScopedTimer t(timer, "orb_opencv");
    std::vector<cv::KeyPoint> cvk;
    orb_->detectAndCompute(img, cv::noArray(), cvk, out.desc);
    out.kps.resize(cvk.size());
    for (size_t i = 0; i < cvk.size(); ++i) {
      Keypoint& k = out.kps[i];
      k.x = cvk[i].pt.x;
      k.y = cvk[i].pt.y;
      k.lx = static_cast<int>(k.x + 0.5f);
      k.ly = static_cast<int>(k.y + 0.5f);
      k.octave = 0;  // ORB octaves use scale 1.2^o; constraints treat all as level 0
      k.score = static_cast<int>(cvk[i].response * 1e6f);
      k.angle = cvk[i].angle;
      k.angleBin = -1;
    }
  }

 private:
  cv::Ptr<cv::ORB> orb_;
};

// ---------------- Own CPU brute-force matcher ----------------
class CpuMatcher final : public IMatcher {
 public:
  explicit CpuMatcher(int threads) : threads_(std::max(1, threads)) {}
  const char* name() const override { return "cpu"; }

  void nn(const Features& q, const Features& t, const MatchConstraint& c, bool reversed,
          std::vector<NnResult>& out) override {
    const int nq = static_cast<int>(q.size()), nt = static_cast<int>(t.size());
    out.assign(nq, NnResult{});
    (void)threads_;
#pragma omp parallel for num_threads(threads_) if (threads_ > 1)
    for (int i = 0; i < nq; ++i) {
      const Keypoint& a = q.kps[i];
      const uint8_t* da = q.desc.ptr<uint8_t>(i);
      NnResult r;
      for (int j = 0; j < nt; ++j) {
        const Keypoint& b = t.kps[j];
        if (!admissible(c, reversed, a.x, a.y, a.octave, b.x, b.y, b.octave)) continue;
        const int d = cpu::hamming(da, t.desc.ptr<uint8_t>(j));
        if (d < r.best) {
          r.second = r.best;
          r.best = d;
          r.bestIdx = j;
        } else if (d < r.second) {
          r.second = d;
        }
      }
      out[i] = r;
    }
  }

 private:
  int threads_;
};

// ---------------- OpenCV BFMatcher (baseline A) ----------------
class OpenCvMatcher final : public IMatcher {
 public:
  const char* name() const override { return "opencv"; }
  void nn(const Features& q, const Features& t, const MatchConstraint& c, bool reversed,
          std::vector<NnResult>& out) override {
    out.assign(q.size(), NnResult{});
    if (q.size() == 0 || t.size() == 0) return;
    cv::Mat mask(static_cast<int>(q.size()), static_cast<int>(t.size()), CV_8U);
    for (int i = 0; i < mask.rows; ++i) {
      uint8_t* m = mask.ptr<uint8_t>(i);
      const Keypoint& a = q.kps[i];
      for (int j = 0; j < mask.cols; ++j) {
        const Keypoint& b = t.kps[j];
        m[j] = admissible(c, reversed, a.x, a.y, a.octave, b.x, b.y, b.octave) ? 1 : 0;
      }
    }
    std::vector<std::vector<cv::DMatch>> knn;
    bf_.knnMatch(q.desc, t.desc, knn, 2, mask, false);
    for (size_t i = 0; i < knn.size(); ++i) {
      if (knn[i].empty()) continue;
      out[i].bestIdx = knn[i][0].trainIdx;
      out[i].best = static_cast<int>(knn[i][0].distance);
      if (knn[i].size() > 1) out[i].second = static_cast<int>(knn[i][1].distance);
    }
  }

 private:
  cv::BFMatcher bf_{cv::NORM_HAMMING, false};
};

// ---------------- CPU hypothesis scorer ----------------
class CpuScorer final : public IHypothesisScorer {
 public:
  explicit CpuScorer(int threads) : threads_(std::max(1, threads)) {}
  const char* name() const override { return "cpu"; }
  void score(const std::vector<Hypothesis>& hyps, const std::vector<Correspondence>& corr,
             const Intrinsics& K, float thPx, std::vector<int>& counts) override {
    // Convert once to float SoA, exactly as the GPU version does.
    const int n = static_cast<int>(corr.size());
    X_.resize(n); Y_.resize(n); Z_.resize(n); U_.resize(n); V_.resize(n); T2_.resize(n);
    const float th2 = thPx * thPx;
    for (int i = 0; i < n; ++i) {
      X_[i] = static_cast<float>(corr[i].p3.x());
      Y_[i] = static_cast<float>(corr[i].p3.y());
      Z_[i] = static_cast<float>(corr[i].p3.z());
      U_[i] = static_cast<float>(corr[i].uv.x());
      V_[i] = static_cast<float>(corr[i].uv.y());
      T2_[i] = th2 * (corr[i].scale * corr[i].scale);
    }
    const int nh = static_cast<int>(hyps.size());
    counts.assign(nh, 0);
    (void)threads_;
#pragma omp parallel for num_threads(threads_) if (threads_ > 1)
    for (int h = 0; h < nh; ++h) {
      int c = 0;
      for (int i = 0; i < n; ++i)
        c += isInlierF(hyps[h], X_[i], Y_[i], Z_[i], U_[i], V_[i], K, T2_[i]);
      counts[h] = c;
    }
  }

 private:
  int threads_;
  std::vector<float> X_, Y_, Z_, U_, V_, T2_;
};

}  // namespace

std::unique_ptr<IFeatureExtractor> makeOpenCvExtractor(const FeatureParams& p) {
  return std::make_unique<OpenCvExtractor>(p);
}
std::unique_ptr<IFeatureExtractor> makeCpuExtractor(const FeatureParams& p, int threads) {
  return std::make_unique<CpuExtractor>(p, threads);
}
std::unique_ptr<IMatcher> makeOpenCvMatcher() { return std::make_unique<OpenCvMatcher>(); }
std::unique_ptr<IMatcher> makeCpuMatcher(int threads) { return std::make_unique<CpuMatcher>(threads); }
std::unique_ptr<IHypothesisScorer> makeCpuScorer(int threads) {
  return std::make_unique<CpuScorer>(threads);
}

#ifndef VO_HAVE_CUDA
std::unique_ptr<IFeatureExtractor> makeCudaExtractor(const FeatureParams&) {
  throw std::runtime_error("built without CUDA (VO_WITH_CUDA=OFF)");
}
std::unique_ptr<IMatcher> makeCudaMatcher() {
  throw std::runtime_error("built without CUDA (VO_WITH_CUDA=OFF)");
}
std::unique_ptr<IHypothesisScorer> makeCudaScorer() {
  throw std::runtime_error("built without CUDA (VO_WITH_CUDA=OFF)");
}
bool cudaAvailable() { return false; }
std::string cudaDeviceSummary() { return ""; }
#endif

}  // namespace vo
