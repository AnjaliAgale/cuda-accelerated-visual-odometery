// CUDA kernels vs own-CPU reference. Tolerances follow docs/BENCHMARK_PROTOCOL.md:
// pyramid/FAST/keypoints/matching exact, descriptors >= 99% bit-identical, RANSAC counts exact.
#include <gtest/gtest.h>

#include <map>

#include "../test_utils.hpp"
#include "vo/backend.hpp"
#include "vo/cuda_api.hpp"
#include "vo/features/cpu_features.hpp"
#include "vo/geometry.hpp"
#include "vo/io/kitti.hpp"

using namespace vo;

namespace {

class CudaTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
  }
};

// Test images: synthetic at KITTI resolution, an odd size, plus real KITTI frames when available.
std::vector<cv::Mat> testImages() {
  std::vector<cv::Mat> v = {test::texturedImage(1241, 376, 11), test::texturedImage(333, 177, 12)};
  const std::string root = test::envOr("VO_KITTI_ROOT");
  if (!root.empty()) {
    try {
      KittiDataset ds(root, 0);
      for (size_t i : {size_t{0}, size_t{1000}})
        if (i < ds.size()) v.push_back(ds.loadPair(i).left);
    } catch (...) {
    }
  }
  return v;
}

int countDiff(const cv::Mat& a, const cv::Mat& b) {
  cv::Mat d;
  cv::compare(a, b, d, cv::CMP_NE);
  return cv::countNonZero(d.reshape(1));
}

}  // namespace

TEST_F(CudaTest, Blur5FusedAndNaiveMatchCpuExactly) {
  for (const cv::Mat& img : testImages()) {
    cv::Mat ref, fused, naive;
    cpu::blur5(img, ref);
    cuda::blur5(img, fused, false);
    cuda::blur5(img, naive, true);
    EXPECT_EQ(countDiff(ref, fused), 0) << img.size();
    EXPECT_EQ(countDiff(ref, naive), 0) << img.size();
  }
}

TEST_F(CudaTest, PyramidMatchesCpuExactly) {
  for (const cv::Mat& img : testImages()) {
    std::vector<cv::Mat> lc, bc, lg, bg;
    cpu::buildPyramid(img, 4, lc, bc);
    cuda::buildPyramid(img, 4, lg, bg);
    for (int k = 0; k < 4; ++k) {
      ASSERT_EQ(lc[k].size(), lg[k].size());
      EXPECT_EQ(countDiff(lc[k], lg[k]), 0) << "level " << k;
      EXPECT_EQ(countDiff(bc[k], bg[k]), 0) << "blurred " << k;
    }
  }
}

TEST_F(CudaTest, FastScoreMapMatchesCpuExactly) {
  for (const cv::Mat& img : testImages()) {
    cv::Mat sc, sg;
    cpu::fastScoreMap(img, 20, 20, sc);
    cuda::fastScoreMap(img, 20, 20, sg);
    EXPECT_EQ(countDiff(sc, sg), 0);
    EXPECT_GT(cv::countNonZero(sc), 100);
  }
}

TEST_F(CudaTest, ExtractorKeypointsIdenticalDescriptorsNearlyIdentical) {
  FeatureParams p;
  auto cpuEx = makeCpuExtractor(p, 1);
  auto gpuEx = makeCudaExtractor(p);
  for (const cv::Mat& img : testImages()) {
    Features a, b;
    cpuEx->extract(img, a, nullptr);
    gpuEx->extract(img, b, nullptr);
    ASSERT_EQ(a.size(), b.size());
    int sameDesc = 0, sameBin = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      ASSERT_EQ(a.kps[i].lx, b.kps[i].lx) << i;
      ASSERT_EQ(a.kps[i].ly, b.kps[i].ly) << i;
      ASSERT_EQ(a.kps[i].octave, b.kps[i].octave) << i;
      ASSERT_EQ(a.kps[i].score, b.kps[i].score) << i;
      sameBin += a.kps[i].angleBin == b.kps[i].angleBin;
      sameDesc += cpu::hamming(a.desc.ptr<uint8_t>(static_cast<int>(i)), b.desc.ptr<uint8_t>(static_cast<int>(i))) == 0;
    }
    EXPECT_GE(sameBin * 100, static_cast<int>(a.size()) * 99);
    EXPECT_GE(sameDesc * 100, static_cast<int>(a.size()) * 99);
  }
}

TEST_F(CudaTest, MatcherMatchesCpuExactly) {
  FeatureParams fp;
  auto ex = makeCpuExtractor(fp, 1);
  const cv::Mat img = test::texturedImage(1241, 376, 13);
  cv::Mat moved;
  const cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, -15, 0, 1, 1);
  cv::warpAffine(img, moved, M, img.size());
  Features a, b;
  ex->extract(img, a, nullptr);
  ex->extract(moved, b, nullptr);
  MatchParams mp;
  auto cm = makeCpuMatcher(1);
  auto gm = makeCudaMatcher();
  for (const MatchConstraint& c : {stereoConstraint(mp), temporalConstraint(mp), MatchConstraint{}}) {
    for (bool rev : {false, true}) {
      std::vector<NnResult> rc, rg;
      cm->nn(a, b, c, rev, rc);
      gm->nn(a, b, c, rev, rg);
      ASSERT_EQ(rc.size(), rg.size());
      for (size_t i = 0; i < rc.size(); ++i) {
        ASSERT_EQ(rc[i].bestIdx, rg[i].bestIdx) << "mode " << static_cast<int>(c.mode) << " q " << i;
        ASSERT_EQ(rc[i].best, rg[i].best);
        ASSERT_EQ(rc[i].second, rg[i].second);
      }
    }
  }
}

TEST_F(CudaTest, ScorerMatchesCpuExactly) {
  StereoCalib cal;
  cal.fx = cal.fy = 718.856;
  cal.cx = 607.1928;
  cal.cy = 185.2157;
  cal.baseline = 0.537165;
  std::mt19937 rng(21);
  std::uniform_real_distribution<double> ux(-15, 15), uy(-3, 2), uz(4, 60), noise(-3, 3);
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = Eigen::AngleAxisd(0.03, Eigen::Vector3d::UnitY()).toRotationMatrix();
  T.translation() = Eigen::Vector3d(0.02, 0, -1.1);
  std::vector<Correspondence> corr;
  for (int i = 0; i < 1500; ++i) {
    const Eigen::Vector3d P(ux(rng), uy(rng), uz(rng));
    const Eigen::Vector3d Q = T * P;
    corr.push_back({P,
                    Eigen::Vector2d(cal.fx * Q.x() / Q.z() + cal.cx + noise(rng), cal.fy * Q.y() / Q.z() + cal.cy + noise(rng)),
                    static_cast<float>(1 << (i % 3))});
  }
  const auto hyps = generateP3PHypotheses(corr, cal, 256, 4);
  ASSERT_GT(hyps.size(), 200u);
  const Intrinsics K{static_cast<float>(cal.fx), static_cast<float>(cal.fy), static_cast<float>(cal.cx),
                     static_cast<float>(cal.cy)};
  std::vector<int> a, b;
  makeCpuScorer(1)->score(hyps, corr, K, 2.f, a);
  makeCudaScorer()->score(hyps, corr, K, 2.f, b);
  EXPECT_EQ(a, b);
}
