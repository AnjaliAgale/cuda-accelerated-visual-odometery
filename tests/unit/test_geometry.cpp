#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include <opencv2/imgproc.hpp>

#include "vo/backend.hpp"
#include "vo/geometry.hpp"

using namespace vo;

namespace {

StereoCalib kittiCalib() {
  StereoCalib c;
  c.fx = c.fy = 718.856;
  c.cx = 607.1928;
  c.cy = 185.2157;
  c.baseline = 0.537165;
  c.width = 1241;
  c.height = 376;
  return c;
}

Eigen::Isometry3d makePose(double yawDeg, const Eigen::Vector3d& t) {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = Eigen::AngleAxisd(yawDeg * M_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix() *
               Eigen::AngleAxisd(0.01, Eigen::Vector3d::UnitX()).toRotationMatrix();
  T.translation() = t;
  return T;
}

// Points in front of the previous camera, projected into the current one, with pixel noise
// and a fraction of gross outliers.
std::vector<Correspondence> synth(const Eigen::Isometry3d& T, const StereoCalib& c, int n, double noisePx,
                                  double outlierFrac, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> ux(-15, 15), uy(-3, 2), uz(4, 60), uu(0, c.width), uv(0, c.height);
  std::normal_distribution<double> nz(0, noisePx);
  std::vector<Correspondence> out;
  while (static_cast<int>(out.size()) < n) {
    const Eigen::Vector3d P(ux(rng), uy(rng), uz(rng));
    const Eigen::Vector3d Q = T * P;
    if (Q.z() < 1) continue;
    Eigen::Vector2d uvp(c.fx * Q.x() / Q.z() + c.cx + nz(rng), c.fy * Q.y() / Q.z() + c.cy + nz(rng));
    if (uvp.x() < 0 || uvp.x() >= c.width || uvp.y() < 0 || uvp.y() >= c.height) continue;
    if (std::uniform_real_distribution<double>(0, 1)(rng) < outlierFrac) uvp = Eigen::Vector2d(uu(rng), uv(rng));
    out.push_back({P, uvp, 1.f});
  }
  return out;
}

double rotErrDeg(const Eigen::Isometry3d& A, const Eigen::Isometry3d& B) {
  return Eigen::AngleAxisd(A.linear().transpose() * B.linear()).angle() * 180.0 / M_PI;
}

}  // namespace

TEST(Pose, RansacRecoversPoseWithOutliers) {
  const StereoCalib cal = kittiCalib();
  const Eigen::Isometry3d T = makePose(2.0, Eigen::Vector3d(0.05, -0.02, -1.2));
  const auto corr = synth(T, cal, 400, 0.5, 0.4, 7);
  PoseParams p;
  auto scorer = makeCpuScorer(1);
  const PoseResult r = estimatePoseRansac(corr, cal, p, 99, *scorer, nullptr);
  ASSERT_TRUE(r.ok);
  EXPECT_GT(r.inliers, 200);
  EXPECT_LT((r.T_cur_prev.translation() - T.translation()).norm(), 0.03);
  EXPECT_LT(rotErrDeg(r.T_cur_prev, T), 0.05);
  EXPECT_LT(r.rmsPx, 1.0);
}

TEST(Pose, DeterministicForSameSeed) {
  const StereoCalib cal = kittiCalib();
  const auto corr = synth(makePose(-1.0, Eigen::Vector3d(0, 0, -0.8)), cal, 300, 0.7, 0.3, 8);
  PoseParams p;
  auto s = makeCpuScorer(1);
  const PoseResult a = estimatePoseRansac(corr, cal, p, 5, *s, nullptr);
  const PoseResult b = estimatePoseRansac(corr, cal, p, 5, *s, nullptr);
  EXPECT_EQ(a.inliers, b.inliers);
  EXPECT_TRUE(a.T_cur_prev.isApprox(b.T_cur_prev, 1e-12));
}

TEST(Pose, ScorerThreadCountDoesNotChangeCounts) {
  const StereoCalib cal = kittiCalib();
  const auto corr = synth(makePose(3.0, Eigen::Vector3d(0.1, 0, -1.0)), cal, 500, 1.0, 0.3, 9);
  const auto hyps = generateP3PHypotheses(corr, cal, 64, 3);
  ASSERT_GT(hyps.size(), 50u);
  const Intrinsics K{718.856f, 718.856f, 607.1928f, 185.2157f};
  std::vector<int> a, b;
  makeCpuScorer(1)->score(hyps, corr, K, 2.f, a);
  makeCpuScorer(8)->score(hyps, corr, K, 2.f, b);
  EXPECT_EQ(a, b);
}

TEST(Pose, P3PGenerationIdenticalForAnyThreadCount) {
  const StereoCalib cal = kittiCalib();
  const auto corr = synth(makePose(1.0, Eigen::Vector3d(0, 0, -1.0)), cal, 300, 0.5, 0.3, 12);
  const auto a = generateP3PHypotheses(corr, cal, 128, 77, 1);
  const auto b = generateP3PHypotheses(corr, cal, 128, 77, 8);
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].R, b[i].R) << i;
    EXPECT_EQ(a[i].t, b[i].t) << i;
  }
}

TEST(Pose, RefineConvergesFromPerturbedStart) {
  const StereoCalib cal = kittiCalib();
  const Eigen::Isometry3d T = makePose(1.5, Eigen::Vector3d(0.0, 0.01, -1.0));
  const auto corr = synth(T, cal, 200, 0.0, 0.0, 10);
  std::vector<int> idx(corr.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
  Eigen::Isometry3d est = makePose(0.5, Eigen::Vector3d(0.1, -0.05, -0.8));
  const double rms = refinePose(corr, idx, cal, 20, 1.5, est);
  EXPECT_LT(rms, 1e-6);
  EXPECT_LT((est.translation() - T.translation()).norm(), 1e-6);
}

TEST(Pose, TooFewCorrespondencesFails) {
  const StereoCalib cal = kittiCalib();
  const auto corr = synth(Eigen::Isometry3d::Identity(), cal, 5, 0, 0, 11);
  auto s = makeCpuScorer(1);
  EXPECT_FALSE(estimatePoseRansac(corr, cal, PoseParams{}, 1, *s, nullptr).ok);
}

TEST(Matches, RatioAndMutualFilters) {
  MatchParams p;
  p.maxHamming = 50;
  p.ratio = 0.8f;
  std::vector<NnResult> fwd(4), bwd(3);
  fwd[0] = {0, 10, 40};   // good
  fwd[1] = {1, 30, 32};   // fails ratio
  fwd[2] = {2, 60, 100};  // fails max distance
  fwd[3] = {0, 12, 50};   // not mutual (bwd[0] points to 0)
  bwd[0] = {0, 10, 40};
  bwd[1] = {1, 30, 32};
  bwd[2] = {2, 60, 100};
  const auto m = filterMatches(fwd, &bwd, p);
  ASSERT_EQ(m.size(), 1u);
  EXPECT_EQ(m[0].query, 0);
  EXPECT_EQ(m[0].train, 0);
}

TEST(Constraints, StereoAndTemporal) {
  MatchParams p;
  const MatchConstraint s = stereoConstraint(p), t = temporalConstraint(p);
  EXPECT_TRUE(admissible(s, false, 100, 50, 0, 80, 51, 0));    // disparity 20, dy 1
  EXPECT_FALSE(admissible(s, false, 100, 50, 0, 120, 50, 0));  // negative disparity
  EXPECT_FALSE(admissible(s, false, 100, 50, 0, 80, 54, 0));   // dy 4 > 2
  EXPECT_TRUE(admissible(s, true, 80, 51, 0, 100, 50, 0));     // reversed roles
  EXPECT_FALSE(admissible(s, false, 100, 50, 0, 80, 50, 1));   // different octave
  EXPECT_TRUE(admissible(t, false, 100, 100, 0, 200, 150, 1));
  EXPECT_FALSE(admissible(t, false, 0, 0, 0, 200, 0, 0));
}

TEST(Stereo, TriangulatesKnownDepth) {
  const StereoCalib cal = kittiCalib();
  // Textured left image; right image = left shifted by a constant disparity of 24.5 px.
  cv::Mat L(376, 1241, CV_8UC1);
  cv::randu(L, 0, 255);
  cv::GaussianBlur(L, L, cv::Size(5, 5), 1.2);
  cv::Mat R;
  const cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, -24.5, 0, 1, 0);
  cv::warpAffine(L, R, M, L.size(), cv::INTER_LINEAR);
  Features fl, fr;
  Keypoint kl;
  kl.x = 600; kl.y = 200; kl.lx = 600; kl.ly = 200;
  Keypoint kr = kl;
  kr.lx = 576;  // integer disparity 24
  kr.x = 576.f;
  fl.kps = {kl};
  fr.kps = {kr};
  std::vector<Eigen::Vector3d> pts;
  triangulateStereo(fl, fr, {{0, 0, 0}}, L, R, cal, StereoParams{}, pts);
  ASSERT_EQ(pts.size(), 1u);
  const double expectedZ = cal.fx * cal.baseline / 24.5;
  EXPECT_NEAR(pts[0].z(), expectedZ, expectedZ * 0.01);  // sub-pixel refinement recovers the .5
}
