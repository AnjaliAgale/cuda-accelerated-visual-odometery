#include <gtest/gtest.h>

#include <algorithm>
#include <map>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "../test_utils.hpp"
#include "vo/backend.hpp"
#include "vo/features/cpu_features.hpp"
#include "vo/features/shared.hpp"

using namespace vo;

TEST(Blur5, ConstantImageUnchanged) {
  cv::Mat img(40, 50, CV_8UC1, cv::Scalar(137)), out;
  cpu::blur5(img, out);
  EXPECT_EQ(cv::countNonZero(out != 137), 0);
}

TEST(Blur5, MatchesOpenCvGaussianWithinRounding) {
  const cv::Mat img = test::texturedImage(160, 96, 1);
  cv::Mat ours, ref;
  cpu::blur5(img, ours);
  const cv::Mat k = (cv::Mat_<float>(1, 5) << 1 / 16.f, 4 / 16.f, 6 / 16.f, 4 / 16.f, 1 / 16.f);
  cv::sepFilter2D(img, ref, CV_8U, k, k, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
  cv::Mat diff;
  cv::absdiff(ours, ref, diff);
  double maxDiff = 0;
  cv::minMaxLoc(diff, nullptr, &maxDiff);
  EXPECT_LE(maxDiff, 1.0);
}

TEST(Pyramid, SizesAndDownsampling) {
  const cv::Mat img = test::texturedImage(1241, 376, 2);
  std::vector<cv::Mat> lv, bl;
  cpu::buildPyramid(img, 3, lv, bl);
  ASSERT_EQ(lv.size(), 3u);
  EXPECT_EQ(lv[1].size(), cv::Size(620, 188));
  EXPECT_EQ(lv[2].size(), cv::Size(310, 94));
  EXPECT_EQ(lv[1].at<uint8_t>(10, 20), bl[0].at<uint8_t>(20, 40));
}

TEST(Fast, ScoreFunctionBasics) {
  int v[16];
  for (int& x : v) x = 100;
  EXPECT_EQ(fastScore(v, 100, 20), 0);  // flat
  for (int i = 0; i < 9; ++i) v[(i + 13) % 16] = 200;  // 9-arc wrapping around index 0
  EXPECT_GT(fastScore(v, 100, 20), 0);
  for (int& x : v) x = 100;
  for (int i = 0; i < 8; ++i) v[i] = 200;  // only 8 contiguous: not a corner
  EXPECT_EQ(fastScore(v, 100, 20), 0);
}

TEST(Fast, DetectsSquareCorners) {
  cv::Mat img(100, 100, CV_8UC1, cv::Scalar(30));
  cv::rectangle(img, cv::Point(30, 30), cv::Point(69, 69), cv::Scalar(220), cv::FILLED);
  cv::Mat score;
  cpu::fastScoreMap(img, 20, 3, score);
  std::vector<Keypoint> kps;
  cpu::selectCellMaxima(score, 100, 0, kps);  // one cell: strongest corner overall
  ASSERT_EQ(kps.size(), 1u);
  const bool nearCorner = [&] {
    for (cv::Point c : {cv::Point(30, 30), cv::Point(69, 30), cv::Point(30, 69), cv::Point(69, 69)})
      if (std::abs(kps[0].lx - c.x) <= 2 && std::abs(kps[0].ly - c.y) <= 2) return true;
    return false;
  }();
  EXPECT_TRUE(nearCorner) << kps[0].lx << "," << kps[0].ly;
  EXPECT_EQ(cv::countNonZero(score(cv::Rect(40, 40, 20, 20))), 0);  // flat interior
}

TEST(Fast, NmsLeavesNoAdjacentKeypoints) {
  const cv::Mat img = test::texturedImage(320, 160, 3);
  cv::Mat score;
  cpu::fastScoreMap(img, 15, 20, score);
  std::vector<Keypoint> kps;
  cpu::selectCellMaxima(score, 4, 0, kps);
  ASSERT_GT(kps.size(), 50u);
  for (size_t i = 0; i < kps.size(); ++i)
    for (size_t j = i + 1; j < kps.size(); ++j)
      EXPECT_FALSE(std::abs(kps[i].lx - kps[j].lx) <= 1 && std::abs(kps[i].ly - kps[j].ly) <= 1);
}

TEST(Sort, CanonicalOrderAndCap) {
  std::vector<Keypoint> k(4);
  k[0].score = 5; k[1].score = 9; k[2].score = 9; k[2].ly = 3; k[3].score = 1;
  cpu::sortAndCap(k, 3);
  ASSERT_EQ(k.size(), 3u);
  EXPECT_EQ(k[0].score, 9);
  EXPECT_EQ(k[0].ly, 0);
  EXPECT_EQ(k[1].ly, 3);
  EXPECT_EQ(k[2].score, 5);
}

TEST(OrbTables, DeterministicAndInRange) {
  const OrbTables& t = orbTables();
  ASSERT_EQ(t.rotated.size(), static_cast<size_t>(kAngleBins) * kBriefPairs * 4);
  int maxAbs = 0;
  for (int8_t v : t.rotated) maxAbs = std::max(maxAbs, std::abs(static_cast<int>(v)));
  EXPECT_LE(maxAbs, 19);  // fits inside the 20-pixel border
  for (int i = 0; i < kBriefPairs * 4; ++i) EXPECT_EQ(t.rotated[i], t.base[i]);  // bin 0 = unrotated
}

TEST(Orb, PatchHalfWidthTable) {
  for (int dv = -15; dv <= 15; ++dv)
    EXPECT_EQ(orbRowHalfWidth(dv), static_cast<int>(std::floor(std::sqrt(225.0 - dv * dv)))) << dv;
}

// Rotating an image by 180 degrees is exact on the pixel grid. The orientation bin must shift by 15
// and the steered descriptors must (almost) agree: the core rBRIEF rotation-invariance property.
TEST(Orb, RotationInvariance180) {
  const cv::Mat img = test::texturedImage(400, 240, 4);
  cv::Mat rot;
  cv::rotate(img, rot, cv::ROTATE_180);
  FeatureParams p;
  p.levels = 1;
  p.maxFeatures = 0;
  auto ex = makeCpuExtractor(p, 1);
  Features a, b;
  ex->extract(img, a, nullptr);
  ex->extract(rot, b, nullptr);
  std::map<std::pair<int, int>, int> idxB;
  for (int j = 0; j < static_cast<int>(b.size()); ++j) idxB[{b.kps[j].lx, b.kps[j].ly}] = j;
  int pairs = 0, binOk = 0;
  std::vector<int> dists;
  for (int i = 0; i < static_cast<int>(a.size()); ++i) {
    auto it = idxB.find({img.cols - 1 - a.kps[i].lx, img.rows - 1 - a.kps[i].ly});
    if (it == idxB.end()) continue;
    ++pairs;
    binOk += b.kps[it->second].angleBin == (a.kps[i].angleBin + kAngleBins / 2) % kAngleBins;
    dists.push_back(cpu::hamming(a.desc.ptr<uint8_t>(i), b.desc.ptr<uint8_t>(it->second)));
  }
  ASSERT_GT(pairs, 30);
  EXPECT_GE(binOk, pairs * 95 / 100);
  std::nth_element(dists.begin(), dists.begin() + dists.size() / 2, dists.end());
  EXPECT_LE(dists[dists.size() / 2], 8);  // median; unrelated descriptors are ~128 apart
}

TEST(Extractor, CpuThreadCountDoesNotChangeOutput) {
  const cv::Mat img = test::texturedImage(1241, 376, 5);
  FeatureParams p;
  Features a, b;
  makeCpuExtractor(p, 1)->extract(img, a, nullptr);
  makeCpuExtractor(p, 8)->extract(img, b, nullptr);
  ASSERT_EQ(a.size(), b.size());
  EXPECT_GT(a.size(), 500u);
  EXPECT_LE(a.size(), static_cast<size_t>(p.maxFeatures));
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a.kps[i].lx, b.kps[i].lx);
    EXPECT_EQ(a.kps[i].ly, b.kps[i].ly);
  }
  EXPECT_EQ(cv::norm(a.desc, b.desc, cv::NORM_HAMMING), 0.0);
}

TEST(Matcher, CpuAgreesWithOpenCvBruteForce) {
  const cv::Mat img = test::texturedImage(640, 300, 6);
  FeatureParams p;
  Features f1, f2;
  auto ex = makeCpuExtractor(p, 1);
  ex->extract(img, f1, nullptr);
  cv::Mat shifted;
  const cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 7, 0, 1, 3);
  cv::warpAffine(img, shifted, M, img.size());
  ex->extract(shifted, f2, nullptr);
  MatchConstraint none;
  std::vector<NnResult> ours, ref;
  makeCpuMatcher(4)->nn(f1, f2, none, false, ours);
  makeOpenCvMatcher()->nn(f1, f2, none, false, ref);
  ASSERT_EQ(ours.size(), ref.size());
  for (size_t i = 0; i < ours.size(); ++i) {
    EXPECT_EQ(ours[i].best, ref[i].best) << i;
    EXPECT_EQ(ours[i].second, ref[i].second) << i;
  }
}
