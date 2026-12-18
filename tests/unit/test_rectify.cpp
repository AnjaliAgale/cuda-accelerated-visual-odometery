// Rectification remap: own CPU fixed-point bilinear vs cv::remap (<= 1 grey level) and
// CUDA vs own CPU (bit-identical), on distorted maps, odd sizes and maps pointing outside.
#include <gtest/gtest.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "../test_utils.hpp"
#include "vo/backend.hpp"
#include "vo/io/rectify.hpp"
#ifdef VO_HAVE_CUDA
#include "vo/cuda_api.hpp"
#endif

using namespace vo;

namespace {

void distortedMaps(cv::Size s, cv::Mat& mx, cv::Mat& my) {
  const double f = 0.6 * s.width;
  const cv::Mat K = (cv::Mat_<double>(3, 3) << f, 0, s.width / 2.0, 0, f, s.height / 2.0, 0, 0, 1);
  const cv::Mat D = (cv::Mat_<double>(1, 4) << -0.28, 0.074, 0.0002, 0.00002);  // EuRoC-like
  const cv::Mat R = (cv::Mat_<double>(3, 3) << 0.9998, -0.02, 0, 0.02, 0.9998, 0, 0, 0, 1);
  cv::initUndistortRectifyMap(K, D, R, K, s, CV_32FC1, mx, my);
}

}  // namespace

TEST(Rectify, IdentityMapReproducesImage) {
  const cv::Mat img = test::texturedImage(97, 61, 3);
  cv::Mat mx(img.size(), CV_32FC1), my(img.size(), CV_32FC1);
  for (int y = 0; y < img.rows; ++y)
    for (int x = 0; x < img.cols; ++x) {
      mx.at<float>(y, x) = static_cast<float>(x);
      my.at<float>(y, x) = static_cast<float>(y);
    }
  cv::Mat out;
  cpu::remapBilinear(img, mx, my, out);
  EXPECT_EQ(cv::norm(img, out, cv::NORM_INF), 0.0);
}

TEST(Rectify, HalfPixelShiftAveragesNeighbours) {
  cv::Mat img(1, 4, CV_8UC1);
  img.at<uint8_t>(0, 0) = 10;
  img.at<uint8_t>(0, 1) = 20;
  img.at<uint8_t>(0, 2) = 31;
  img.at<uint8_t>(0, 3) = 40;
  cv::Mat mx(1, 3, CV_32FC1), my(1, 3, CV_32FC1, cv::Scalar(0));
  mx.at<float>(0, 0) = 0.5f;
  mx.at<float>(0, 1) = 1.5f;
  mx.at<float>(0, 2) = 2.25f;
  cv::Mat out;
  cpu::remapBilinear(img, mx, my, out);
  EXPECT_EQ(out.at<uint8_t>(0, 0), 15);
  EXPECT_EQ(out.at<uint8_t>(0, 1), 26);  // (20 + 31) / 2 = 25.5 -> rounds up
  EXPECT_EQ(out.at<uint8_t>(0, 2), 33);  // 31 * 0.75 + 40 * 0.25 = 33.25
}

TEST(Rectify, CpuMatchesOpenCvWithinOneGreyLevel) {
  for (const cv::Size s : {cv::Size(752, 480), cv::Size(333, 177)}) {
    const cv::Mat img = test::texturedImage(s.width, s.height, 21);
    cv::Mat mx, my, ours, ref;
    distortedMaps(s, mx, my);
    cpu::remapBilinear(img, mx, my, ours, 4);
    cv::remap(img, ref, mx, my, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::Mat diff;
    cv::absdiff(ours, ref, diff);
    // Ignore the outermost ring: OpenCV and we treat taps straddling the border slightly differently.
    const cv::Rect inner(2, 2, s.width - 4, s.height - 4);
    double maxv = 0;
    cv::minMaxLoc(diff(inner), nullptr, &maxv);
    EXPECT_LE(maxv, 1.0) << s;
    EXPECT_LT(cv::mean(diff(inner))[0], 0.05) << s;
  }
}

TEST(Rectify, ThreadCountDoesNotChangeResult) {
  const cv::Mat img = test::texturedImage(640, 360, 5);
  cv::Mat mx, my, a, b;
  distortedMaps(img.size(), mx, my);
  cpu::remapBilinear(img, mx, my, a, 1);
  cpu::remapBilinear(img, mx, my, b, 8);
  EXPECT_EQ(cv::norm(a, b, cv::NORM_INF), 0.0);
}

#ifdef VO_HAVE_CUDA
TEST(Rectify, CudaBitIdenticalToCpu) {
  if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
  for (const cv::Size s : {cv::Size(752, 480), cv::Size(1241, 376), cv::Size(333, 177)}) {
    const cv::Mat img = test::texturedImage(s.width, s.height, 8);
    cv::Mat mx, my, c, g;
    distortedMaps(s, mx, my);
    // Some coordinates far outside and NaN, to exercise the clamping path.
    mx.at<float>(0, 0) = -1e9f;
    my.at<float>(1, 1) = std::numeric_limits<float>::quiet_NaN();
    mx.at<float>(2, 2) = 1e9f;
    cpu::remapBilinear(img, mx, my, c);
    cuda::Remapper r(mx, my);
    float kms = 0;
    r.apply(img, g, &kms);
    EXPECT_EQ(cv::norm(c, g, cv::NORM_INF), 0.0) << s;
    EXPECT_GE(kms, 0.f);
  }
}

TEST(Rectify, CudaRectifierFactory) {
  if (!cudaAvailable()) GTEST_SKIP() << "no CUDA device";
  const cv::Mat img = test::texturedImage(320, 240, 2);
  cv::Mat mx, my, a, b;
  distortedMaps(img.size(), mx, my);
  makeRectifier(Backend::Cpu, mx, my)->apply(img, a);
  makeRectifier(Backend::Cuda, mx, my)->apply(img, b);
  EXPECT_EQ(cv::norm(a, b, cv::NORM_INF), 0.0);
}
#endif
