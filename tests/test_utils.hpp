#pragma once
#include <cstdlib>
#include <random>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace vo::test {

// Textured test image: random filled rectangles and circles (lots of FAST corners) + mild noise.
inline cv::Mat texturedImage(int w, int h, unsigned seed) {
  std::mt19937 rng(seed);
  auto U = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  cv::Mat img(h, w, CV_8UC1, cv::Scalar(U(60, 160)));
  const int n = w * h / 600;
  for (int i = 0; i < n; ++i) {
    const cv::Scalar col(U(0, 255));
    if (rng() % 3) {
      const cv::Point a(U(0, w - 1), U(0, h - 1));
      cv::rectangle(img, a, a + cv::Point(U(4, 40), U(4, 40)), col, cv::FILLED);
    } else {
      cv::circle(img, cv::Point(U(0, w - 1), U(0, h - 1)), U(3, 20), col, cv::FILLED);
    }
  }
  cv::Mat noise(h, w, CV_8SC1);
  cv::randn(noise, 0, 4);
  cv::Mat out;
  img.convertTo(out, CV_16S);
  cv::Mat n16;
  noise.convertTo(n16, CV_16S);
  out += n16;
  out.convertTo(img, CV_8U);  // saturating
  return img;
}

// Optional real data for tests: set VO_KITTI_ROOT=D:\data\kitti\dataset.
inline std::string envOr(const char* name, const std::string& def = "") {
  const char* v = std::getenv(name);
  return v ? v : def;
}

}  // namespace vo::test
