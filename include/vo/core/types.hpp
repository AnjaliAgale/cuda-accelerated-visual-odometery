#pragma once
// Core data types shared by every backend (OpenCV reference, own CPU, CUDA).
#include <array>
#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace vo {

constexpr int kDescBytes = 32;  // 256-bit rBRIEF descriptor

struct Keypoint {
  float x = 0, y = 0;    // level-0 pixel coordinates
  int lx = 0, ly = 0;    // integer coordinates in its own pyramid level
  int octave = 0;        // pyramid level (scale factor 2^octave)
  int score = 0;         // FAST score (integer, deterministic)
  int angleBin = 0;      // orientation bin, 0..kAngleBins-1 (own ORB); -1 if unused
  float angle = 0;       // degrees (informational)
};

// Keypoints and their descriptors for one image. desc is N x 32 CV_8U.
struct Features {
  std::vector<Keypoint> kps;
  cv::Mat desc;
  std::size_t size() const { return kps.size(); }
};

// Raw nearest-neighbour result for one query descriptor.
// best/second are Hamming distances; bestIdx = -1 if no admissible candidate.
struct NnResult {
  int bestIdx = -1;
  int best = 1 << 20;
  int second = 1 << 20;
};

struct Match {
  int query = -1;  // index into the query feature set
  int train = -1;  // index into the train feature set
  int dist = 0;
};

// 3D-2D correspondence for PnP: point in the previous left-camera frame,
// observation (pixels) in the current left image.
struct Correspondence {
  Eigen::Vector3d p3;
  Eigen::Vector2d uv;
  float scale = 1.f;  // 2^octave of the current observation: thresholds and weights scale with it
};

}  // namespace vo
