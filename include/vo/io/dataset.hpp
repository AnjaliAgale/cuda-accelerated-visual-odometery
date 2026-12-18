#pragma once
// Dataset-agnostic interface. KITTI, EuRoC and TartanAir all implement it, so the
// pipeline never depends on a specific dataset's file layout.
#include <cstddef>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>

namespace vo {

// Rectified stereo calibration for the left (reference) camera.
// After rectification both cameras share K; they differ only by a baseline along x.
struct StereoCalib {
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double baseline = 0;                  // metres, positive
  Eigen::Matrix<double, 3, 4> P_left;   // projection matrix of the left camera
  Eigen::Matrix<double, 3, 4> P_right;  // projection matrix of the right camera
  int width = 0, height = 0;            // image size in pixels (0 if unknown)

  Eigen::Matrix3d K() const {
    Eigen::Matrix3d k;
    k << fx, 0, cx, 0, fy, cy, 0, 0, 1;
    return k;
  }
};

struct StereoPair {
  std::size_t index = 0;
  double timestamp = 0;  // seconds since sequence start
  cv::Mat left;          // CV_8UC1, rectified
  cv::Mat right;         // CV_8UC1, rectified
};

// Pose of camera i in the world (= first camera) frame: x_world = T * x_cam.
using Pose = Eigen::Isometry3d;

class IDataset {
 public:
  virtual ~IDataset() = default;
  virtual std::string name() const = 0;
  virtual std::size_t size() const = 0;
  virtual const StereoCalib& calib() const = 0;
  virtual double timestamp(std::size_t i) const = 0;
  virtual StereoPair loadPair(std::size_t i) const = 0;  // throws on failure
  virtual bool hasGroundTruth() const = 0;
  virtual const std::vector<Pose>& groundTruth() const = 0;  // empty if none
};

}  // namespace vo
