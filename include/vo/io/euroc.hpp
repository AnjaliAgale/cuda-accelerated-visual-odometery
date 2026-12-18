#pragma once
// EuRoC MAV loader (ASL folder format), e.g. root = D:\data\euroc\MH_01_easy:
//   root/mav0/cam0/{sensor.yaml, data.csv, data/<ns>.png}     left camera (raw, distorted)
//   root/mav0/cam1/{sensor.yaml, data.csv, data/<ns>.png}     right camera
//   root/mav0/state_groundtruth_estimate0/data.csv             body (IMU) poses at 200 Hz
// Images are raw, so the loader computes stereo rectification (cv::stereoRectify, radial-
// tangential model) and remaps every pair with the chosen backend (opencv / cpu / cuda).
// Ground truth is converted to the rectified left camera and associated to each image by
// timestamp; frames outside the ground-truth time span are dropped so indices always align.
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "vo/core/config.hpp"
#include "vo/io/dataset.hpp"
#include "vo/io/rectify.hpp"

namespace vo {

struct EurocCamera {
  int width = 0, height = 0;
  double fu = 0, fv = 0, cu = 0, cv = 0;
  std::vector<double> distortion;  // k1, k2, p1, p2
  Eigen::Matrix4d T_BS = Eigen::Matrix4d::Identity();  // sensor -> body
};

// Parses an EuRoC sensor.yaml (it is not OpenCV-FileStorage compatible, so a small parser).
EurocCamera parseEurocCamera(const std::filesystem::path& sensorYaml);

// Rows of "<timestamp ns>,<file name>" (header lines starting with '#' are skipped).
std::vector<std::pair<long long, std::string>> parseEurocImageList(const std::filesystem::path& dataCsv);

class EurocDataset final : public IDataset {
 public:
  EurocDataset(const std::filesystem::path& sequenceRoot, Backend rectify = Backend::Cpu, int threads = 1);

  std::string name() const override { return "EuRoC/" + name_; }
  std::size_t size() const override { return frames_.size(); }
  const StereoCalib& calib() const override { return calib_; }
  double timestamp(std::size_t i) const override { return times_.at(i); }
  StereoPair loadPair(std::size_t i) const override;
  bool hasGroundTruth() const override { return !gt_.empty(); }
  const std::vector<Pose>& groundTruth() const override { return gt_; }

  // Raw (unrectified) images, for visualisation and tests.
  cv::Mat loadRawLeft(std::size_t i) const;
  cv::Mat loadRawRight(std::size_t i) const;
  const cv::Mat& mapLeftX() const { return m0x_; }
  const cv::Mat& mapLeftY() const { return m0y_; }

 private:
  std::filesystem::path root_;
  std::string name_;
  StereoCalib calib_;
  struct Frame { long long ns; std::string file; };
  std::vector<Frame> frames_;
  std::vector<double> times_;
  std::vector<Pose> gt_;
  cv::Mat m0x_, m0y_, m1x_, m1y_;
  std::unique_ptr<IRectifier> rectL_, rectR_;
};

}  // namespace vo
