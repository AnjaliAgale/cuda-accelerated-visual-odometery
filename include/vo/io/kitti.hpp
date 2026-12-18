#pragma once
// KITTI Odometry loader.
// Expected layout (root = ".../dataset"):
//   root/sequences/XX/{calib.txt, times.txt, image_0/000000.png, image_1/000000.png, ...}
//   root/poses/XX.txt   (ground truth for 00-10 only)
// KITTI images are already rectified; image_0 = left grey, image_1 = right grey.
#include <filesystem>
#include <string>
#include <vector>

#include "vo/io/dataset.hpp"

namespace vo {

// --- Free parsing functions, public so they can be unit-tested on small fixture files ---

// Parses calib.txt and uses P0 (left) and P1 (right).
// baseline = -P1(0,3) / P1(0,0)   (P1(0,3) = -fx * b in KITTI's convention).
StereoCalib parseKittiCalib(const std::filesystem::path& calibFile);

// One timestamp (seconds) per line.
std::vector<double> parseKittiTimes(const std::filesystem::path& timesFile);

// One pose per line: 12 numbers, row-major 3x4 [R|t], camera-to-world.
std::vector<Pose> parseKittiPoses(const std::filesystem::path& posesFile);

// Writes poses in the same 12-number format (used for trajectory output and evo).
void writeKittiPoses(const std::filesystem::path& file, const std::vector<Pose>& poses);

// "00", "07", ... from an integer sequence id.
std::string kittiSequenceName(int seq);

class KittiDataset final : public IDataset {
 public:
  // datasetRoot is the folder that contains "sequences" and "poses".
  // Throws std::runtime_error if required files are missing or malformed.
  KittiDataset(const std::filesystem::path& datasetRoot, int sequence);

  std::string name() const override { return "KITTI/" + seqName_; }
  std::size_t size() const override { return times_.size(); }
  const StereoCalib& calib() const override { return calib_; }
  double timestamp(std::size_t i) const override { return times_.at(i); }
  StereoPair loadPair(std::size_t i) const override;
  bool hasGroundTruth() const override { return !gt_.empty(); }
  const std::vector<Pose>& groundTruth() const override { return gt_; }

  std::filesystem::path leftImagePath(std::size_t i) const;
  std::filesystem::path rightImagePath(std::size_t i) const;

 private:
  std::filesystem::path seqDir_;
  std::string seqName_;
  StereoCalib calib_;
  std::vector<double> times_;
  std::vector<Pose> gt_;
};

}  // namespace vo
