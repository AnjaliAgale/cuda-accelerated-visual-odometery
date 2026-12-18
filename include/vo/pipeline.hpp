#pragma once
// Frame-to-frame stereo VO:
// features(L,R) -> stereo match -> triangulate -> temporal match (prev L -> cur L)
// -> P3P-RANSAC PnP -> Gauss-Newton refinement -> pose composition.
#include <memory>
#include <vector>

#include "vo/backend.hpp"
#include "vo/core/config.hpp"
#include "vo/core/timer.hpp"
#include "vo/geometry.hpp"
#include "vo/io/dataset.hpp"

namespace vo {

struct FrameStats {
  int featLeft = 0, featRight = 0, stereoMatches = 0, points3d = 0, temporalMatches = 0;
  int correspondences = 0, inliers = 0, hypotheses = 0;
  bool poseOk = false;       // false = constant-velocity fallback used
  double rmsPx = 0;
};

class VoPipeline {
 public:
  VoPipeline(const VoConfig& cfg, const StereoCalib& calib);

  // Processes one stereo pair and appends the new camera-to-world pose.
  void process(const StereoPair& pair, StageTimer* timer);

  const std::vector<Pose>& trajectory() const { return traj_; }
  const FrameStats& lastStats() const { return stats_; }
  // Left-image features of the most recent frame (for visualisation).
  const Features& lastLeftFeatures() const { return prevLeft_; }
  int failures() const { return failures_; }
  std::string description() const;

 private:
  VoConfig cfg_;
  StereoCalib cal_;
  std::unique_ptr<IFeatureExtractor> extractor_;
  std::unique_ptr<IMatcher> matcher_;
  std::unique_ptr<IHypothesisScorer> scorer_;

  bool havePrev_ = false;
  Features prevLeft_;
  std::vector<Eigen::Vector3d> prevPts_;
  Eigen::Isometry3d lastMotion_ = Eigen::Isometry3d::Identity();  // T_cur_prev of last frame
  std::vector<Pose> traj_;
  FrameStats stats_;
  int failures_ = 0;
};

}  // namespace vo
