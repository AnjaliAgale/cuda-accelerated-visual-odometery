#pragma once
// Backend-independent geometry: match filtering, stereo triangulation, RANSAC PnP, refinement.
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include "vo/backend.hpp"
#include "vo/core/config.hpp"
#include "vo/core/types.hpp"
#include "vo/io/dataset.hpp"

namespace vo {

// Distance, ratio and (optional) mutual check. bwd may be null (no mutual check).
std::vector<Match> filterMatches(const std::vector<NnResult>& fwd, const std::vector<NnResult>* bwd,
                                 const MatchParams& p);

MatchConstraint stereoConstraint(const MatchParams& p);
MatchConstraint temporalConstraint(const MatchParams& p);

// For each left keypoint: 3D point in the left camera frame, or NaN if no valid stereo depth.
// Disparity is refined to sub-pixel accuracy on the level-0 images (SAD + parabola).
void triangulateStereo(const Features& left, const Features& right, const std::vector<Match>& m,
                       const cv::Mat& leftImg, const cv::Mat& rightImg, const StereoCalib& cal,
                       const StereoParams& p, std::vector<Eigen::Vector3d>& pts);

struct PoseResult {
  bool ok = false;
  Eigen::Isometry3d T_cur_prev = Eigen::Isometry3d::Identity();  // x_cur = T * x_prev
  int inliers = 0;
  int hypotheses = 0;
  double rmsPx = 0;
};

// P3P-RANSAC with a fixed number of samples (deterministic for a given seed),
// hypothesis scoring through `scorer`, then Gauss-Newton refinement on inliers.
// Timing goes to "ransac" (generation+scoring) and "refine".
PoseResult estimatePoseRansac(const std::vector<Correspondence>& corr, const StereoCalib& cal,
                              const PoseParams& p, unsigned seed, IHypothesisScorer& scorer,
                              StageTimer* timer);

// Baseline A: cv::solvePnPRansac + cv::solvePnPRefineLM.
PoseResult estimatePoseOpenCv(const std::vector<Correspondence>& corr, const StereoCalib& cal,
                              const PoseParams& p, StageTimer* timer);

// Huber-weighted Gauss-Newton on reprojection error (6-DoF, left-multiplied SE(3) update).
// Returns RMS reprojection error over the given points.
double refinePose(const std::vector<Correspondence>& corr, const std::vector<int>& idx,
                  const StereoCalib& cal, int iters, double huberPx, Eigen::Isometry3d& T);

// Generate P3P hypotheses (exposed for tests and for the GPU scoring benchmark).
// Output is identical for any thread count (samples drawn sequentially, solved in parallel).
std::vector<Hypothesis> generateP3PHypotheses(const std::vector<Correspondence>& corr,
                                              const StereoCalib& cal, int samples, unsigned seed,
                                              int threads = 1);

}  // namespace vo
