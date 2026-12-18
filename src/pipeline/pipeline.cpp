#include "vo/pipeline.hpp"

#include <cmath>
#include <sstream>

#include "vo/core/log.hpp"

namespace vo {

namespace {
constexpr double kMaxTranslationPerFrame = 5.0;  // metres; KITTI peaks at ~2.5 m/frame

std::unique_ptr<IFeatureExtractor> makeExtractor(const VoConfig& c) {
  switch (c.features) {
    case Backend::OpenCV: return makeOpenCvExtractor(c.feat);
    case Backend::Cpu: return makeCpuExtractor(c.feat, c.cpuThreads);
    case Backend::Cuda: return makeCudaExtractor(c.feat);
  }
  return nullptr;
}
std::unique_ptr<IMatcher> makeMatcher(const VoConfig& c) {
  switch (c.matcher) {
    case Backend::OpenCV: return makeOpenCvMatcher();
    case Backend::Cpu: return makeCpuMatcher(c.cpuThreads);
    case Backend::Cuda: return makeCudaMatcher();
  }
  return nullptr;
}
}  // namespace

VoPipeline::VoPipeline(const VoConfig& cfg, const StereoCalib& calib)
    : cfg_(cfg), cal_(calib), extractor_(makeExtractor(cfg)), matcher_(makeMatcher(cfg)) {
  cfg_.pose.threads = cfg.cpuThreads;
  if (cfg.ransac == Backend::Cuda) scorer_ = makeCudaScorer();
  else scorer_ = makeCpuScorer(cfg.cpuThreads);  // OpenCV pose path does not use it
}

std::string VoPipeline::description() const {
  std::ostringstream s;
  s << "features=" << extractor_->name() << " matcher=" << matcher_->name()
    << " ransac=" << (cfg_.ransac == Backend::OpenCV ? "opencv" : scorer_->name())
    << " cpuThreads=" << cfg_.cpuThreads;
  return s.str();
}

void VoPipeline::process(const StereoPair& pair, StageTimer* timer) {
  stats_ = FrameStats{};
  Features left, right;
  {
    ScopedTimer t(timer, "features");
    extractor_->extract(pair.left, left, timer);
    extractor_->extract(pair.right, right, timer);
  }
  stats_.featLeft = static_cast<int>(left.size());
  stats_.featRight = static_cast<int>(right.size());

  std::vector<Match> stereo;
  {
    ScopedTimer t(timer, "stereo_match");
    std::vector<NnResult> fwd, bwd;
    const MatchConstraint c = stereoConstraint(cfg_.match);
    matcher_->nn(left, right, c, false, fwd);
    if (cfg_.match.mutualCheck) matcher_->nn(right, left, c, true, bwd);
    stereo = filterMatches(fwd, cfg_.match.mutualCheck ? &bwd : nullptr, cfg_.match);
  }
  stats_.stereoMatches = static_cast<int>(stereo.size());

  std::vector<Eigen::Vector3d> pts;
  {
    ScopedTimer t(timer, "triangulate");
    triangulateStereo(left, right, stereo, pair.left, pair.right, cal_, cfg_.stereo, pts);
  }
  for (const auto& p : pts) stats_.points3d += std::isfinite(p.z()) ? 1 : 0;

  if (!havePrev_) {
    traj_.push_back(Pose::Identity());
  } else {
    std::vector<Correspondence> corr;
    {
      ScopedTimer t(timer, "temporal_match");
      std::vector<NnResult> fwd, bwd;
      const MatchConstraint c = temporalConstraint(cfg_.match);
      matcher_->nn(prevLeft_, left, c, false, fwd);
      if (cfg_.match.mutualCheck) matcher_->nn(left, prevLeft_, c, true, bwd);
      const auto tm = filterMatches(fwd, cfg_.match.mutualCheck ? &bwd : nullptr, cfg_.match);
      stats_.temporalMatches = static_cast<int>(tm.size());
      corr.reserve(tm.size());
      for (const Match& m : tm) {
        const Eigen::Vector3d& P = prevPts_[m.query];
        if (!std::isfinite(P.z())) continue;
        const Keypoint& k = left.kps[m.train];
        corr.push_back({P, Eigen::Vector2d(k.x, k.y), static_cast<float>(1 << k.octave)});
      }
    }
    stats_.correspondences = static_cast<int>(corr.size());

    PoseResult pr;
    {
      ScopedTimer t(timer, "pose");
      const unsigned seed = cfg_.pose.seed + static_cast<unsigned>(pair.index);
      pr = cfg_.ransac == Backend::OpenCV ? estimatePoseOpenCv(corr, cal_, cfg_.pose, timer)
                                          : estimatePoseRansac(corr, cal_, cfg_.pose, seed, *scorer_, timer);
    }
    stats_.inliers = pr.inliers;
    stats_.hypotheses = pr.hypotheses;
    stats_.rmsPx = pr.rmsPx;
    stats_.poseOk = pr.ok && pr.T_cur_prev.translation().norm() < kMaxTranslationPerFrame;

    if (stats_.poseOk) {
      lastMotion_ = pr.T_cur_prev;
    } else {
      ++failures_;
      VO_WARN("frame %zu: pose failed (corr=%d inliers=%d), using constant velocity", pair.index,
              stats_.correspondences, pr.inliers);
    }
    // T_w_cur = T_w_prev * T_prev_cur
    traj_.push_back(traj_.back() * lastMotion_.inverse());
  }

  prevLeft_ = std::move(left);
  prevPts_ = std::move(pts);
  havePrev_ = true;
}

}  // namespace vo
