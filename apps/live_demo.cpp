// live_demo: interactive visual-odometry demo with an on-screen trajectory and live timings.
//
// Two input modes:
//   1. Webcam / video (MONOCULAR):  live_demo                      (laptop camera 0)
//                                   live_demo --camera 1           (another camera)
//                                   live_demo --laptop / --phone   (pick by name; phone = Phone Link
//                                                                   "connected camera")
//                                   live_demo --list-cameras       (names and indices, then exit)
//                                   live_demo --video clip.mp4     (recorded video)
//      One camera gives no depth, so the path has the right SHAPE but unknown SCALE.
//      The feature extraction and matching are exactly the project's CPU/CUDA stages.
//   2. Stereo replay (the real project pipeline, metric scale, ground truth shown):
//                                   live_demo --root C:\data\kitti\dataset --seq 0
//
// Options:
//   --backend B      cuda | cpu (all threads) | cpu1 (one thread)         [cuda]
//   --width W --height H   requested camera resolution                    [1280 x 720]
//   --fov DEG        horizontal field of view used to guess focal length  [70]
//   --calib FILE     OpenCV calibration YAML (camera_matrix, distortion_coefficients),
//                    e.g. written by opencv_interactive-calibration.exe; overrides --fov
//   --config FILE    VO parameters (configs/default.yaml format)
//   --frames N       stop after N frames (0 = run until quit)               [0]
//   --record FILE    write the demo window to an .avi (MJPG) video
//   --out DIR        webcam/video: at exit save the path (traj_est.txt, path.csv, path.png)
//   --realtime       video file: play at the recorded frame rate like a live camera
//                    (frames are dropped if processing falls behind)
//   --progress       print one "@live" line per frame (used by the web dashboard)
//   --preview FILE   keep FILE (JPEG) updated with the annotated camera view
//   --stop-file F    stop cleanly (saving --out) when file F appears
//   --video URL      also accepts a network stream, e.g. a phone camera app:
//                    http://192.168.1.5:8080/video  or  rtsp://...
//   --snapshot FILE  save the last demo window image as PNG at exit
//   --headless       no window; print a timing summary at the end (for testing)
//   --verbose        print per-frame stage times
//   --no-gt          stereo replay: hide ground truth; show only the path the cameras measured
//                    (ground truth is never used by the pipeline, only for this comparison)
//
// Keys: g = switch backend (GPU -> CPU all threads -> CPU 1 thread)
//       r = reset    space = pause    s = save screenshot    q / Esc = quit
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#endif
#include <cctype>

#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "vo/backend.hpp"
#include "vo/core/config.hpp"
#include "vo/core/timer.hpp"
#include "vo/geometry.hpp"
#include "vo/io/kitti.hpp"
#include "vo/pipeline.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace vo;

namespace {

// ------------------------------------------------------------------ arguments
struct Args {
  int camera = 0;
  std::string cameraApi = "auto";  // auto | msmf
  bool phone = false;              // pick the phone camera (Phone Link) by name
  bool laptop = false;             // pick the laptop's own camera by name
  bool listCams = false;           // print the cameras and exit
  std::string video, root, calib, config, record, snapshot;
  int seq = 0;
  std::string backend = "cuda";
  int width = 1280, height = 720;
  double fov = 70.0;
  int frames = 0;
  bool headless = false;
  bool verbose = false;
  bool noGt = false;
  bool realtime = false;
  std::string out;
  // Dashboard integration
  bool progress = false;    // print "@live ..." lines (one per frame) on stdout
  std::string preview;      // write the annotated camera view to this JPEG ~6 times per second
  std::string stopFile;     // finish cleanly (and save --out) once this file exists
};

[[noreturn]] void usage(const std::string& msg) {
  std::fprintf(stderr, "error: %s\nSee the header of apps/live_demo.cpp for options.\n", msg.c_str());
  std::exit(2);
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) usage("missing value for " + k);
      return argv[++i];
    };
    if (k == "--camera") a.camera = std::stoi(val());
    else if (k == "--camera-api") a.cameraApi = val();
    else if (k == "--phone") a.phone = true;
    else if (k == "--laptop") a.laptop = true;
    else if (k == "--list-cameras") a.listCams = true;
    else if (k == "--video") a.video = val();
    else if (k == "--root") a.root = val();
    else if (k == "--seq") a.seq = std::stoi(val());
    else if (k == "--backend") a.backend = val();
    else if (k == "--width") a.width = std::stoi(val());
    else if (k == "--height") a.height = std::stoi(val());
    else if (k == "--fov") a.fov = std::stod(val());
    else if (k == "--calib") a.calib = val();
    else if (k == "--config") a.config = val();
    else if (k == "--frames") a.frames = std::stoi(val());
    else if (k == "--record") a.record = val();
    else if (k == "--snapshot") a.snapshot = val();
    else if (k == "--headless") a.headless = true;
    else if (k == "--verbose") a.verbose = true;
    else if (k == "--no-gt") a.noGt = true;
    else if (k == "--realtime") a.realtime = true;
    else if (k == "--out") a.out = val();
    else if (k == "--progress") a.progress = true;
    else if (k == "--preview") a.preview = val();
    else if (k == "--stop-file") a.stopFile = val();
    else if (k == "-h" || k == "--help") usage("help requested");
    else usage("unknown option " + k);
  }
  return a;
}

// ------------------------------------------------------------------ backends
// The demo can switch between these at run time. CPU and CUDA give bit-identical
// features (enforced by the unit tests), so switching does not disturb tracking.
struct BackendChoice {
  std::string key;    // "cuda" | "cpu" | "cpu1"
  std::string label;  // shown on screen
  Backend kind;
  int threads;
};

std::vector<BackendChoice> availableBackends() {
  const int n = std::max(1u, std::thread::hardware_concurrency());
  std::vector<BackendChoice> v;
  if (cudaAvailable()) {
    std::string gpu = cudaDeviceSummary();
    const auto cut = gpu.find_first_of("|,(");
    if (cut != std::string::npos) gpu = gpu.substr(0, cut);
    while (!gpu.empty() && gpu.back() == ' ') gpu.pop_back();
    v.push_back({"cuda", "GPU: CUDA on " + gpu, Backend::Cuda, n});
  }
  v.push_back({"cpu", "CPU: own code, " + std::to_string(n) + " threads", Backend::Cpu, n});
  v.push_back({"cpu1", "CPU: own code, 1 thread", Backend::Cpu, 1});
  return v;
}

int findBackend(const std::vector<BackendChoice>& v, const std::string& key) {
  for (std::size_t i = 0; i < v.size(); ++i)
    if (v[i].key == key) return static_cast<int>(i);
  std::fprintf(stderr, "[warn] backend '%s' not available, using '%s'\n", key.c_str(), v[0].key.c_str());
  return 0;
}

struct Engine {
  std::unique_ptr<IFeatureExtractor> extractor;
  std::unique_ptr<IMatcher> matcher;
};

Engine makeEngine(const BackendChoice& b, const FeatureParams& fp) {
  Engine e;
  if (b.kind == Backend::Cuda) {
    e.extractor = makeCudaExtractor(fp);
    e.matcher = makeCudaMatcher();
  } else {
    e.extractor = makeCpuExtractor(fp, b.threads);
    e.matcher = makeCpuMatcher(b.threads);
  }
  return e;
}

// Runs the extractor twice on a random image so CUDA context creation and buffer
// allocation do not show up as a spike in the live timings.
void warmUp(Engine& e, int w, int h) {
  cv::Mat noise(h, w, CV_8UC1);
  cv::randu(noise, 0, 255);
  cv::GaussianBlur(noise, noise, cv::Size(5, 5), 1.5);
  Features f;
  for (int i = 0; i < 2; ++i) e.extractor->extract(noise, f, nullptr);
}

// ------------------------------------------------------------------ monocular tracker
// Keyframe-based monocular motion with simple loop closure.
//
// Odometry: match the current frame against the last keyframe. Once the image has moved
// enough, estimate the essential matrix and recover R and the translation DIRECTION. A
// single camera cannot measure scale, so each translation step gets length 1.
//
// Two guards against a path that "moves" while the camera is still or only shaking:
//  * the motion has to survive rotation compensation: after removing the estimated
//    rotation (H = K R K^-1), the points must still move by kMinTransParallaxPx. Hand shake
//    and turning are rotations, so they never add a translation step;
//  * the geometry must be well supported (inlier count and ratio, cheirality).
//
// Loop closure: every keyframe is stored. When a new keyframe looks like an old one (many
// mutual descriptor matches, consistent with a pure rotation, little image motion), the
// camera is back at that place: the accumulated drift between the two keyframes is spread
// along the loop so that the path closes.
class MonoTracker {
 public:
  struct Result {
    int matches = 0, inliers = 0;
    bool newPose = false;    // a keyframe pose was added this frame
    bool loopClosed = false; // ... and it closed a loop (earlier poses changed)
    std::string status = "starting";
    std::vector<std::pair<cv::Point2f, cv::Point2f>> flowIn, flowOut;
  };

  MonoTracker(double f, double cx, double cy, int imageWidth, const VoConfig& cfg) : cfg_(cfg) {
    K_ = (cv::Mat_<double>(3, 3) << f, 0, cx, 0, f, cy, 0, 0, 1);
    Ke_ << f, 0, cx, 0, f, cy, 0, 0, 1;
    loopMaxFlowPx_ = 0.08f * static_cast<float>(imageWidth);
    reset();
  }

  void reset() {
    haveKey_ = false;
    pose_ = Eigen::Isometry3d::Identity();
    path_.assign(1, Eigen::Vector3d::Zero());
    poses_.assign(1, pose_);
    poseFrames_.assign(1, frame_);
    kfs_.clear();
    loops_.clear();

    lastLoopPose_ = -1000;
  }

  const std::vector<Eigen::Vector3d>& path() const { return path_; }
  const Eigen::Isometry3d& pose() const { return pose_; }
  // Keyframe poses (camera-to-world) and the input frame index each was computed at.
  const std::vector<Eigen::Isometry3d>& poses() const { return poses_; }
  const std::vector<int>& poseFrames() const { return poseFrames_; }
  // Loop closures as (old keyframe pose index, new keyframe pose index).
  const std::vector<std::pair<int, int>>& loops() const { return loops_; }

  Result update(const Features& cur, IMatcher& matcher, StageTimer& timer, int frameIndex) {
    frame_ = frameIndex;
    if (poses_.size() == 1 && !haveKey_) poseFrames_[0] = frameIndex;
    Result r;
    if (!haveKey_) {
      setKey(cur);
      storeKeyframe(cur, 0);
      r.status = "first keyframe";
      return r;
    }
    std::vector<cv::Point2f> a, b;
    {
      ScopedTimer t(&timer, "match");
      matchPoints(key_, cur, matcher, a, b);
    }
    ScopedTimer t(&timer, "motion");
    r.matches = static_cast<int>(a.size());

    if (r.matches < kMinMatches) {
      for (std::size_t i = 0; i < a.size(); ++i) r.flowOut.emplace_back(a[i], b[i]);
      setKey(cur);
      r.status = "tracking lost - new keyframe (move slower / more texture)";
      return r;
    }
    const float medianFlow = median(flowOf(a, b));
    if (medianFlow < kMinParallaxPx) {
      for (std::size_t i = 0; i < a.size(); ++i) r.flowIn.emplace_back(a[i], b[i]);
      r.status = medianFlow < 2.f ? "still" : "waiting for motion (" + std::to_string(static_cast<int>(medianFlow)) + " px)";
      return r;
    }

    // Shake / turning first. A pure rotation makes the essential matrix degenerate (its
    // translation direction is then random), so test for it before: a rotation maps image
    // points by H = K R K^-1, so K^-1 H K must itself be (close to) a rotation. A camera that
    // moved in front of a flat wall also gives a homography, but not a rotation-like one.
    Eigen::Matrix3d Rrot;
    if (rotationOnlyMotion(a, b, Rrot)) {
      for (std::size_t i = 0; i < a.size(); ++i) r.flowIn.emplace_back(a[i], b[i]);
      Eigen::Isometry3d T_cur_key = Eigen::Isometry3d::Identity();
      T_cur_key.linear() = Rrot;
      pose_ = pose_ * T_cur_key.inverse();  // heading changes, position does not

      setKey(cur);
      r.status = "turning / shaking (rotation only)";
      return r;
    }

    cv::Mat mask;
    // USAC (SPRT + local optimisation) copes with low inlier ratios far faster than plain
    // RANSAC. 2 px threshold: level-1/2 keypoints are quantised to 2/4 px.
    cv::Mat E = cv::findEssentialMat(a, b, K_, cv::USAC_ACCURATE, 0.999, 2.0, mask);
    if (E.empty() || E.rows < 3) {
      setKey(cur);
      r.status = "no geometry - new keyframe";
      return r;
    }
    if (E.rows > 3) E = E.rowRange(0, 3).clone();  // several solutions: take the first
    const int ransacInliers = cv::countNonZero(mask);
    cv::Mat R, tv, unusedPts;
    // The short overload rejects points farther than 50 step-lengths; with small camera
    // steps (hand-held webcam, forward driving) that is most of the scene, so allow far points.
    r.inliers = cv::recoverPose(E, a, b, K_, R, tv, 1e4, mask, unusedPts);
    for (std::size_t i = 0; i < a.size(); ++i)
      (mask.at<uchar>(static_cast<int>(i)) ? r.flowIn : r.flowOut).emplace_back(a[i], b[i]);
    const bool weak = r.inliers < kMinInliers || r.inliers < kMinInlierRatio * r.matches ||
                      r.inliers < kMinCheiralRatio * ransacInliers;
    if (weak) {
      // Not trustworthy (moving objects, blur, repeated texture): add no motion, start over.
      setKey(cur);
      r.status = "uncertain motion (" + std::to_string(r.inliers) + "/" + std::to_string(r.matches) +
                 " consistent) - skipped";
      return r;
    }

    Eigen::Matrix3d Re;
    Eigen::Vector3d te;
    for (int i = 0; i < 3; ++i) {
      te(i) = tv.at<double>(i);
      for (int j = 0; j < 3; ++j) Re(i, j) = R.at<double>(i, j);
    }

    // Rotation compensation: how far do the inliers move once the rotation is removed?
    const Eigen::Matrix3d H = Ke_ * Re * Ke_.inverse();
    std::vector<float> res;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (!mask.at<uchar>(static_cast<int>(i))) continue;
      const Eigen::Vector3d w = H * Eigen::Vector3d(a[i].x, a[i].y, 1.0);
      res.push_back(static_cast<float>(std::hypot(w.x() / w.z() - b[i].x, w.y() / w.z() - b[i].y)));
    }
    const float transParallax = median(res);
    const bool rotationOnly = transParallax < kMinTransParallaxPx;


    Eigen::Isometry3d T_cur_key = Eigen::Isometry3d::Identity();
    T_cur_key.linear() = Re;
    T_cur_key.translation() = rotationOnly ? Eigen::Vector3d::Zero() : te;
    pose_ = pose_ * T_cur_key.inverse();
    path_.push_back(pose_.translation());
    poses_.push_back(pose_);
    poseFrames_.push_back(frame_);
    r.newPose = true;
    r.status = rotationOnly ? "turning (rotation only)" : "moving";
    setKey(cur);
    const int idx = static_cast<int>(poses_.size()) - 1;
    storeKeyframe(cur, idx);
    {
      ScopedTimer tl(&timer, "loop");
      if (tryLoopClosure(cur, matcher, idx)) {
        r.loopClosed = true;
        r.status = "loop closed with keyframe " + std::to_string(loops_.back().first) + " - path corrected";
      }
    }
    return r;
  }

 private:
  static constexpr int kMinMatches = 30;
  static constexpr int kMinInliers = 30;
  static constexpr double kMinInlierRatio = 0.35;   // of the descriptor matches
  static constexpr double kMinCheiralRatio = 0.7;   // of the RANSAC inliers, in front of both cameras
  static constexpr float kMinParallaxPx = 12.f;     // raw image motion before a new keyframe is tried
  static constexpr float kMinTransParallaxPx = 6.f; // motion left after removing the rotation

  // loop closure
  static constexpr int kLoopMinGap = 15;            // keyframes between the two ends of a loop
  static constexpr int kLoopCooldown = 10;          // keyframes after a closure before the next
  static constexpr int kLoopCandidates = 4;         // old keyframes checked per new keyframe
  static constexpr int kLoopMinMatches = 80;
  static constexpr int kLoopMinInliers = 60;
  static constexpr double kLoopMinInlierRatio = 0.5;

  struct Keyframe {
    Features f;
    int pose;  // index into poses_
  };

  static std::vector<float> flowOf(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b) {
    std::vector<float> d(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) d[i] = std::hypot(b[i].x - a[i].x, b[i].y - a[i].y);
    return d;
  }
  static float median(std::vector<float> v) {
    if (v.empty()) return 0.f;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
  }

  // Rotation R (p_cur = R p_old) from a homography that is rotation-like. Returns false when
  // the motion is not explained by a rotation alone.
  bool rotationFromHomography(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b, double thresholdPx,
                              Eigen::Matrix3d& R, cv::Mat& mask, double minSvRatio) const {
    cv::Mat Hm = cv::findHomography(a, b, cv::USAC_MAGSAC, thresholdPx, mask);
    if (Hm.empty()) return false;
    Eigen::Matrix3d He;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) He(i, j) = Hm.at<double>(i, j);
    const Eigen::Matrix3d M = Ke_.inverse() * He * Ke_;  // ~ s * R for a pure rotation
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const auto sv = svd.singularValues();
    if (sv(0) <= 0 || sv(2) / sv(0) < minSvRatio) return false;
    R = svd.matrixU() * svd.matrixV().transpose();
    if (R.determinant() < 0) R = -R;
    return true;
  }

  // True if the keyframe -> current motion is a rotation (turning, hand shake): most matches
  // agree with x_cur ~ K R K^-1 x_old within a few pixels.
  bool rotationOnlyMotion(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b,
                          Eigen::Matrix3d& R) const {
    cv::Mat mask;
    if (!rotationFromHomography(a, b, 3.0, R, mask, 0.9)) return false;
    const Eigen::Matrix3d Hr = Ke_ * R * Ke_.inverse();
    int agree = 0;
    std::vector<float> res;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const Eigen::Vector3d w = Hr * Eigen::Vector3d(a[i].x, a[i].y, 1.0);
      const float e = static_cast<float>(std::hypot(w.x() / w.z() - b[i].x, w.y() / w.z() - b[i].y));
      res.push_back(e);
      if (e < 4.f) ++agree;
    }
    return agree >= 0.6 * a.size() && median(res) < 2.5f;
  }

  void matchPoints(const Features& from, const Features& to, IMatcher& matcher, std::vector<cv::Point2f>& a,
                   std::vector<cv::Point2f>& b) const {
    std::vector<NnResult> fwd, bwd;
    const MatchConstraint c = temporalConstraint(cfg_.match);
    matcher.nn(from, to, c, false, fwd);
    if (cfg_.match.mutualCheck) matcher.nn(to, from, c, true, bwd);
    const auto matches = filterMatches(fwd, cfg_.match.mutualCheck ? &bwd : nullptr, cfg_.match);
    a.clear();
    b.clear();

    for (const auto& m : matches) {
      a.emplace_back(from.kps[m.query].x, from.kps[m.query].y);
      b.emplace_back(to.kps[m.train].x, to.kps[m.train].y);

    }
  }

  void setKey(const Features& f) {
    // Deep copy: cv::Mat assignment shares memory, and the extractor reuses the caller's
    // descriptor buffer for the next frame, which would silently overwrite the keyframe.
    key_.kps = f.kps;
    key_.desc = f.desc.clone();
    haveKey_ = true;
  }
  void storeKeyframe(const Features& f, int poseIndex) {
    Keyframe k;
    k.f.kps = f.kps;
    k.f.desc = f.desc.clone();
    k.pose = poseIndex;
    kfs_.push_back(std::move(k));
  }

  // Checks the newest keyframe against a few old ones (nearest in the current path estimate,
  // plus one in rotation so every old keyframe is eventually tried). On a verified revisit,
  // corrects the poses between the two and returns true.
  bool tryLoopClosure(const Features& cur, IMatcher& matcher, int idx) {
    if (idx - lastLoopPose_ < kLoopCooldown) return false;
    std::vector<int> cands;  // indices into kfs_
    std::vector<std::pair<double, int>> byDist;
    for (int i = 0; i < static_cast<int>(kfs_.size()); ++i)
      if (idx - kfs_[i].pose >= kLoopMinGap)
        byDist.emplace_back((path_[kfs_[i].pose] - path_[idx]).norm(), i);
    if (byDist.empty()) return false;
    std::sort(byDist.begin(), byDist.end());
    for (int i = 0; i < std::min<int>(kLoopCandidates - 1, static_cast<int>(byDist.size())); ++i)
      cands.push_back(byDist[i].second);
    cands.push_back(byDist[(rr_++) % byDist.size()].second);

    int best = -1, bestInliers = 0;
    Eigen::Matrix3d bestR;
    for (int c : cands) {
      std::vector<cv::Point2f> a, b;
      matchPoints(kfs_[c].f, cur, matcher, a, b);
      if (static_cast<int>(a.size()) < kLoopMinMatches) continue;
      if (median(flowOf(a, b)) > loopMaxFlowPx_) continue;  // seen from too far away / too different
      // Back at the same place = the two views differ by a rotation only: x_cur ~ K R K^-1 x_old.
      // A real revisit is close to a rotation; a homography from a plane seen elsewhere is not.
      cv::Mat mask;
      Eigen::Matrix3d Rn;
      if (!rotationFromHomography(a, b, 3.0, Rn, mask, 0.8)) continue;
      const int inl = cv::countNonZero(mask);
      if (inl < kLoopMinInliers || inl < kLoopMinInlierRatio * a.size() || inl <= bestInliers) continue;
      best = c, bestInliers = inl, bestR = Rn;
    }
    if (best < 0) return false;

    const int i0 = kfs_[best].pose;
    // Target for the newest pose: same position as the old keyframe, rotated by bestR.
    // p_cur = R p_old  =>  T_world_cur = T_world_old * T_old_cur, with T_old_cur rotation R^T.
    Eigen::Isometry3d target = poses_[i0];
    target.linear() = poses_[i0].linear() * bestR.transpose();
    distributeCorrection(i0, idx, target);
    loops_.emplace_back(i0, idx);
    lastLoopPose_ = idx;
    return true;
  }

  // Spreads the error between poses_[n] and `target` over poses i0+1 .. n: each step of the
  // loop is rotated by a growing share of the rotation error, then the remaining position
  // error is added linearly. A simple stand-in for pose-graph optimisation.
  void distributeCorrection(int i0, int n, const Eigen::Isometry3d& target) {
    const Eigen::Quaterniond dq(target.linear() * poses_[n].linear().transpose());
    const Eigen::Quaterniond I = Eigen::Quaterniond::Identity();
    std::vector<Eigen::Isometry3d> out(poses_.begin() + i0, poses_.begin() + n + 1);
    for (int j = i0 + 1; j <= n; ++j) {
      const double alpha = static_cast<double>(j - i0) / (n - i0);
      const Eigen::Matrix3d Rc = I.slerp(alpha, dq).toRotationMatrix();
      Eigen::Isometry3d& p = out[j - i0];
      p.translation() = out[j - i0 - 1].translation() + Rc * (poses_[j].translation() - poses_[j - 1].translation());
      p.linear() = Rc * poses_[j].linear();
    }
    const Eigen::Vector3d err = target.translation() - out.back().translation();
    for (int j = i0 + 1; j <= n; ++j) {
      const double alpha = static_cast<double>(j - i0) / (n - i0);
      out[j - i0].translation() += alpha * err;
    }
    for (int j = i0 + 1; j <= n; ++j) {
      poses_[j] = out[j - i0];
      path_[j] = poses_[j].translation();
    }
    pose_ = poses_[n];
  }

  VoConfig cfg_;
  cv::Mat K_;
  Eigen::Matrix3d Ke_;
  float loopMaxFlowPx_ = 100.f;
  bool haveKey_ = false;
  Features key_;
  Eigen::Isometry3d pose_;
  std::vector<Eigen::Vector3d> path_;
  std::vector<Eigen::Isometry3d> poses_;
  std::vector<int> poseFrames_;
  std::vector<Keyframe> kfs_;
  std::vector<std::pair<int, int>> loops_;

  int lastLoopPose_ = -1000;
  std::size_t rr_ = 0;
  int frame_ = 0;
};
void drawTrajectory(cv::Mat& panel, const std::vector<Eigen::Vector3d>& est,
                    const std::vector<Eigen::Vector3d>& gt, const Eigen::Isometry3d& pose,
                    const std::string& title, const std::string& unit);

// Writes the monocular path: traj_est.txt (KITTI 3x4 format, keyframes), path.csv
// (frame, time, x, y, z) and path.png (top-down plot). Units are arbitrary (no scale).
void saveMonoPath(const std::string& dir, const MonoTracker& tr, const std::vector<double>& frameTime,
                  const std::string& source) {
  fs::create_directories(dir);
  writeKittiPoses(fs::path(dir) / "traj_est.txt", tr.poses());
  {
    std::FILE* f = std::fopen((fs::path(dir) / "path.csv").string().c_str(), "w");
    if (f) {
      std::fprintf(f, "frame,time_s,x,y,z\n");
      for (std::size_t i = 0; i < tr.poses().size(); ++i) {
        const auto& t = tr.poses()[i].translation();
        const int fr = tr.poseFrames()[i];
        const double ts = fr < static_cast<int>(frameTime.size()) ? frameTime[fr] : 0.0;
        std::fprintf(f, "%d,%.3f,%.6f,%.6f,%.6f\n", fr, ts, t.x(), t.y(), t.z());
      }
      std::fclose(f);
    }
  }
  cv::Mat big(900, 900, CV_8UC3);
  drawTrajectory(big, tr.path(), {}, tr.pose(), "Camera path from " + source + " (monocular, no GPS)", "units");
  cv::imwrite((fs::path(dir) / "path.png").string(), big);
  std::printf("saved path (%zu keyframes) to %s\\{traj_est.txt, path.csv, path.png}\n", tr.poses().size(),
              dir.c_str());
}

// ------------------------------------------------------------------ drawing
const cv::Scalar kOctaveColor[3] = {{80, 220, 80}, {0, 220, 255}, {255, 80, 255}};

void drawFeatures(cv::Mat& img, const Features& f, double s) {
  for (const auto& k : f.kps) {
    const cv::Point p(cvRound(k.x * s), cvRound(k.y * s));
    cv::circle(img, p, 2 + k.octave, kOctaveColor[std::min(k.octave, 2)], 1, cv::LINE_AA);
  }
}

void drawFlow(cv::Mat& img, const MonoTracker::Result& r, double s) {
  for (const auto& [a, b] : r.flowOut)
    cv::line(img, a * s, b * s, cv::Scalar(60, 60, 230), 1, cv::LINE_AA);
  for (const auto& [a, b] : r.flowIn)
    cv::line(img, a * s, b * s, cv::Scalar(80, 255, 80), 1, cv::LINE_AA);
}

// Top-down (x right, z forward) view of the camera path, auto-scaled to fit.
void drawTrajectory(cv::Mat& panel, const std::vector<Eigen::Vector3d>& est,
                    const std::vector<Eigen::Vector3d>& gt, const Eigen::Isometry3d& pose,
                    const std::string& title, const std::string& unit) {
  panel.setTo(cv::Scalar(30, 30, 30));
  const int W = panel.cols, H = panel.rows, m = 30;
  double minx = 0, maxx = 0, minz = 0, maxz = 0;
  auto grow = [&](const Eigen::Vector3d& p) {
    minx = std::min(minx, p.x()); maxx = std::max(maxx, p.x());
    minz = std::min(minz, p.z()); maxz = std::max(maxz, p.z());
  };
  for (const auto& p : est) grow(p);
  for (const auto& p : gt) grow(p);
  const double span = std::max({maxx - minx, maxz - minz, 1.0});
  const double s = (std::min(W, H) - 2.0 * m) / span;
  const double ox = m + (W - 2.0 * m - (maxx - minx) * s) / 2.0;
  const double oz = m + (H - 2.0 * m - (maxz - minz) * s) / 2.0;
  auto px = [&](const Eigen::Vector3d& p) {
    return cv::Point(cvRound(ox + (p.x() - minx) * s), cvRound(H - oz - (p.z() - minz) * s));
  };

  for (std::size_t i = 1; i < gt.size(); ++i)
    cv::line(panel, px(gt[i - 1]), px(gt[i]), cv::Scalar(150, 150, 150), 2, cv::LINE_AA);
  for (std::size_t i = 1; i < est.size(); ++i)
    cv::line(panel, px(est[i - 1]), px(est[i]), cv::Scalar(0, 170, 255), 2, cv::LINE_AA);
  if (!est.empty()) {
    cv::circle(panel, px(est.front()), 6, cv::Scalar(80, 220, 80), 2, cv::LINE_AA);  // start
    const Eigen::Vector3d fwd = pose.linear() * Eigen::Vector3d(0, 0, 1);
    const cv::Point c = px(est.back());
    const cv::Point tip(c.x + cvRound(fwd.x() * 25), c.y - cvRound(fwd.z() * 25));
    cv::arrowedLine(panel, c, tip, cv::Scalar(255, 255, 255), 2, cv::LINE_AA, 0, 0.35);
    cv::circle(panel, c, 5, cv::Scalar(0, 170, 255), cv::FILLED, cv::LINE_AA);
  }

  cv::putText(panel, title, {10, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 255}, 1, cv::LINE_AA);
  cv::putText(panel, "green ring = start, orange = estimated" + std::string(gt.empty() ? "" : ", grey = ground truth"),
              {10, H - 30}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {200, 200, 200}, 1, cv::LINE_AA);
  char buf[96];
  std::snprintf(buf, sizeof(buf), "view width %.1f %s (top-down, x-z)", span, unit.c_str());
  cv::putText(panel, buf, {10, H - 10}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {200, 200, 200}, 1, cv::LINE_AA);
}

struct Hud {
  std::vector<std::pair<std::string, cv::Scalar>> lines;
  void add(const std::string& s, cv::Scalar c = {235, 235, 235}) { lines.emplace_back(s, c); }
};

void drawHud(cv::Mat& area, const Hud& h) {
  area.setTo(cv::Scalar(20, 20, 20));
  int y = 24;
  for (const auto& [s, c] : h.lines) {
    cv::putText(area, s, {12, y}, cv::FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv::LINE_AA);
    y += 22;
  }
}

// Exponential moving average so the on-screen numbers are readable.
struct Ema {
  double v = -1;
  double update(double x, double a = 0.1) { return v = (v < 0 ? x : (1 - a) * v + a * x); }
};

std::string fmtMs(double ms) {
  char b[32];
  std::snprintf(b, sizeof(b), "%.1f ms", ms);
  return b;
}

std::string timestampName() {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
#if defined(_WIN32)
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  char b[32];
  std::strftime(b, sizeof(b), "%Y%m%d_%H%M%S", &tm);
  return b;
}

// Builds the window: [image | trajectory] on top of a text bar under the image.
constexpr int kImageWidth = 800, kHudHeight = 176;

cv::Mat compose(const cv::Mat& img, const cv::Mat& traj, const Hud& hud) {
  const int h = std::max(img.rows + kHudHeight, traj.rows);
  cv::Mat canvas(h, img.cols + traj.cols, CV_8UC3, cv::Scalar(20, 20, 20));
  img.copyTo(canvas(cv::Rect(0, 0, img.cols, img.rows)));
  cv::Mat hudArea = canvas(cv::Rect(0, img.rows, img.cols, h - img.rows));
  drawHud(hudArea, hud);
  traj.copyTo(canvas(cv::Rect(img.cols, 0, traj.cols, traj.rows)));
  return canvas;
}

// Shared window / recording / key handling.
class Window {
 public:
  Window(const Args& a) : headless_(a.headless), recordPath_(a.record), snapshot_(a.snapshot) {
    if (!headless_) cv::namedWindow(kName, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
  }
  // Returns the key pressed (or -1).
  int show(const cv::Mat& canvas, bool paused) {
    last_ = canvas;
    if (!recordPath_.empty()) {
      if (!writer_.isOpened()) {
        writer_.open(recordPath_, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, canvas.size());
        if (!writer_.isOpened()) {
          std::fprintf(stderr, "[warn] could not open %s for recording\n", recordPath_.c_str());
          recordPath_.clear();
        }
      }
      if (writer_.isOpened()) writer_.write(canvas);
    }
    if (headless_) return -1;
    if (!sized_) {
      cv::resizeWindow(kName, canvas.cols, canvas.rows);
      sized_ = true;
    }
    cv::imshow(kName, canvas);
    const int k = cv::waitKey(paused ? 30 : 1);
    if (k == 's' || k == 'S') screenshot();
    if (cv::getWindowProperty(kName, cv::WND_PROP_VISIBLE) < 1) return 'q';  // closed with X
    return k;
  }
  ~Window() {
    if (!snapshot_.empty() && !last_.empty()) {
      cv::imwrite(snapshot_, last_);
      std::printf("saved %s\n", snapshot_.c_str());
    }
  }
  void screenshot() {
    fs::create_directories("results");
    const std::string p = "results/demo_" + timestampName() + ".png";
    cv::imwrite(p, last_);
    std::printf("saved %s\n", p.c_str());
  }

 private:
  static constexpr const char* kName = "CUDA Visual Odometry - live demo";
  bool headless_;
  bool sized_ = false;
  std::string recordPath_, snapshot_;
  cv::VideoWriter writer_;
  cv::Mat last_;
};

bool isQuit(int k) { return k == 'q' || k == 'Q' || k == 27; }

// Per-backend running averages, printed at exit.
struct Summary {
  struct Acc { int n = 0; double total = 0, feat = 0, match = 0; };
  std::map<std::string, Acc> acc;
  void add(const std::string& label, double total, double feat, double match) {
    auto& a = acc[label];
    ++a.n; a.total += total; a.feat += feat; a.match += match;
  }
  void print() const {
    std::printf("\n%-44s %7s %12s %12s %12s %9s\n", "backend", "frames", "features ms", "match ms",
                "total ms", "max FPS");
    for (const auto& [k, a] : acc) {
      if (a.n == 0) continue;
      const double t = a.total / a.n;
      std::printf("%-44s %7d %12.2f %12.2f %12.2f %9.0f\n", k.c_str(), a.n, a.feat / a.n,
                  a.match / a.n, t, 1000.0 / t);
    }
  }
};

double stage(const StageTimer& t, const char* name) {
  const auto& f = t.frames().back();
  const auto it = f.find(name);
  return it == f.end() ? 0.0 : it->second;
}

// Frames as 8-bit BGR or grey: some cameras, streams and image files deliver BGRA or 16-bit.
void toBgr(cv::Mat& frame) {
  if (frame.depth() == CV_16U) frame.convertTo(frame, CV_8U, 1.0 / 256);
  if (frame.channels() == 4) cv::cvtColor(frame, frame, cv::COLOR_BGRA2BGR);
}
// Bounding box of the picture inside a frame padded with black bars (rows/columns whose
// brightest pixel is near black). Returns the full frame when there are no clear bars.
cv::Rect contentRect(const cv::Mat& frame) {
  cv::Mat g;
  if (frame.channels() == 3) cv::cvtColor(frame, g, cv::COLOR_BGR2GRAY);
  else g = frame;
  cv::Mat colMax, rowMax;
  cv::reduce(g, colMax, 0, cv::REDUCE_MAX);
  cv::reduce(g, rowMax, 1, cv::REDUCE_MAX);
  auto span = [](const cv::Mat& v, int n) {
    const uchar* p = v.ptr<uchar>();
    int lo = 0, hi = n - 1;
    while (lo < n && p[lo] < 24) ++lo;
    while (hi > lo && p[hi] < 24) --hi;
    return std::make_pair(lo, hi);
  };
  auto [x0, x1] = span(colMax, g.cols);
  auto [y0, y1] = span(rowMax.t(), g.rows);
  const cv::Rect full(0, 0, frame.cols, frame.rows);
  if (x1 <= x0 || y1 <= y0) return full;
  cv::Rect r(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
  // Only crop real bars: at least 5% removed and a sensible picture left.
  if (r.area() > 0.95 * full.area() || r.width < 160 || r.height < 160) return full;
  r.width &= ~1;  // even sizes
  r.height &= ~1;
  return r;
}

// ------------------------------------------------------------------ camera discovery
// Camera names in Media Foundation order, which is the order OpenCV's MSMF backend uses
// for camera indices. A phone shared through Windows Phone Link ("connected camera")
// shows up here under the phone's name.
std::vector<std::string> listCameras() {
  std::vector<std::string> names;
#if defined(_WIN32)
  const HRESULT co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  if (SUCCEEDED(MFStartup(MF_VERSION))) {
    IMFAttributes* attr = nullptr;
    if (SUCCEEDED(MFCreateAttributes(&attr, 1)) &&
        SUCCEEDED(attr->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID))) {
      IMFActivate** devs = nullptr;
      UINT32 n = 0;
      if (SUCCEEDED(MFEnumDeviceSources(attr, &devs, &n))) {
        for (UINT32 i = 0; i < n; ++i) {
          std::string name = "camera " + std::to_string(i);
          WCHAR* w = nullptr;
          UINT32 len = 0;
          if (SUCCEEDED(devs[i]->GetAllocatedString(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &w, &len))) {
            const int bytes = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
            if (bytes > 1) {
              name.assign(static_cast<std::size_t>(bytes - 1), '\0');
              WideCharToMultiByte(CP_UTF8, 0, w, -1, name.data(), bytes, nullptr, nullptr);
            }
            CoTaskMemFree(w);
          }
          names.push_back(name);
          devs[i]->Release();
        }
        CoTaskMemFree(devs);
      }
    }
    if (attr) attr->Release();
    MFShutdown();
  }
  if (SUCCEEDED(co)) CoUninitialize();
#endif
  return names;
}

std::string lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}
bool looksLikePhone(const std::string& name) {
  const std::string n = lower(name);
  for (const char* k : {"phone", "link", "connected", "mobile", "android", "iphone", "galaxy", "samsung", "pixel",
                        "oneplus", "redmi", "xiaomi", "poco", "vivo", "oppo", "realme", "motorola", "moto ", "nokia",
                        "nothing", "iqoo", "droidcam", "iriun", "camo", "virtual"})
    if (n.find(k) != std::string::npos) return true;
  return false;
}
bool looksLikeInfrared(const std::string& name) {
  const std::string n = " " + lower(name) + " ";
  return n.find(" ir ") != std::string::npos || n.find("infrared") != std::string::npos ||
         n.find("ir camera") != std::string::npos;
}

// Index of the phone camera: the first device whose name looks like a phone; otherwise the
// first non-infrared camera after the built-in one. -1 if there is none.
int findPhoneCamera(const std::vector<std::string>& cams) {
  for (std::size_t i = 0; i < cams.size(); ++i)
    if (looksLikePhone(cams[i])) return static_cast<int>(i);
  for (std::size_t i = 1; i < cams.size(); ++i)
    if (!looksLikeInfrared(cams[i])) return static_cast<int>(i);
  return -1;
}
// Index of the laptop's own camera: the first device that is neither a phone nor infrared.
int findLaptopCamera(const std::vector<std::string>& cams) {
  for (std::size_t i = 0; i < cams.size(); ++i)
    if (!looksLikePhone(cams[i]) && !looksLikeInfrared(cams[i])) return static_cast<int>(i);
  return cams.empty() ? -1 : 0;
}

// ------------------------------------------------------------------ webcam / video mode
// api: "auto" (DirectShow, then Media Foundation) or "msmf" (indices from listCameras()).
cv::VideoCapture openCamera(int index, int w, int h, const std::string& api = "auto") {
  cv::VideoCapture cap;
  const std::vector<int> apis = api == "msmf" ? std::vector<int>{cv::CAP_MSMF}
                                              : std::vector<int>{cv::CAP_DSHOW, cv::CAP_MSMF, cv::CAP_ANY};
  for (int apiId : apis) {
    if (!cap.open(index, apiId)) continue;
    if (apiId == cv::CAP_DSHOW) cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, w);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, h);
    cv::Mat probe;
    if (cap.read(probe) && !probe.empty()) {
      std::printf("camera %d opened with %s at %dx%d\n", index, cap.getBackendName().c_str(),
                  probe.cols, probe.rows);
      return cap;
    }
    cap.release();
  }
  return cap;
}

int runMonocular(const Args& args, VoConfig cfg) {
  cv::VideoCapture cap;
  std::string sourceName;
  if (!args.video.empty()) {
    cap.open(args.video);
    sourceName = "video " + fs::path(args.video).filename().string();
  } else if (args.phone || args.laptop) {
    const auto cams = listCameras();
    const int idx = args.phone ? findPhoneCamera(cams) : findLaptopCamera(cams);
    if (idx < 0) {
      std::fprintf(stderr, "error: no %s camera found. Cameras Windows reports:%s\n",
                   args.phone ? "phone" : "laptop", cams.empty() ? " none" : "");
      for (std::size_t i = 0; i < cams.size(); ++i) std::fprintf(stderr, "  %zu: %s\n", i, cams[i].c_str());
      if (args.phone)
        std::fprintf(stderr,
                     "To use your phone: Windows Settings > Bluetooth & devices > Mobile devices > Manage devices,\n"
                     "turn on 'Use as a connected camera' for your phone (Phone Link), unlock the phone, and retry.\n");
      return 1;
    }
    cap = openCamera(idx, args.width, args.height, "msmf");
    sourceName = (args.phone ? "phone: " : "laptop: ") + cams[static_cast<std::size_t>(idx)];
  } else {
    cap = openCamera(args.camera, args.width, args.height, args.cameraApi);
    sourceName = "webcam " + std::to_string(args.camera);
  }
  if (!cap.isOpened()) {
    std::fprintf(stderr,
                 "error: could not open %s.\n"
                 "  - Close other apps using the camera (Teams, Zoom, browser tabs).\n"
                 "  - Windows Settings > Privacy & security > Camera: allow desktop apps.\n"
                 "  - Try --camera 1 if there is more than one camera.\n",
                 sourceName.c_str());
    return 1;
  }

  cv::Mat frame;
  if (!cap.read(frame) || frame.empty()) {
    std::fprintf(stderr, "error: no frames from %s\n", sourceName.c_str());
    return 1;
  }
  toBgr(frame);
  // Phone Link and some webcam apps send a portrait picture inside a landscape frame, padded
  // with black bars. Crop to the picture, or the lens model (and every motion) is wrong.
  const cv::Rect roi = contentRect(frame);
  const bool cropped = roi.width < frame.cols || roi.height < frame.rows;
  if (cropped) {
    std::printf("cropping black bars: using %dx%d of the %dx%d frame\n", roi.width, roi.height, frame.cols, frame.rows);
    frame = frame(roi).clone();
  }
  const int W = frame.cols, Hh = frame.rows;

  // Camera intrinsics: from a calibration file, or guessed from the field of view. The FOV is
  // taken along the image's long side, so it holds for portrait (phone) and landscape pictures.
  double f = 0.5 * std::max(W, Hh) / std::tan(args.fov * CV_PI / 360.0), cx = W / 2.0, cy = Hh / 2.0;
  cv::Mat map1, map2;
  std::string intrNote = "lens: guessed " + std::to_string(static_cast<int>(args.fov)) + " deg FOV";
  if (!args.calib.empty()) {
    cv::FileStorage fsCal(args.calib, cv::FileStorage::READ);
    cv::Mat Kc, dist;
    if (fsCal.isOpened()) {
      fsCal["camera_matrix"] >> Kc;
      fsCal["distortion_coefficients"] >> dist;
    }
    if (Kc.empty()) {
      std::fprintf(stderr, "[warn] no camera_matrix in %s; using FOV guess\n", args.calib.c_str());
    } else {
      Kc.convertTo(Kc, CV_64F);
      int cw = 0, ch = 0;
      fsCal["image_width"] >> cw;
      fsCal["image_height"] >> ch;
      if (cw > 0 && ch > 0 && (cw != W || ch != Hh)) {  // calibrated at another resolution
        Kc.row(0) *= static_cast<double>(W) / cw;
        Kc.row(1) *= static_cast<double>(Hh) / ch;
      }
      if (!dist.empty()) {
        cv::initUndistortRectifyMap(Kc, dist, cv::Mat(), Kc, cv::Size(W, Hh), CV_16SC2, map1, map2);
      }
      f = 0.5 * (Kc.at<double>(0, 0) + Kc.at<double>(1, 1));
      cx = Kc.at<double>(0, 2);
      cy = Kc.at<double>(1, 2);
      intrNote = "calibrated (" + fs::path(args.calib).filename().string() + ")";
    }
  }

  // Webcam-friendly feature settings (the defaults are tuned for KITTI).
  if (args.config.empty()) {
    cfg.feat.maxFeatures = 1500;
    cfg.feat.fastThreshold = 15;
  }

  auto backends = availableBackends();
  int bi = findBackend(backends, args.backend);
  std::map<int, Engine> engines;
  auto engine = [&](int i) -> Engine& {
    auto it = engines.find(i);
    if (it == engines.end()) {
      it = engines.emplace(i, makeEngine(backends[i], cfg.feat)).first;
      warmUp(it->second, W, Hh);
    }
    return it->second;
  };
  engine(bi);

  MonoTracker tracker(f, cx, cy, W, cfg);
  Window win(args);
  Summary summary;
  Ema emaFeat, emaMatch, emaMotion, emaTotal, emaCam;
  bool paused = false;
  auto lastFrameTime = Clock::now();
  const double s = static_cast<double>(kImageWidth) / W;
  cv::Mat trajPanel(std::max(cvRound(Hh * s) + kHudHeight, 480), std::max(cvRound(Hh * s) + kHudHeight, 480),
                    CV_8UC3);
  MonoTracker::Result res;
  Features cur;
  int n = 0;

  // Frame timing. A live camera hands us frames at its own pace; a video file is read as fast
  // as we can process unless --realtime, which replays it like a camera (dropping frames if late).
  const bool isFile = !args.video.empty() && args.video.find("://") == std::string::npos;
  double fps = cap.get(cv::CAP_PROP_FPS);
  if (!(fps > 1 && fps < 1000)) fps = 30;
  const bool pace = isFile && args.realtime;
  const auto runStart = Clock::now();
  auto playStart = runStart;
  auto secondsSince = [](Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
  };
  int frameNo = 0, dropped = 0;
  auto lastPreview = runStart;
  std::vector<double> frameTime(1, 0.0);  // seconds of each input frame (video time or wall clock)

  std::printf("Running. Keys: g = switch CPU/GPU, r = reset, space = pause, s = screenshot, q = quit\n");
  for (;;) {
    if (!paused) {
      if (n > 0) {
        if (pace) {  // skip frames whose time has already passed
          const int due = static_cast<int>(secondsSince(playStart) * fps);
          while (frameNo + 1 < due && cap.grab()) {
            ++frameNo;
            ++dropped;
          }
        }
        if (!cap.read(frame) || frame.empty()) break;  // end of video / stream
        toBgr(frame);
        if (cropped && frame.cols >= roi.x + roi.width && frame.rows >= roi.y + roi.height) frame = frame(roi).clone();
        ++frameNo;
        if (pace)
          std::this_thread::sleep_until(playStart + std::chrono::duration_cast<Clock::duration>(
                                                        std::chrono::duration<double>(frameNo / fps)));
      }
      frameTime.resize(frameNo + 1);
      frameTime[frameNo] = isFile ? frameNo / fps : secondsSince(runStart);
      const auto now = Clock::now();
      emaCam.update(1000.0 / std::max(1e-3, std::chrono::duration<double, std::milli>(now - lastFrameTime).count()));
      lastFrameTime = now;

      if (!map1.empty()) cv::remap(frame, frame, map1, map2, cv::INTER_LINEAR);
      cv::Mat gray;
      if (frame.channels() == 3) cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
      else gray = frame;

      StageTimer timer;
      timer.beginFrame();
      Engine& e = engine(bi);
      {
        ScopedTimer t(&timer, "features");
        e.extractor->extract(gray, cur, &timer);
      }
      res = tracker.update(cur, *e.matcher, timer, frameNo);
      timer.endFrame();

      const double tf = stage(timer, "features"), tm = stage(timer, "match"), tmo = stage(timer, "motion");
      emaFeat.update(tf);
      emaMatch.update(tm);
      emaMotion.update(tmo);
      emaTotal.update(tf + tm + tmo);
      if (args.verbose)
        std::printf("frame %d  features %.2f  match %.2f  motion %.2f  matches %d  %s\n", n, tf, tm, tmo,
                    res.matches, res.status.c_str());
      if (n > 0) summary.add(backends[bi].label, tf + tm + tmo, tf, tm);
      ++n;
      if (args.progress) {
        // @live frame time_s ms x y z keyframes features matches inliers backend status...
        const auto& p = tracker.pose().translation();
        std::printf("@live %d %.3f %.3f %.5f %.5f %.5f %zu %zu %d %d %s %s\n", frameNo, frameTime[frameNo],
                    tf + tm + tmo, p.x(), p.y(), p.z(), tracker.poses().size(), cur.size(), res.matches,
                    res.inliers, backends[bi].key.c_str(), res.status.c_str());
        if (res.loopClosed) {
          // Earlier points moved: send the whole corrected path, then the loop's two ends.
          std::printf("@path");
          for (const auto& q : tracker.path()) std::printf(" %.5f %.5f", q.x(), q.z());
          std::printf("\n@loop %d %d\n", tracker.loops().back().first, tracker.loops().back().second);
        }
        // The dashboard reads this pipe. If it has gone (closed or crashed), writing fails:
        // stop instead of running on headless and holding the camera.
        if (std::fflush(stdout) != 0 || std::ferror(stdout)) {
          std::fprintf(stderr, "progress reader has gone - stopping\n");
          break;
        }
      }
    }

    // ---- draw
    cv::Mat view;
    cv::resize(frame.channels() == 3 ? frame : [&] { cv::Mat c; cv::cvtColor(frame, c, cv::COLOR_GRAY2BGR); return c; }(),
               view, cv::Size(), s, s, cv::INTER_AREA);
    drawFlow(view, res, s);
    drawFeatures(view, cur, s);
    if (!args.preview.empty() && secondsSince(lastPreview) > 0.15) {
      // Write to a temp file and rename, so the dashboard never reads a half-written JPEG.
      const std::string tmp = args.preview + ".tmp.jpg";
      if (cv::imwrite(tmp, view, {cv::IMWRITE_JPEG_QUALITY, 80})) {
        std::error_code ec;
        fs::rename(tmp, args.preview, ec);  // may fail while the server is reading: skip this one
      }
      lastPreview = Clock::now();
    }

    Hud hud;
    hud.add(sourceName + " | monocular: true shape, unknown scale | " + intrNote, {180, 220, 255});
    hud.add(backends[bi].label + "      [g] to switch", {0, 220, 255});
    hud.add("features " + std::to_string(cur.size()) + "  matches " + std::to_string(res.matches) +
            "  inliers " + std::to_string(res.inliers) + "  loops " + std::to_string(tracker.loops().size()) +
            "  " + res.status);
    hud.add("feature extraction " + fmtMs(emaFeat.v) + "   matching " + fmtMs(emaMatch.v) +
            "   motion (OpenCV, CPU) " + fmtMs(emaMotion.v));
    char buf[160];
    std::snprintf(buf, sizeof(buf), "processing %.1f ms/frame  =  up to %.0f FPS      %s %.0f FPS   t = %.1f s%s",
                  emaTotal.v, 1000.0 / std::max(0.01, emaTotal.v), isFile && !pace ? "playing at" : "input",
                  emaCam.v, frameTime[frameNo],
                  dropped ? ("   dropped " + std::to_string(dropped)).c_str() : "");
    hud.add(buf, {120, 255, 120});
    hud.add("circles = features (green/yellow/pink = scale 1x/2x/4x)   lines = motion (green ok, red rejected)",
            {170, 170, 170});
    hud.add(paused ? "PAUSED - space to continue" : "[r] reset  [space] pause  [s] screenshot  [q] quit",
            {170, 170, 170});

    drawTrajectory(trajPanel, tracker.path(), {}, tracker.pose(), "Camera path (keyframes)", "units");
    const int k = win.show(compose(view, trajPanel, hud), paused);

    if (isQuit(k) || (args.frames > 0 && n >= args.frames)) break;
    if (!args.stopFile.empty() && fs::exists(args.stopFile)) break;  // stop requested by the dashboard
    if (k == 'g' || k == 'G') {
      bi = (bi + 1) % static_cast<int>(backends.size());
      engine(bi);
      emaFeat = emaMatch = emaMotion = emaTotal = Ema{};
      std::printf("backend -> %s\n", backends[bi].label.c_str());
    }
    if (k == 'r' || k == 'R') {
      tracker.reset();
      if (args.progress) std::printf("@path 0 0\n");
    }
    if (k == ' ') {
      paused = !paused;
      if (!paused && pace)  // resume the clock where the video stopped
        playStart = Clock::now() - std::chrono::duration_cast<Clock::duration>(
                                       std::chrono::duration<double>(frameNo / fps));
    }
  }
  summary.print();
  if (!args.out.empty()) saveMonoPath(args.out, tracker, frameTime, sourceName);
  return 0;
}

// ------------------------------------------------------------------ stereo replay mode
int runStereo(const Args& args, VoConfig cfg) {
  KittiDataset ds(args.root, args.seq);
  const auto backends = availableBackends();
  int bi = findBackend(backends, args.backend);

  std::vector<Eigen::Vector3d> gt;
  if (ds.hasGroundTruth() && !args.noGt) {
    const Pose T0inv = ds.groundTruth().front().inverse();
    for (const auto& p : ds.groundTruth()) gt.push_back((T0inv * p).translation());
  }

  std::unique_ptr<VoPipeline> pipe;
  auto restart = [&]() {
    cfg.features = cfg.matcher = cfg.ransac = backends[bi].kind;
    cfg.cpuThreads = backends[bi].threads;
    pipe = std::make_unique<VoPipeline>(cfg, ds.calib());
    std::printf("backend -> %s (%s)\n", backends[bi].label.c_str(), pipe->description().c_str());
  };
  restart();

  Window win(args);
  Summary summary;
  Ema e[6];
  bool paused = false;
  const double s = static_cast<double>(kImageWidth) / ds.calib().width;
  const int side = std::max(cvRound(ds.calib().height * s) + kHudHeight, 420);
  cv::Mat trajPanel(side, side, CV_8UC3);
  cv::Mat view;
  std::size_t i = 0, gtFrom = 0;
  int processed = 0;
  const char* names[5] = {"features", "stereo_match", "triangulate", "temporal_match", "pose"};

  std::printf("Running. Keys: g = switch CPU/GPU (restarts), r = restart, space = pause, s = screenshot, q = quit\n");
  for (;;) {
    if (!paused) {
      if (i >= ds.size()) break;
      const StereoPair pair = ds.loadPair(i);  // PNG decoding is not part of the timings
      StageTimer timer;
      timer.beginFrame();
      pipe->process(pair, &timer);
      timer.endFrame();
      double total = 0;
      for (int k = 0; k < 5; ++k) {
        const double v = stage(timer, names[k]);
        e[k].update(v);
        total += v;
      }
      e[5].update(total);
      if (pipe->trajectory().size() > 1)
        summary.add(backends[bi].label, total, stage(timer, "features"),
                    stage(timer, "stereo_match") + stage(timer, "temporal_match"));
      cv::Mat colour;
      cv::cvtColor(pair.left, colour, cv::COLOR_GRAY2BGR);
      cv::resize(colour, view, cv::Size(), s, s, cv::INTER_AREA);
      drawFeatures(view, pipe->lastLeftFeatures(), s);
      ++i;
      ++processed;
    }

    std::vector<Eigen::Vector3d> est;
    for (const auto& p : pipe->trajectory()) est.push_back(p.translation());
    // Ground truth from the frame where this run started, expressed relative to it.
    std::vector<Eigen::Vector3d> gtShown;
    if (!gt.empty()) {
      const Pose T0inv = ds.groundTruth()[gtFrom].inverse();
      for (std::size_t j = gtFrom; j < i && j < gt.size(); ++j)
        gtShown.push_back((T0inv * ds.groundTruth()[j]).translation());
    }
    const Pose cur = pipe->trajectory().empty() ? Pose::Identity() : pipe->trajectory().back();

    const auto& st = pipe->lastStats();
    Hud hud;
    hud.add(ds.name() + "  frame " + std::to_string(i) + " / " + std::to_string(ds.size()) +
                "   (stereo: real metric scale)", {180, 220, 255});
    hud.add(backends[bi].label + "      [g] switch (restarts)", {0, 220, 255});
    hud.add("features L/R " + std::to_string(st.featLeft) + "/" + std::to_string(st.featRight) +
            "   3D points " + std::to_string(st.points3d) + "   inliers " + std::to_string(st.inliers) +
            (st.poseOk ? "" : "   (motion fallback)"));
    hud.add("features " + fmtMs(e[0].v) + "  stereo " + fmtMs(e[1].v) + "  triangulate " + fmtMs(e[2].v) +
            "  temporal " + fmtMs(e[3].v) + "  pose " + fmtMs(e[4].v));
    char buf[160];
    if (!gtShown.empty() && !est.empty()) {
      const double err = (gtShown.back() - est[std::min(est.size(), gtShown.size()) - 1]).norm();
      std::snprintf(buf, sizeof(buf), "processing %.1f ms/frame  =  up to %.0f FPS      position error now %.2f m",
                    e[5].v, 1000.0 / std::max(0.01, e[5].v), err);
    } else {
      double travelled = 0;
      for (std::size_t j = 1; j < est.size(); ++j) travelled += (est[j] - est[j - 1]).norm();
      std::snprintf(buf, sizeof(buf), "processing %.1f ms/frame  =  up to %.0f FPS      travelled %.1f m (cameras only, no GPS)",
                    e[5].v, 1000.0 / std::max(0.01, e[5].v), travelled);
    }
    hud.add(buf, {120, 255, 120});
    hud.add(paused ? "PAUSED - space to continue" : "[r] restart  [space] pause  [s] screenshot  [q] quit",
            {170, 170, 170});

    drawTrajectory(trajPanel, est, gtShown, cur, "Camera path", "m");
    cv::Mat img = view.empty() ? cv::Mat(cvRound(ds.calib().height * s), kImageWidth, CV_8UC3, cv::Scalar::all(0)) : view;
    const int k = win.show(compose(img, trajPanel, hud), paused);

    if (isQuit(k) || (args.frames > 0 && processed >= args.frames)) break;
    if (k == 'g' || k == 'G') {
      bi = (bi + 1) % static_cast<int>(backends.size());
      restart();
      gtFrom = i;
      for (auto& x : e) x = Ema{};
    }
    if (k == 'r' || k == 'R') {
      restart();
      i = gtFrom = 0;
      for (auto& x : e) x = Ema{};
    }
    if (k == ' ') paused = !paused;
  }
  summary.print();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  if (args.listCams) {  // one line per camera: "@camera index kind name" (kind: laptop | phone | ir)
    const auto cams = listCameras();
    const int ph = findPhoneCamera(cams), lap = findLaptopCamera(cams);
    for (std::size_t i = 0; i < cams.size(); ++i) {
      const int ii = static_cast<int>(i);
      const char* kind = looksLikeInfrared(cams[i]) ? "ir" : ii == ph && ii != lap ? "phone" : ii == lap ? "laptop" : "other";
      std::printf("@camera %zu %s %s\n", i, kind, cams[i].c_str());
    }
    if (cams.empty()) std::printf("no cameras found\n");
    return 0;
  }
  cv::ocl::setUseOpenCL(false);  // keep OpenCV off the Intel iGPU so CPU timings are honest

  VoConfig cfg;
  if (!args.config.empty() && !loadConfig(args.config, cfg)) usage("cannot read config " + args.config);

  try {
    return args.root.empty() ? runMonocular(args, cfg) : runStereo(args, cfg);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
