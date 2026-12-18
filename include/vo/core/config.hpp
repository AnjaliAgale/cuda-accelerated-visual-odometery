#pragma once
// All tunable parameters in one place. Defaults are tuned for KITTI (1241x376).
// Can be loaded from / saved to YAML with OpenCV's FileStorage.
#include <string>

namespace vo {

struct FeatureParams {
  int levels = 3;           // pyramid levels, scale factor 2 per level (1x, 2x, 4x)
  int fastThreshold = 20;   // FAST intensity threshold
  int cellSize = 16;        // grid cell (pixels, at each level): keep best corner per cell
  int maxFeatures = 2000;   // global cap after sorting by score
  int border = 20;          // keypoints must be this far from the level border (rotated BRIEF needs ~19)
};

struct MatchParams {
  int maxHamming = 64;       // reject matches with larger distance
  float ratio = 0.8f;        // Lowe ratio test (best < ratio * second)
  bool mutualCheck = true;   // keep only mutual best matches
  // Stereo (rectified): row band and disparity range, in level-0 pixels.
  float stereoMaxDy = 2.0f;  // scaled by 2^octave
  float minDisparity = 1.0f;
  float maxDisparity = 160.0f;
  // Temporal: max image-space displacement between consecutive frames.
  float temporalRadius = 180.0f;
};

struct StereoParams {
  bool subpixel = true;     // refine disparity with SAD + parabola fit
  int sadHalfWin = 5;       // 11x11 window
  double minDepth = 0.5;    // metres
  double maxDepthBaselines = 150.0;  // max depth = this * baseline (KITTI: ~81 m)
};

struct PoseParams {
  int ransacIters = 256;          // P3P samples (each gives up to 4 hypotheses); fixed for determinism
  float inlierPx = 2.0f;          // reprojection threshold
  int minInliers = 15;
  int refineIters = 10;           // Gauss-Newton iterations
  double huberPx = 1.5;
  unsigned seed = 12345;          // per-frame seed = seed + frame index
  int threads = 1;                // CPU threads for P3P hypothesis generation (set from cpuThreads)
};

enum class Backend { OpenCV, Cpu, Cuda };

struct VoConfig {
  FeatureParams feat;
  MatchParams match;
  StereoParams stereo;
  PoseParams pose;
  // Per-stage backends. OpenCV = baseline A (only meaningful for features/match/pose together).
  Backend features = Backend::Cpu;
  Backend matcher = Backend::Cpu;
  Backend ransac = Backend::Cpu;
  int cpuThreads = 1;             // OpenMP threads for the own-CPU backend (1 = single-threaded)
};

const char* toString(Backend b);
Backend backendFromString(const std::string& s);  // "opencv" | "cpu" | "cuda"

bool loadConfig(const std::string& yamlPath, VoConfig& cfg);   // returns false if file missing
void saveConfig(const std::string& yamlPath, const VoConfig& cfg);

}  // namespace vo
