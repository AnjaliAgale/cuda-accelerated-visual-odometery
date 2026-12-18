#include <fstream>
#include <stdexcept>

#include <opencv2/core.hpp>

#include "vo/core/config.hpp"
#include "vo/core/log.hpp"
#include "vo/core/timer.hpp"

namespace vo {

LogLevel& logLevel() {
  static LogLevel lvl = LogLevel::Info;
  return lvl;
}

const char* toString(Backend b) {
  switch (b) {
    case Backend::OpenCV: return "opencv";
    case Backend::Cpu: return "cpu";
    case Backend::Cuda: return "cuda";
  }
  return "?";
}

Backend backendFromString(const std::string& s) {
  if (s == "opencv") return Backend::OpenCV;
  if (s == "cpu") return Backend::Cpu;
  if (s == "cuda") return Backend::Cuda;
  throw std::invalid_argument("unknown backend '" + s + "' (use opencv|cpu|cuda)");
}

namespace {
template <typename T>
void readIf(const cv::FileNode& n, const char* key, T& v) {
  const cv::FileNode x = n[key];
  if (!x.empty()) x >> v;
}
void readIf(const cv::FileNode& n, const char* key, bool& v) {
  const cv::FileNode x = n[key];
  if (!x.empty()) v = static_cast<int>(x) != 0;
}
void readIf(const cv::FileNode& n, const char* key, unsigned& v) {
  const cv::FileNode x = n[key];
  if (!x.empty()) v = static_cast<unsigned>(static_cast<int>(x));
}
void readBackend(const cv::FileNode& n, const char* key, Backend& b) {
  const cv::FileNode x = n[key];
  if (!x.empty()) b = backendFromString(static_cast<std::string>(x));
}
}  // namespace

bool loadConfig(const std::string& path, VoConfig& c) {
  cv::FileStorage fs(path, cv::FileStorage::READ);
  if (!fs.isOpened()) return false;
  const cv::FileNode f = fs["features"];
  readIf(f, "levels", c.feat.levels);
  readIf(f, "fastThreshold", c.feat.fastThreshold);
  readIf(f, "cellSize", c.feat.cellSize);
  readIf(f, "maxFeatures", c.feat.maxFeatures);
  readIf(f, "border", c.feat.border);
  const cv::FileNode m = fs["match"];
  readIf(m, "maxHamming", c.match.maxHamming);
  readIf(m, "ratio", c.match.ratio);
  readIf(m, "mutualCheck", c.match.mutualCheck);
  readIf(m, "stereoMaxDy", c.match.stereoMaxDy);
  readIf(m, "minDisparity", c.match.minDisparity);
  readIf(m, "maxDisparity", c.match.maxDisparity);
  readIf(m, "temporalRadius", c.match.temporalRadius);
  const cv::FileNode s = fs["stereo"];
  readIf(s, "subpixel", c.stereo.subpixel);
  readIf(s, "sadHalfWin", c.stereo.sadHalfWin);
  readIf(s, "minDepth", c.stereo.minDepth);
  readIf(s, "maxDepthBaselines", c.stereo.maxDepthBaselines);
  const cv::FileNode p = fs["pose"];
  readIf(p, "ransacIters", c.pose.ransacIters);
  readIf(p, "inlierPx", c.pose.inlierPx);
  readIf(p, "minInliers", c.pose.minInliers);
  readIf(p, "refineIters", c.pose.refineIters);
  readIf(p, "huberPx", c.pose.huberPx);
  readIf(p, "seed", c.pose.seed);
  const cv::FileNode b = fs["backend"];
  readBackend(b, "features", c.features);
  readBackend(b, "matcher", c.matcher);
  readBackend(b, "ransac", c.ransac);
  readIf(b, "cpuThreads", c.cpuThreads);
  return true;
}

void saveConfig(const std::string& path, const VoConfig& c) {
  cv::FileStorage fs(path, cv::FileStorage::WRITE);
  if (!fs.isOpened()) throw std::runtime_error("cannot write config " + path);
  fs << "features" << "{"
     << "levels" << c.feat.levels << "fastThreshold" << c.feat.fastThreshold
     << "cellSize" << c.feat.cellSize << "maxFeatures" << c.feat.maxFeatures
     << "border" << c.feat.border << "}";
  fs << "match" << "{"
     << "maxHamming" << c.match.maxHamming << "ratio" << c.match.ratio
     << "mutualCheck" << static_cast<int>(c.match.mutualCheck)
     << "stereoMaxDy" << c.match.stereoMaxDy << "minDisparity" << c.match.minDisparity
     << "maxDisparity" << c.match.maxDisparity << "temporalRadius" << c.match.temporalRadius << "}";
  fs << "stereo" << "{"
     << "subpixel" << static_cast<int>(c.stereo.subpixel) << "sadHalfWin" << c.stereo.sadHalfWin
     << "minDepth" << c.stereo.minDepth << "maxDepthBaselines" << c.stereo.maxDepthBaselines << "}";
  fs << "pose" << "{"
     << "ransacIters" << c.pose.ransacIters << "inlierPx" << c.pose.inlierPx
     << "minInliers" << c.pose.minInliers << "refineIters" << c.pose.refineIters
     << "huberPx" << c.pose.huberPx << "seed" << static_cast<int>(c.pose.seed) << "}";
  fs << "backend" << "{"
     << "features" << toString(c.features) << "matcher" << toString(c.matcher)
     << "ransac" << toString(c.ransac) << "cpuThreads" << c.cpuThreads << "}";
}

void StageTimer::writeCsv(const std::string& path, std::size_t skipFirst) const {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("cannot write " + path);
  out << "frame";
  for (const auto& s : stageOrder_) out << ',' << s;
  out << '\n';
  for (std::size_t i = skipFirst; i < frames_.size(); ++i) {
    out << i;
    for (const auto& s : stageOrder_) {
      auto it = frames_[i].find(s);
      out << ',' << (it == frames_[i].end() ? 0.0 : it->second);
    }
    out << '\n';
  }
}

}  // namespace vo
