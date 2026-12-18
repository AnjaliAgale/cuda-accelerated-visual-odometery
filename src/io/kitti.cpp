#include "vo/io/kitti.hpp"

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

namespace vo {
namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("KITTI: " + msg); }

std::ifstream openOrThrow(const fs::path& p) {
  std::ifstream in(p);
  if (!in) fail("cannot open " + p.string());
  return in;
}

// Reads exactly 12 numbers from a stream into a row-major 3x4 matrix.
bool read3x4(std::istream& in, Eigen::Matrix<double, 3, 4>& M) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 4; ++c)
      if (!(in >> M(r, c))) return false;
  return true;
}

}  // namespace

std::string kittiSequenceName(int seq) {
  if (seq < 0 || seq > 99) fail("sequence id out of range: " + std::to_string(seq));
  char buf[8];
  std::snprintf(buf, sizeof(buf), "%02d", seq);
  return buf;
}

StereoCalib parseKittiCalib(const fs::path& calibFile) {
  std::ifstream in = openOrThrow(calibFile);
  bool haveP0 = false, haveP1 = false;
  StereoCalib c;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string key;
    if (!(ls >> key)) continue;  // blank line
    Eigen::Matrix<double, 3, 4> M;
    if (key == "P0:") {
      if (!read3x4(ls, M)) fail("malformed P0 in " + calibFile.string());
      c.P_left = M;
      haveP0 = true;
    } else if (key == "P1:") {
      if (!read3x4(ls, M)) fail("malformed P1 in " + calibFile.string());
      c.P_right = M;
      haveP1 = true;
    }
    // P2/P3 (colour cameras) and Tr (velodyne) are ignored.
  }
  if (!haveP0 || !haveP1) fail("P0/P1 missing in " + calibFile.string());

  c.fx = c.P_left(0, 0);
  c.fy = c.P_left(1, 1);
  c.cx = c.P_left(0, 2);
  c.cy = c.P_left(1, 2);
  if (c.fx <= 0 || c.fy <= 0) fail("non-positive focal length in " + calibFile.string());
  c.baseline = -c.P_right(0, 3) / c.P_right(0, 0);
  if (!(c.baseline > 0)) fail("non-positive stereo baseline in " + calibFile.string());
  return c;
}

std::vector<double> parseKittiTimes(const fs::path& timesFile) {
  std::ifstream in = openOrThrow(timesFile);
  std::vector<double> t;
  double v;
  while (in >> v) t.push_back(v);
  if (!in.eof()) fail("malformed number in " + timesFile.string());
  return t;
}

std::vector<Pose> parseKittiPoses(const fs::path& posesFile) {
  std::ifstream in = openOrThrow(posesFile);
  std::vector<Pose> poses;
  std::string line;
  std::size_t lineNo = 0;
  while (std::getline(in, line)) {
    ++lineNo;
    std::istringstream ls(line);
    Eigen::Matrix<double, 3, 4> M;
    if (!read3x4(ls, M)) {
      if (line.find_first_not_of(" \t\r") == std::string::npos) continue;  // blank
      fail("malformed pose at line " + std::to_string(lineNo) + " of " + posesFile.string());
    }
    Pose T = Pose::Identity();
    T.linear() = M.leftCols<3>();
    T.translation() = M.col(3);
    poses.push_back(T);
  }
  return poses;
}

void writeKittiPoses(const fs::path& file, const std::vector<Pose>& poses) {
  std::ofstream out(file);
  if (!out) fail("cannot write " + file.string());
  out << std::scientific << std::setprecision(9);
  for (const Pose& T : poses) {
    const Eigen::Matrix<double, 3, 4> M = T.matrix().topRows<3>();
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 4; ++c) out << M(r, c) << ((r == 2 && c == 3) ? '\n' : ' ');
  }
}

KittiDataset::KittiDataset(const fs::path& datasetRoot, int sequence)
    : seqName_(kittiSequenceName(sequence)) {
  seqDir_ = datasetRoot / "sequences" / seqName_;
  if (!fs::is_directory(seqDir_)) fail("sequence folder not found: " + seqDir_.string());

  calib_ = parseKittiCalib(seqDir_ / "calib.txt");
  times_ = parseKittiTimes(seqDir_ / "times.txt");
  if (times_.empty()) fail("no timestamps in " + (seqDir_ / "times.txt").string());

  // Ground truth is optional (only sequences 00-10 have it).
  const fs::path gtFile = datasetRoot / "poses" / (seqName_ + ".txt");
  if (fs::exists(gtFile)) {
    gt_ = parseKittiPoses(gtFile);
    if (gt_.size() != times_.size())
      fail("ground truth has " + std::to_string(gt_.size()) + " poses but times.txt has " +
           std::to_string(times_.size()) + " entries");
  }

  // Check the first and last frames exist, and read the image size from the first.
  for (std::size_t i : {std::size_t{0}, times_.size() - 1})
    if (!fs::exists(leftImagePath(i)) || !fs::exists(rightImagePath(i)))
      fail("missing image for frame " + std::to_string(i) + " in " + seqDir_.string());
  const cv::Mat first = cv::imread(leftImagePath(0).string(), cv::IMREAD_GRAYSCALE);
  if (first.empty()) fail("cannot decode " + leftImagePath(0).string());
  calib_.width = first.cols;
  calib_.height = first.rows;
}

static fs::path framePath(const fs::path& seqDir, const char* camDir, std::size_t i) {
  char name[16];
  std::snprintf(name, sizeof(name), "%06zu.png", i);
  return seqDir / camDir / name;
}

fs::path KittiDataset::leftImagePath(std::size_t i) const { return framePath(seqDir_, "image_0", i); }
fs::path KittiDataset::rightImagePath(std::size_t i) const { return framePath(seqDir_, "image_1", i); }

StereoPair KittiDataset::loadPair(std::size_t i) const {
  if (i >= size()) fail("frame index out of range: " + std::to_string(i));
  StereoPair p;
  p.index = i;
  p.timestamp = times_[i];
  p.left = cv::imread(leftImagePath(i).string(), cv::IMREAD_GRAYSCALE);
  p.right = cv::imread(rightImagePath(i).string(), cv::IMREAD_GRAYSCALE);
  if (p.left.empty() || p.right.empty()) fail("cannot decode frame " + std::to_string(i));
  if (p.left.size() != p.right.size()) fail("left/right size mismatch at frame " + std::to_string(i));
  return p;
}

}  // namespace vo
