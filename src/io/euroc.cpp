#include "vo/io/euroc.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vo/core/log.hpp"

namespace fs = std::filesystem;

namespace vo {
namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("EuRoC: " + msg); }

std::string readAll(const fs::path& p) {
  std::ifstream in(p);
  if (!in) fail("cannot open " + p.string());
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Numbers inside the first [...] that follows "key:" (the list may span several lines).
std::vector<double> numberList(const std::string& text, const std::string& key) {
  const size_t k = text.find(key + ":");
  if (k == std::string::npos) return {};
  const size_t a = text.find('[', k), b = text.find(']', a);
  if (a == std::string::npos || b == std::string::npos) return {};
  std::string body = text.substr(a + 1, b - a - 1);
  std::replace(body.begin(), body.end(), ',', ' ');
  std::istringstream in(body);
  std::vector<double> v;
  double x;
  while (in >> x) v.push_back(x);
  return v;
}

Eigen::Matrix4d toEigen4(const std::vector<double>& v) {
  Eigen::Matrix4d M;
  for (int i = 0; i < 16; ++i) M(i / 4, i % 4) = v[static_cast<size_t>(i)];
  return M;
}

struct GtSample {
  long long ns;
  Eigen::Isometry3d T_WB;
};

std::vector<GtSample> parseGroundTruth(const fs::path& csv) {
  std::vector<GtSample> out;
  std::ifstream in(csv);
  if (!in) return out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream ls(line);
    long long ns;
    double px, py, pz, qw, qx, qy, qz;
    if (!(ls >> ns >> px >> py >> pz >> qw >> qx >> qy >> qz)) continue;
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = Eigen::Quaterniond(qw, qx, qy, qz).normalized().toRotationMatrix();
    T.translation() = Eigen::Vector3d(px, py, pz);
    out.push_back({ns, T});
  }
  return out;
}

}  // namespace

EurocCamera parseEurocCamera(const fs::path& sensorYaml) {
  const std::string t = readAll(sensorYaml);
  EurocCamera c;
  const auto res = numberList(t, "resolution");
  const auto intr = numberList(t, "intrinsics");
  const auto dist = numberList(t, "distortion_coefficients");
  const auto tbs = numberList(t, "data");  // T_BS: {cols, rows, data: [...]}
  if (res.size() != 2 || intr.size() != 4 || tbs.size() != 16)
    fail("malformed " + sensorYaml.string() + " (need resolution[2], intrinsics[4], T_BS data[16])");
  if (t.find("radial-tangential") == std::string::npos)
    VO_WARN("%s: distortion model is not radial-tangential; treating coefficients as k1 k2 p1 p2",
            sensorYaml.string().c_str());
  c.width = static_cast<int>(res[0]);
  c.height = static_cast<int>(res[1]);
  c.fu = intr[0];
  c.fv = intr[1];
  c.cu = intr[2];
  c.cv = intr[3];
  c.distortion = dist;
  c.T_BS = toEigen4(tbs);
  return c;
}

std::vector<std::pair<long long, std::string>> parseEurocImageList(const fs::path& dataCsv) {
  std::ifstream in(dataCsv);
  if (!in) fail("cannot open " + dataCsv.string());
  std::vector<std::pair<long long, std::string>> v;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const size_t c = line.find(',');
    if (c == std::string::npos) continue;
    std::string file = line.substr(c + 1);
    file.erase(std::remove_if(file.begin(), file.end(), [](char ch) { return ch == '\r' || ch == ' '; }), file.end());
    v.emplace_back(std::stoll(line.substr(0, c)), file);
  }
  return v;
}

EurocDataset::EurocDataset(const fs::path& sequenceRoot, Backend rectify, int threads) : root_(sequenceRoot) {
  name_ = root_.filename().string();
  const fs::path mav = root_ / "mav0";
  if (!fs::exists(mav / "cam0" / "sensor.yaml")) fail("not an EuRoC ASL folder: " + root_.string());
  const EurocCamera c0 = parseEurocCamera(mav / "cam0" / "sensor.yaml");
  const EurocCamera c1 = parseEurocCamera(mav / "cam1" / "sensor.yaml");

  // ---- stereo rectification ----
  const cv::Size size(c0.width, c0.height);
  const cv::Mat K0 = (cv::Mat_<double>(3, 3) << c0.fu, 0, c0.cu, 0, c0.fv, c0.cv, 0, 0, 1);
  const cv::Mat K1 = (cv::Mat_<double>(3, 3) << c1.fu, 0, c1.cu, 0, c1.fv, c1.cv, 0, 0, 1);
  const cv::Mat D0(c0.distortion, true), D1(c1.distortion, true);
  // x_cam1 = T_10 * x_cam0 with T_10 = T_BS1^-1 * T_BS0.
  const Eigen::Matrix4d T10 = c1.T_BS.inverse() * c0.T_BS;
  cv::Mat R, T, R1, R2, P1, P2, Q;
  cv::eigen2cv(Eigen::Matrix3d(T10.topLeftCorner<3, 3>()), R);
  cv::eigen2cv(Eigen::Vector3d(T10.topRightCorner<3, 1>()), T);
  cv::stereoRectify(K0, D0, K1, D1, size, R, T, R1, R2, P1, P2, Q, cv::CALIB_ZERO_DISPARITY, 0.0, size);
  cv::initUndistortRectifyMap(K0, D0, R1, P1, size, CV_32FC1, m0x_, m0y_);
  cv::initUndistortRectifyMap(K1, D1, R2, P2, size, CV_32FC1, m1x_, m1y_);

  calib_.fx = P1.at<double>(0, 0);
  calib_.fy = P1.at<double>(1, 1);
  calib_.cx = P1.at<double>(0, 2);
  calib_.cy = P1.at<double>(1, 2);
  calib_.baseline = -P2.at<double>(0, 3) / P2.at<double>(0, 0);
  if (!(calib_.baseline > 0)) fail("rectified baseline is not positive; is cam1 the right camera?");
  Eigen::Matrix<double, 3, 4> PL, PR;
  for (int r = 0; r < 3; ++r)
    for (int col = 0; col < 4; ++col) {
      PL(r, col) = P1.at<double>(r, col);
      PR(r, col) = P2.at<double>(r, col);
    }
  calib_.P_left = PL;
  calib_.P_right = PR;
  calib_.width = c0.width;
  calib_.height = c0.height;

  // ---- frames present in both cameras ----
  const auto l0 = parseEurocImageList(mav / "cam0" / "data.csv");
  const auto l1 = parseEurocImageList(mav / "cam1" / "data.csv");
  std::vector<long long> right;
  for (const auto& e : l1) right.push_back(e.first);
  std::sort(right.begin(), right.end());

  // ---- ground truth (optional): rectified-left-camera poses at image timestamps ----
  const auto gt = parseGroundTruth(mav / "state_groundtruth_estimate0" / "data.csv");
  Eigen::Isometry3d T_BC = Eigen::Isometry3d::Identity();  // cam0 -> body
  T_BC.matrix() = c0.T_BS;
  Eigen::Isometry3d T_C_rect = Eigen::Isometry3d::Identity();  // x_cam0 = R1^T * x_rect
  Eigen::Matrix3d R1e;
  cv::cv2eigen(R1, R1e);
  T_C_rect.linear() = R1e.transpose();
  constexpr long long kMaxGap = 5'000'000;  // 5 ms (ground truth runs at 200 Hz)

  for (const auto& e : l0) {
    if (!std::binary_search(right.begin(), right.end(), e.first)) continue;
    if (!gt.empty()) {
      auto it = std::lower_bound(gt.begin(), gt.end(), e.first,
                                 [](const GtSample& g, long long ns) { return g.ns < ns; });
      const GtSample* best = nullptr;
      if (it != gt.end()) best = &*it;
      if (it != gt.begin() && (!best || e.first - std::prev(it)->ns < best->ns - e.first)) best = &*std::prev(it);
      if (!best || std::llabs(best->ns - e.first) > kMaxGap) continue;  // outside ground-truth span
      gt_.push_back(best->T_WB * T_BC * T_C_rect);
    }
    frames_.push_back({e.first, e.second});
  }
  if (frames_.empty()) fail("no stereo frames (with ground truth) found in " + root_.string());
  for (const auto& f : frames_) times_.push_back((f.ns - frames_.front().ns) * 1e-9);

  rectL_ = makeRectifier(rectify, m0x_, m0y_, threads);
  rectR_ = makeRectifier(rectify, m1x_, m1y_, threads);
  VO_INFO("EuRoC %s: %zu stereo frames, fx %.2f, baseline %.4f m, rectifier %s", name_.c_str(), frames_.size(),
          calib_.fx, calib_.baseline, rectL_->name());
}

cv::Mat EurocDataset::loadRawLeft(std::size_t i) const {
  const fs::path p = root_ / "mav0" / "cam0" / "data" / frames_.at(i).file;
  cv::Mat m = cv::imread(p.string(), cv::IMREAD_GRAYSCALE);
  if (m.empty()) fail("cannot read " + p.string());
  return m;
}

cv::Mat EurocDataset::loadRawRight(std::size_t i) const {
  const fs::path p = root_ / "mav0" / "cam1" / "data" / frames_.at(i).file;
  cv::Mat m = cv::imread(p.string(), cv::IMREAD_GRAYSCALE);
  if (m.empty()) fail("cannot read " + p.string());
  return m;
}

StereoPair EurocDataset::loadPair(std::size_t i) const {
  StereoPair p;
  p.index = i;
  p.timestamp = times_.at(i);
  rectL_->apply(loadRawLeft(i), p.left);
  rectR_->apply(loadRawRight(i), p.right);
  return p;
}

}  // namespace vo
