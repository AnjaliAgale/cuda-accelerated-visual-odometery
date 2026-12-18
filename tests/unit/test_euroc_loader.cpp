// EuRoC loader on a tiny generated fixture using the real MH_01 camera calibration:
// sensor.yaml parsing, stereo rectification (baseline ~0.11 m), frame pairing and
// ground-truth association. Set VO_EUROC_ROOT to also check a real sequence.
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include <opencv2/imgcodecs.hpp>

#include "../test_utils.hpp"
#include "vo/io/dataset_factory.hpp"
#include "vo/io/euroc.hpp"

namespace fs = std::filesystem;
using namespace vo;

namespace {

const char* kCam0 = R"(# General sensor definitions.
sensor_type: camera
comment: VI-Sensor cam0 (MT9M034)

# Sensor extrinsics wrt. the body-frame.
T_BS:
  cols: 4
  rows: 4
  data: [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975,
         0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768,
        -0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949,
         0.0, 0.0, 0.0, 1.0]

# Camera specific definitions.
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
)";

const char* kCam1 = R"(sensor_type: camera
comment: VI-Sensor cam1 (MT9M034)
T_BS:
  cols: 4
  rows: 4
  data: [0.0125552670891, -0.999755099723, 0.0182237714554, -0.0198435579556,
         0.999598781151, 0.0130119051815, 0.0251588363115, 0.0453689425024,
        -0.0253898008918, 0.0179005838253, 0.999517347078, 0.00786212447038,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [457.587, 456.134, 379.999, 255.238] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28368365, 0.07451284, -0.00010473, -3.55590700e-05]
)";

class EurocFixture : public ::testing::Test {
 protected:
  fs::path root;
  void SetUp() override {
    root = fs::temp_directory_path() / "cuda_vo_euroc_fixture" / "MH_test";
    fs::remove_all(root.parent_path());
    for (const char* cam : {"cam0", "cam1"}) fs::create_directories(root / "mav0" / cam / "data");
    fs::create_directories(root / "mav0" / "state_groundtruth_estimate0");
    std::ofstream(root / "mav0" / "cam0" / "sensor.yaml") << kCam0;
    std::ofstream(root / "mav0" / "cam1" / "sensor.yaml") << kCam1;
    const long long t0 = 1403636579763555584LL, dt = 50'000'000LL;  // 20 Hz
    std::ofstream l0(root / "mav0" / "cam0" / "data.csv"), l1(root / "mav0" / "cam1" / "data.csv");
    l0 << "#timestamp [ns],filename\n";
    l1 << "#timestamp [ns],filename\r\n";  // CRLF must be tolerated
    for (int i = 0; i < 6; ++i) {
      const std::string f = std::to_string(t0 + i * dt) + ".png";
      const cv::Mat img = test::texturedImage(752, 480, 100 + i);
      cv::imwrite((root / "mav0" / "cam0" / "data" / f).string(), img);
      l0 << t0 + i * dt << "," << f << "\n";
      if (i != 3) {  // frame 3 missing in cam1 -> dropped
        cv::imwrite((root / "mav0" / "cam1" / "data" / f).string(), img);
        l1 << t0 + i * dt << "," << f << "\r\n";
      }
    }
    // Ground truth at 200 Hz starting at frame 1 (frame 0 has no ground truth -> dropped).
    std::ofstream gt(root / "mav0" / "state_groundtruth_estimate0" / "data.csv");
    gt << "#timestamp, p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z []\n";
    for (long long t = t0 + dt; t <= t0 + 6 * dt; t += 5'000'000LL)
      gt << t << "," << (t - t0) * 1e-9 << ",0,0,1,0,0,0,0,0,0,0,0,0,0,0,0\n";
  }
  void TearDown() override { fs::remove_all(root.parent_path()); }
};

}  // namespace

TEST_F(EurocFixture, ParsesCameraYaml) {
  const EurocCamera c = parseEurocCamera(root / "mav0" / "cam0" / "sensor.yaml");
  EXPECT_EQ(c.width, 752);
  EXPECT_EQ(c.height, 480);
  EXPECT_NEAR(c.fu, 458.654, 1e-9);
  EXPECT_NEAR(c.cv, 248.375, 1e-9);
  ASSERT_EQ(c.distortion.size(), 4u);
  EXPECT_NEAR(c.T_BS(1, 3), -0.064676986768, 1e-12);
  EXPECT_EQ(c.T_BS(3, 3), 1.0);
}

TEST_F(EurocFixture, RectifiedCalibrationAndFramePairing) {
  EurocDataset ds(root, Backend::Cpu);
  EXPECT_NEAR(ds.calib().baseline, 0.110, 0.003);  // MH_01 stereo baseline ~11 cm
  EXPECT_GT(ds.calib().fx, 300);
  EXPECT_EQ(ds.calib().width, 752);
  // 6 left images; frame 3 has no right image; frame 0 has no ground truth.
  EXPECT_EQ(ds.size(), 4u);
  ASSERT_TRUE(ds.hasGroundTruth());
  EXPECT_EQ(ds.groundTruth().size(), ds.size());
  EXPECT_NEAR(ds.timestamp(1) - ds.timestamp(0), 0.05, 1e-9);
  // Body moves 1 m/s along world x; consecutive frames 50 ms apart -> 5 cm.
  const double d = (ds.groundTruth()[1].translation() - ds.groundTruth()[0].translation()).norm();
  EXPECT_NEAR(d, 0.05, 1e-6);
  const StereoPair p = ds.loadPair(0);
  EXPECT_EQ(p.left.size(), cv::Size(752, 480));
  EXPECT_EQ(p.right.type(), CV_8UC1);
}

TEST_F(EurocFixture, FactoryOpensEuroc) {
  auto ds = openDataset("euroc", root, 0, Backend::OpenCV);
  EXPECT_EQ(ds->name(), "EuRoC/MH_test");
  EXPECT_THROW(openDataset("tum", root, 0), std::runtime_error);
}

TEST(EurocReal, OptionalRealSequence) {
  const std::string r = test::envOr("VO_EUROC_ROOT");
  if (r.empty() || !fs::exists(fs::path(r) / "mav0")) GTEST_SKIP() << "VO_EUROC_ROOT not set";
  EurocDataset ds(r, Backend::Cpu);
  EXPECT_GT(ds.size(), 100u);
  EXPECT_NEAR(ds.calib().baseline, 0.110, 0.003);
}
