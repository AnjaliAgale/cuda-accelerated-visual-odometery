// Unit tests for the KITTI loader, using a tiny synthetic sequence in a temp folder.
// The calibration values are KITTI sequence 00's P0/P1 (grey cameras).
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#include <opencv2/imgcodecs.hpp>

#include "vo/io/kitti.hpp"

namespace fs = std::filesystem;

namespace {

constexpr const char* kCalib00 =
    "P0: 7.188560000000e+02 0.000000000000e+00 6.071928000000e+02 0.000000000000e+00 "
    "0.000000000000e+00 7.188560000000e+02 1.852157000000e+02 0.000000000000e+00 "
    "0.000000000000e+00 0.000000000000e+00 1.000000000000e+00 0.000000000000e+00\n"
    "P1: 7.188560000000e+02 0.000000000000e+00 6.071928000000e+02 -3.861448000000e+02 "
    "0.000000000000e+00 7.188560000000e+02 1.852157000000e+02 0.000000000000e+00 "
    "0.000000000000e+00 0.000000000000e+00 1.000000000000e+00 0.000000000000e+00\n"
    "P2: 7.188560000000e+02 0 6.071928000000e+02 4.538225000000e+01 0 7.188560000000e+02 "
    "1.852157000000e+02 -1.130887000000e-01 0 0 1 3.779761000000e-03\n";

class KittiFixture : public ::testing::Test {
 protected:
  static constexpr int kFrames = 3;
  static constexpr int kW = 64, kH = 32;

  void SetUp() override {
    std::random_device rd;
    root_ = fs::temp_directory_path() / ("cuda_vo_kitti_test_" + std::to_string(rd()));
    seq_ = root_ / "sequences" / "07";
    fs::create_directories(seq_ / "image_0");
    fs::create_directories(seq_ / "image_1");
    fs::create_directories(root_ / "poses");

    write(seq_ / "calib.txt", kCalib00);
    write(seq_ / "times.txt", "0.000000e+00\n1.036400e-01\n2.072800e-01\n");
    // Identity, then 1 m forward (z), then 2 m forward with a 90-degree yaw.
    write(root_ / "poses" / "07.txt",
          "1 0 0 0 0 1 0 0 0 0 1 0\n"
          "1 0 0 0 0 1 0 0 0 0 1 1\n"
          "0 0 1 0 0 1 0 0 -1 0 0 2\n");

    for (int i = 0; i < kFrames; ++i) {
      char name[16];
      std::snprintf(name, sizeof(name), "%06d.png", i);
      cv::Mat l(kH, kW, CV_8UC1, cv::Scalar(10 * i)), r(kH, kW, CV_8UC1, cv::Scalar(10 * i + 5));
      ASSERT_TRUE(cv::imwrite((seq_ / "image_0" / name).string(), l));
      ASSERT_TRUE(cv::imwrite((seq_ / "image_1" / name).string(), r));
    }
  }

  void TearDown() override {
    std::error_code ec;
    fs::remove_all(root_, ec);
  }

  static void write(const fs::path& p, const std::string& s) {
    std::ofstream(p) << s;
  }

  fs::path root_, seq_;
};

}  // namespace

TEST(KittiParse, SequenceName) {
  EXPECT_EQ(vo::kittiSequenceName(0), "00");
  EXPECT_EQ(vo::kittiSequenceName(7), "07");
  EXPECT_EQ(vo::kittiSequenceName(21), "21");
  EXPECT_THROW(vo::kittiSequenceName(-1), std::runtime_error);
}

TEST_F(KittiFixture, CalibIntrinsicsAndBaseline) {
  const vo::StereoCalib c = vo::parseKittiCalib(seq_ / "calib.txt");
  EXPECT_DOUBLE_EQ(c.fx, 718.856);
  EXPECT_DOUBLE_EQ(c.fy, 718.856);
  EXPECT_DOUBLE_EQ(c.cx, 607.1928);
  EXPECT_DOUBLE_EQ(c.cy, 185.2157);
  // KITTI grey stereo baseline is about 0.54 m: 386.1448 / 718.856
  EXPECT_NEAR(c.baseline, 0.537165, 1e-6);
  EXPECT_DOUBLE_EQ(c.K()(0, 2), 607.1928);
}

TEST_F(KittiFixture, CalibMissingP1Throws) {
  write(seq_ / "calib.txt", "P0: 1 0 0 0 0 1 0 0 0 0 1 0\n");
  EXPECT_THROW(vo::parseKittiCalib(seq_ / "calib.txt"), std::runtime_error);
}

TEST_F(KittiFixture, TimesParse) {
  const auto t = vo::parseKittiTimes(seq_ / "times.txt");
  ASSERT_EQ(t.size(), 3u);
  EXPECT_DOUBLE_EQ(t[1], 0.10364);
}

TEST_F(KittiFixture, PosesParseAndRoundTrip) {
  const auto poses = vo::parseKittiPoses(root_ / "poses" / "07.txt");
  ASSERT_EQ(poses.size(), 3u);
  EXPECT_TRUE(poses[0].isApprox(vo::Pose::Identity()));
  EXPECT_DOUBLE_EQ(poses[1].translation().z(), 1.0);
  EXPECT_DOUBLE_EQ(poses[2].linear()(0, 2), 1.0);
  EXPECT_NEAR(poses[2].linear().determinant(), 1.0, 1e-12);  // valid rotation

  const fs::path out = root_ / "roundtrip.txt";
  vo::writeKittiPoses(out, poses);
  const auto again = vo::parseKittiPoses(out);
  ASSERT_EQ(again.size(), poses.size());
  for (std::size_t i = 0; i < poses.size(); ++i)
    EXPECT_TRUE(again[i].isApprox(poses[i], 1e-9)) << "pose " << i;
}

TEST_F(KittiFixture, MalformedPoseThrows) {
  write(root_ / "poses" / "07.txt", "1 0 0 0 0 1 0 0 0 0 1\n");  // only 11 numbers
  EXPECT_THROW(vo::parseKittiPoses(root_ / "poses" / "07.txt"), std::runtime_error);
}

TEST_F(KittiFixture, DatasetLoads) {
  vo::KittiDataset ds(root_, 7);
  EXPECT_EQ(ds.name(), "KITTI/07");
  EXPECT_EQ(ds.size(), 3u);
  EXPECT_TRUE(ds.hasGroundTruth());
  EXPECT_EQ(ds.groundTruth().size(), 3u);
  EXPECT_EQ(ds.calib().width, kW);
  EXPECT_EQ(ds.calib().height, kH);

  const vo::StereoPair p = ds.loadPair(2);
  EXPECT_EQ(p.index, 2u);
  EXPECT_DOUBLE_EQ(p.timestamp, 0.20728);
  ASSERT_EQ(p.left.type(), CV_8UC1);
  EXPECT_EQ(p.left.at<uchar>(0, 0), 20);   // left frame 2 was filled with 20
  EXPECT_EQ(p.right.at<uchar>(0, 0), 25);  // right frame 2 was filled with 25
  EXPECT_THROW(ds.loadPair(3), std::runtime_error);
}

TEST_F(KittiFixture, GroundTruthOptional) {
  fs::remove(root_ / "poses" / "07.txt");
  vo::KittiDataset ds(root_, 7);
  EXPECT_FALSE(ds.hasGroundTruth());
  EXPECT_TRUE(ds.groundTruth().empty());
}

TEST_F(KittiFixture, GroundTruthCountMismatchThrows) {
  write(root_ / "poses" / "07.txt", "1 0 0 0 0 1 0 0 0 0 1 0\n");
  EXPECT_THROW(vo::KittiDataset(root_, 7), std::runtime_error);
}

TEST_F(KittiFixture, MissingImageThrows) {
  fs::remove(seq_ / "image_1" / "000002.png");
  EXPECT_THROW(vo::KittiDataset(root_, 7), std::runtime_error);
}

TEST_F(KittiFixture, MissingSequenceThrows) {
  EXPECT_THROW(vo::KittiDataset(root_, 5), std::runtime_error);
}
