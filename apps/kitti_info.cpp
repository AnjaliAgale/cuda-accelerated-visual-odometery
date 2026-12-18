// kitti_info: week-1 sanity check for the KITTI loader.
// Usage: kitti_info <dataset_root> <sequence> [--show]
//   dataset_root = folder containing "sequences" and "poses", e.g. D:\data\kitti\dataset
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "vo/io/kitti.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s <dataset_root> <sequence> [--show]\n", argv[0]);
    return 2;
  }
  try {
    cv::ocl::setUseOpenCL(false);  // keep CPU timing honest: never offload to the Intel iGPU
    vo::KittiDataset ds(argv[1], std::atoi(argv[2]));
    const vo::StereoCalib& c = ds.calib();

    std::printf("%s: %zu frames, %.1f s\n", ds.name().c_str(), ds.size(), ds.timestamp(ds.size() - 1));
    std::printf("image %dx%d | fx=%.3f fy=%.3f cx=%.3f cy=%.3f | baseline=%.4f m\n", c.width, c.height,
                c.fx, c.fy, c.cx, c.cy, c.baseline);

    if (ds.hasGroundTruth()) {
      const auto& gt = ds.groundTruth();
      double length = 0;
      for (std::size_t i = 1; i < gt.size(); ++i)
        length += (gt[i].translation() - gt[i - 1].translation()).norm();
      const Eigen::Vector3d t = gt.back().translation();
      std::printf("ground truth: %zu poses, path length %.1f m, final position (%.2f, %.2f, %.2f)\n",
                  gt.size(), length, t.x(), t.y(), t.z());
    } else {
      std::printf("ground truth: none (sequences 11-21 have no public poses)\n");
    }

    const vo::StereoPair p = ds.loadPair(0);
    std::printf("frame 0 loaded: left %dx%d, right %dx%d\n", p.left.cols, p.left.rows, p.right.cols,
                p.right.rows);

    if (argc > 3 && std::string(argv[3]) == "--show") {
      // Rectified pair: the same scene point must lie on the same row in both images.
      cv::Mat both;
      cv::hconcat(p.left, p.right, both);
      cv::cvtColor(both, both, cv::COLOR_GRAY2BGR);
      for (int y = 0; y < both.rows; y += 40)
        cv::line(both, {0, y}, {both.cols - 1, y}, {0, 255, 0}, 1);
      cv::imshow("KITTI frame 0 (left | right) - rows should align", both);
      cv::waitKey(0);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
