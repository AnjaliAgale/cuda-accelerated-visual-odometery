// viz_features: draw what the front-end sees on one frame, for debugging and the dashboard.
//
//   viz_features --root D:\data\synthetic\dataset --seq 90 --frame 10 --backend cuda --out viz.png
//   viz_features --dataset euroc --root D:\data\euroc\MH_01_easy --frame 100 --show
//
// The output image has three panels:
//   1. left image, keypoints coloured by pyramid octave (circle radius = patch scale)
//   2. left above right, stereo matches as lines (rectified: lines must be vertical)
//   3. left image, temporal matches from frame-1 to frame as flow vectors
// Options: --dataset kitti|synthetic|euroc, --root, --seq, --frame (>= 1), --backend opencv|cpu|cuda,
//          --config FILE, --out FILE.png, --show, --json FILE (counts and timings)
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/core/ocl.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vo/backend.hpp"
#include "vo/geometry.hpp"
#include "vo/io/dataset_factory.hpp"

namespace {

struct Args {
  std::string dataset = "kitti", root, backend = "cpu", config, out = "viz_features.png", json;
  int seq = 0, frame = 1;
  bool show = false;
};

[[noreturn]] void usage(const char* m) {
  std::fprintf(stderr, "error: %s\nSee the header of apps/viz_features.cpp for options.\n", m);
  std::exit(2);
}

const cv::Scalar kOctaveColour[] = {{0, 220, 255}, {0, 255, 0}, {255, 128, 0}, {255, 0, 255}, {0, 0, 255}};

cv::Mat toBgr(const cv::Mat& g) {
  cv::Mat c;
  cv::cvtColor(g, c, cv::COLOR_GRAY2BGR);
  return c;
}

void label(cv::Mat& img, const std::string& text) {
  cv::rectangle(img, {0, 0}, {img.cols, 26}, {0, 0, 0}, cv::FILLED);
  cv::putText(img, text, {8, 18}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {255, 255, 255}, 1, cv::LINE_AA);
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) usage(("missing value for " + k).c_str());
      return argv[++i];
    };
    if (k == "--dataset") a.dataset = val();
    else if (k == "--root") a.root = val();
    else if (k == "--seq") a.seq = std::stoi(val());
    else if (k == "--frame") a.frame = std::stoi(val());
    else if (k == "--backend") a.backend = val();
    else if (k == "--config") a.config = val();
    else if (k == "--out") a.out = val();
    else if (k == "--json") a.json = val();
    else if (k == "--show") a.show = true;
    else usage(("unknown option " + k).c_str());
  }
  if (a.root.empty()) usage("--root is required");
  cv::ocl::setUseOpenCL(false);

  try {
    vo::VoConfig cfg;
    if (!a.config.empty() && !vo::loadConfig(a.config, cfg)) usage("cannot read config");
    const vo::Backend b = vo::backendFromString(a.backend);
    auto ds = vo::openDataset(a.dataset, a.root, a.seq, b == vo::Backend::Cuda ? b : vo::Backend::Cpu);
    if (ds->size() < 2) usage("dataset needs at least 2 frames");
    const size_t f = static_cast<size_t>(std::max(1, std::min<int>(a.frame, static_cast<int>(ds->size()) - 1)));

    std::unique_ptr<vo::IFeatureExtractor> ex;
    std::unique_ptr<vo::IMatcher> mt;
    switch (b) {
      case vo::Backend::OpenCV: ex = vo::makeOpenCvExtractor(cfg.feat); mt = vo::makeOpenCvMatcher(); break;
      case vo::Backend::Cpu: ex = vo::makeCpuExtractor(cfg.feat, 1); mt = vo::makeCpuMatcher(1); break;
      case vo::Backend::Cuda: ex = vo::makeCudaExtractor(cfg.feat); mt = vo::makeCudaMatcher(); break;
    }

    const vo::StereoPair prev = ds->loadPair(f - 1), cur = ds->loadPair(f);
    vo::Features fl, fr, fp;
    ex->extract(prev.left, fp, nullptr);  // also warms up the CUDA context
    const auto t0 = std::chrono::steady_clock::now();
    ex->extract(cur.left, fl, nullptr);
    ex->extract(cur.right, fr, nullptr);
    const double featMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    auto matchBoth = [&](const vo::Features& q, const vo::Features& t, const vo::MatchConstraint& c) {
      std::vector<vo::NnResult> fwd, bwd;
      mt->nn(q, t, c, false, fwd);
      if (cfg.match.mutualCheck) mt->nn(t, q, c, true, bwd);
      return vo::filterMatches(fwd, cfg.match.mutualCheck ? &bwd : nullptr, cfg.match);
    };
    const auto stereo = matchBoth(fl, fr, vo::stereoConstraint(cfg.match));
    const auto temporal = matchBoth(fp, fl, vo::temporalConstraint(cfg.match));

    // Panel 1: keypoints by octave.
    cv::Mat p1 = toBgr(cur.left);
    int perOct[5] = {};
    for (const auto& kp : fl.kps) {
      const int o = std::min(kp.octave, 4);
      ++perOct[o];
      cv::circle(p1, {cvRound(kp.x), cvRound(kp.y)}, 3 << kp.octave, kOctaveColour[o], 1, cv::LINE_AA);
    }
    label(p1, cv::format("%s | frame %zu | %s features: %zu left, %zu right (oct0 %d, oct1 %d, oct2 %d) | %.2f ms",
                         ds->name().c_str(), f, ex->name(), fl.size(), fr.size(), perOct[0], perOct[1], perOct[2],
                         featMs));

    // Panel 2: stereo matches, left above right.
    cv::Mat p2;
    cv::vconcat(toBgr(cur.left), toBgr(cur.right), p2);
    const int h = cur.left.rows;
    for (size_t i = 0; i < stereo.size(); i += 2) {  // every second match keeps it readable
      const auto& ql = fl.kps[stereo[i].query];
      const auto& tr = fr.kps[stereo[i].train];
      const cv::Scalar col = kOctaveColour[std::min(ql.octave, 4)];
      cv::line(p2, {cvRound(ql.x), cvRound(ql.y)}, {cvRound(tr.x), cvRound(tr.y) + h}, col, 1, cv::LINE_AA);
    }
    label(p2, cv::format("stereo matches: %zu (left above right; every 2nd drawn)", stereo.size()));

    // Panel 3: temporal flow prev -> cur.
    cv::Mat p3 = toBgr(cur.left);
    for (const auto& m : temporal) {
      const auto& a0 = fp.kps[m.query];
      const auto& a1 = fl.kps[m.train];
      cv::arrowedLine(p3, {cvRound(a0.x), cvRound(a0.y)}, {cvRound(a1.x), cvRound(a1.y)}, {0, 255, 0}, 1,
                      cv::LINE_AA, 0, 0.25);
    }
    label(p3, cv::format("temporal matches frame %zu -> %zu: %zu", f - 1, f, temporal.size()));

    cv::Mat all;
    cv::vconcat(std::vector<cv::Mat>{p1, p2, p3}, all);
    if (!cv::imwrite(a.out, all)) throw std::runtime_error("cannot write " + a.out);
    std::printf("%s: features %zu/%zu, stereo %zu, temporal %zu, extract %.2f ms -> %s\n", ex->name(), fl.size(),
                fr.size(), stereo.size(), temporal.size(), featMs, a.out.c_str());
    if (!a.json.empty()) {
      std::ofstream js(a.json);
      js << "{\"backend\": \"" << ex->name() << "\", \"frame\": " << f << ", \"features_left\": " << fl.size()
         << ", \"features_right\": " << fr.size() << ", \"stereo_matches\": " << stereo.size()
         << ", \"temporal_matches\": " << temporal.size() << ", \"extract_ms\": " << featMs << "}\n";
    }
    if (a.show) {
      cv::imshow("viz_features", all);
      cv::waitKey(0);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
