// bench_stage: micro-benchmark of each stage in isolation on one real stereo pair.
// Every stage runs `--iters` times per backend after `--warmup` untimed calls; the median and p95
// are reported. Sub-stage times (pyramid / fast / orb / transfers) come from the extractors'
// own StageTimer entries (CUDA: cudaEvent pairs, CPU: steady_clock).
//
//   bench_stage --root D:\data\synthetic\dataset --seq 90 --frame 10 --iters 200 --out stage_bench.csv
//   bench_stage --dataset kitti --root D:\data\kitti\dataset --seq 0
//
// Backends: cpu1 (own CPU, 1 thread), cpuN (own CPU, --threads, default all cores),
//           opencv (baseline A, where it exists), cuda (own kernels).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/ocl.hpp>

#include "vo/backend.hpp"
#include "vo/geometry.hpp"
#include "vo/io/dataset_factory.hpp"
#include "vo/io/rectify.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Row {
  std::string stage, backend;
  double median, p95, mean;
  int iters;
};

double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))];
}
double mean(const std::vector<double>& v) {
  double s = 0;
  for (double x : v) s += x;
  return v.empty() ? 0 : s / v.size();
}

std::vector<Row> rows;
void record(const std::string& stage, const std::string& backend, const std::vector<double>& ms) {
  rows.push_back({stage, backend, pct(ms, 0.5), pct(ms, 0.95), mean(ms), static_cast<int>(ms.size())});
  std::printf("  %-22s %-7s median %9.3f ms   p95 %9.3f ms\n", stage.c_str(), backend.c_str(), pct(ms, 0.5),
              pct(ms, 0.95));
  std::fflush(stdout);
}

std::vector<double> timeIt(int warmup, int iters, const std::function<void()>& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> v;
  v.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    const auto t0 = Clock::now();
    fn();
    v.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
  }
  return v;
}

// Correspondences with exact geometry (+0.5 px noise, 20 % outliers) for the scoring benchmark.
std::vector<vo::Correspondence> makeCorrespondences(const vo::StereoCalib& cal, int n, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> U(-1, 1);
  std::normal_distribution<double> N(0, 0.5);
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = Eigen::AngleAxisd(0.02, Eigen::Vector3d::UnitY()).toRotationMatrix();
  T.translation() = Eigen::Vector3d(0.05, 0.0, -1.0);
  std::vector<vo::Correspondence> c;
  while (static_cast<int>(c.size()) < n) {
    const Eigen::Vector3d P(U(rng) * 15, U(rng) * 3, 5 + 30 * (U(rng) + 1));
    const Eigen::Vector3d q = T * P;
    if (q.z() < 1) continue;
    Eigen::Vector2d uv(cal.fx * q.x() / q.z() + cal.cx + N(rng), cal.fy * q.y() / q.z() + cal.cy + N(rng));
    if (c.size() % 5 == 0) uv += Eigen::Vector2d(U(rng) * 80, U(rng) * 80);
    c.push_back({P, uv, 1.f});
  }
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dataset = "kitti", root, out = "stage_bench.csv";
  const char* envRoot = std::getenv("VO_SYNTH_ROOT");
  if (envRoot) root = envRoot;
  int seq = 90, frame = 10, iters = 100, warmup = 10;
  int threadsN = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (k == "--dataset") dataset = val();
    else if (k == "--root") root = val();
    else if (k == "--seq") seq = std::stoi(val());
    else if (k == "--frame") frame = std::stoi(val());
    else if (k == "--iters") iters = std::max(1, std::stoi(val()));
    else if (k == "--warmup") warmup = std::max(0, std::stoi(val()));
    else if (k == "--threads") threadsN = std::max(1, std::stoi(val()));
    else if (k == "--out") out = val();
    else { std::fprintf(stderr, "unknown option %s (see apps/bench_stage.cpp)\n", k.c_str()); return 2; }
  }
  if (root.empty()) { std::fprintf(stderr, "--root is required (or set VO_SYNTH_ROOT)\n"); return 2; }
  cv::ocl::setUseOpenCL(false);

  try {
    auto ds = vo::openDataset(dataset, root, seq);
    const size_t f = std::min<size_t>(std::max(1, frame), ds->size() - 1);
    const vo::StereoPair prev = ds->loadPair(f - 1), cur = ds->loadPair(f);
    const bool gpu = vo::cudaAvailable();
    std::printf("%s frame %zu (%dx%d), %d iters, cpuN = %d threads\n%s\n\n", ds->name().c_str(), f, cur.left.cols,
                cur.left.rows, iters, threadsN, gpu ? vo::cudaDeviceSummary().c_str() : "no CUDA device");

    vo::VoConfig cfg;
    struct Cfg { std::string name; vo::Backend b; int threads; };
    std::vector<Cfg> cfgs = {{"opencv", vo::Backend::OpenCV, 1}, {"cpu1", vo::Backend::Cpu, 1},
                             {"cpuN", vo::Backend::Cpu, threadsN}};
#ifdef VO_HAVE_CUDA
    if (gpu) cfgs.push_back({"cuda", vo::Backend::Cuda, 1});
#endif

    // ---- feature extraction (one image) + sub-stages ----
    std::printf("Feature extraction (one image)\n");
    std::map<std::string, vo::Features> featL, featR, featP;
    for (const auto& c : cfgs) {
      std::unique_ptr<vo::IFeatureExtractor> ex =
          c.b == vo::Backend::OpenCV ? vo::makeOpenCvExtractor(cfg.feat)
          : c.b == vo::Backend::Cpu  ? vo::makeCpuExtractor(cfg.feat, c.threads)
                                     : vo::makeCudaExtractor(cfg.feat);
      vo::StageTimer timer;
      vo::Features tmp;
      for (int i = 0; i < warmup; ++i) ex->extract(cur.left, tmp, nullptr);
      std::vector<double> total;
      for (int i = 0; i < iters; ++i) {
        timer.beginFrame();
        const auto t0 = Clock::now();
        ex->extract(cur.left, tmp, &timer);
        total.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        timer.endFrame();
      }
      record("features", c.name, total);
      for (const auto& st : timer.stages()) {
        std::vector<double> v;
        for (const auto& fr : timer.frames()) v.push_back(fr.count(st) ? fr.at(st) : 0.0);
        record("features." + st, c.name, v);
      }
      ex->extract(cur.left, featL[c.name], nullptr);
      ex->extract(cur.right, featR[c.name], nullptr);
      ex->extract(prev.left, featP[c.name], nullptr);
    }

    // ---- matching (own features, so every backend matches the same descriptors) ----
    std::printf("\nMatching (one direction, %zu x %zu descriptors)\n", featL["cpu1"].size(), featR["cpu1"].size());
    const vo::MatchConstraint sc = vo::stereoConstraint(cfg.match), tc = vo::temporalConstraint(cfg.match);
    for (const auto& c : cfgs) {
      std::unique_ptr<vo::IMatcher> m = c.b == vo::Backend::OpenCV ? vo::makeOpenCvMatcher()
                                        : c.b == vo::Backend::Cpu  ? vo::makeCpuMatcher(c.threads)
                                                                   : vo::makeCudaMatcher();
      std::vector<vo::NnResult> res;
      const vo::Features &L = featL["cpu1"], &R = featR["cpu1"], &P = featP["cpu1"];
      record("stereo_match", c.name, timeIt(warmup, iters, [&] { m->nn(L, R, sc, false, res); }));
      record("temporal_match", c.name, timeIt(warmup, iters, [&] { m->nn(P, L, tc, false, res); }));
    }

    // ---- RANSAC hypothesis scoring ----
    const auto corr = makeCorrespondences(ds->calib(), 800, 7);
    const auto hyps = vo::generateP3PHypotheses(corr, ds->calib(), cfg.pose.ransacIters, 99, 1);
    const vo::Intrinsics K{static_cast<float>(ds->calib().fx), static_cast<float>(ds->calib().fy),
                           static_cast<float>(ds->calib().cx), static_cast<float>(ds->calib().cy)};
    std::printf("\nRANSAC scoring (%zu hypotheses x %zu correspondences)\n", hyps.size(), corr.size());
    record("p3p_generate", "cpu1",
           timeIt(warmup, iters, [&] { vo::generateP3PHypotheses(corr, ds->calib(), cfg.pose.ransacIters, 99, 1); }));
    record("p3p_generate", "cpuN", timeIt(warmup, iters, [&] {
             vo::generateP3PHypotheses(corr, ds->calib(), cfg.pose.ransacIters, 99, threadsN);
           }));
    for (const auto& c : cfgs) {
      if (c.b == vo::Backend::OpenCV) continue;
      auto s = c.b == vo::Backend::Cpu ? vo::makeCpuScorer(c.threads) : vo::makeCudaScorer();
      std::vector<int> counts;
      record("ransac_score", c.name, timeIt(warmup, iters, [&] { s->score(hyps, corr, K, cfg.pose.inlierPx, counts); }));
    }

    // ---- rectification remap (EuRoC-like distortion at this resolution) ----
    std::printf("\nRectification remap (%dx%d)\n", cur.left.cols, cur.left.rows);
    const cv::Mat Kc = (cv::Mat_<double>(3, 3) << ds->calib().fx, 0, ds->calib().cx, 0, ds->calib().fy,
                        ds->calib().cy, 0, 0, 1);
    const cv::Mat D = (cv::Mat_<double>(1, 4) << -0.28, 0.074, 0.0002, 0.00002);
    const cv::Mat Rr = (cv::Mat_<double>(3, 3) << 0.9999, -0.01, 0, 0.01, 0.9999, 0, 0, 0, 1);
    cv::Mat mx, my;
    cv::initUndistortRectifyMap(Kc, D, Rr, Kc, cur.left.size(), CV_32FC1, mx, my);
    for (const auto& c : cfgs) {
      auto r = vo::makeRectifier(c.b, mx, my, c.threads);
      cv::Mat dst;
      record("rectify", c.name, timeIt(warmup, iters, [&] { r->apply(cur.left, dst); }));
    }

    std::ofstream csv(out);
    csv << "stage,backend,median_ms,p95_ms,mean_ms,iters\n";
    for (const auto& r : rows)
      csv << r.stage << ',' << r.backend << ',' << r.median << ',' << r.p95 << ',' << r.mean << ',' << r.iters << '\n';
    std::printf("\nwrote %s\n", out.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
