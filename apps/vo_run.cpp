// vo_run: run stereo VO on a KITTI-format sequence and write trajectory, timings and stats.
//
//   vo_run --root D:\data\kitti\dataset --seq 0 --backend cuda --out results\seq00_cuda
//   vo_run --dataset euroc --root D:\data\euroc\MH_01_easy --backend cuda --rectify cuda
//
// Options:
//   --root PATH        dataset root (KITTI: contains sequences/ and poses/;
//                      EuRoC: the sequence folder that contains mav0/)           [required]
//   --dataset T        kitti | synthetic | euroc                                  [kitti]
//   --rectify B        EuRoC rectification backend: opencv | cpu | cuda           [cpu]
//   --seq N            sequence number                                            [0]
//   --config FILE      YAML config (see configs/default.yaml)
//   --backend B        opencv | cpu | cuda : sets features, matcher and ransac    [cpu]
//   --features B / --matcher B / --ransac B   per-stage override
//   --threads N        OpenMP threads for the own CPU backend                     [1]
//   --start N --frames N   frame range (frames 0 = all)
//   --warmup N         untimed warm-up frames before the measured runs            [20]
//   --reps N           measured repetitions of the whole range                    [1]
//   --no-preload       decode PNGs inside the loop (I/O then excluded from stage times anyway)
//   --out DIR          output directory                                           [results/run]
//   --quiet            no per-frame log
//   --progress N       print a machine-readable "@progress" line to stdout every N frames
//                      (rep, frame, frames, ms, x, y, z, inliers); used by the dashboard
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>

#include "vo/backend.hpp"
#include "vo/core/config.hpp"
#include "vo/core/log.hpp"
#include "vo/io/dataset_factory.hpp"
#include "vo/io/kitti.hpp"
#include "vo/pipeline.hpp"

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#ifndef VO_GIT_SHA
#define VO_GIT_SHA "unknown"
#endif
#ifndef VO_BUILD_TYPE
#define VO_BUILD_TYPE "unknown"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

struct Args {
  std::string root, config, out = "results/run";
  int seq = 0, threads = 1, start = 0, frames = 0, warmup = 20, reps = 1, progress = 0;
  std::string backend = "cpu", features, matcher, ransac, dataset = "kitti", rectify = "cpu";
  bool preload = true, quiet = false;
};

[[noreturn]] void usage(const char* msg) {
  std::fprintf(stderr, "error: %s\nSee the header of apps/vo_run.cpp for options.\n", msg);
  std::exit(2);
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) usage(("missing value for " + k).c_str());
      return argv[++i];
    };
    if (k == "--root") a.root = val();
    else if (k == "--seq") a.seq = std::stoi(val());
    else if (k == "--config") a.config = val();
    else if (k == "--dataset") a.dataset = val();
    else if (k == "--rectify") a.rectify = val();
    else if (k == "--backend") a.backend = val();
    else if (k == "--features") a.features = val();
    else if (k == "--matcher") a.matcher = val();
    else if (k == "--ransac") a.ransac = val();
    else if (k == "--threads") a.threads = std::stoi(val());
    else if (k == "--start") a.start = std::stoi(val());
    else if (k == "--frames") a.frames = std::stoi(val());
    else if (k == "--warmup") a.warmup = std::stoi(val());
    else if (k == "--reps") a.reps = std::max(1, std::stoi(val()));
    else if (k == "--no-preload") a.preload = false;
    else if (k == "--out") a.out = val();
    else if (k == "--quiet") a.quiet = true;
    else if (k == "--progress") a.progress = std::max(0, std::stoi(val()));
    else if (k == "-h" || k == "--help") usage("help requested");
    else usage(("unknown option " + k).c_str());
  }
  if (a.root.empty()) usage("--root is required");
  return a;
}

std::string cpuBrand() {
#if defined(_MSC_VER)
  int r[4];
  char s[49] = {};
  __cpuid(r, 0x80000000);
  if (static_cast<unsigned>(r[0]) >= 0x80000004u) {
    for (int i = 0; i < 3; ++i) {
      __cpuid(r, 0x80000002 + i);
      std::memcpy(s + 16 * i, r, 16);
    }
    std::string b(s);
    b.erase(0, b.find_first_not_of(' '));
    return b;
  }
#endif
  const char* e = std::getenv("PROCESSOR_IDENTIFIER");
  return e ? e : "unknown";
}

std::string jsonEscape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o;
}

double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const size_t i = std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5));
  return v[i];
}

}  // namespace

int main(int argc, char** argv) {
  const Args a = parse(argc, argv);
  cv::ocl::setUseOpenCL(false);  // never let OpenCV offload to the Intel iGPU through OpenCL

  try {
    vo::VoConfig cfg;
    if (!a.config.empty() && !vo::loadConfig(a.config, cfg)) usage(("cannot read config " + a.config).c_str());
    const vo::Backend all = vo::backendFromString(a.backend);
    cfg.features = cfg.matcher = cfg.ransac = all;
    if (!a.features.empty()) cfg.features = vo::backendFromString(a.features);
    if (!a.matcher.empty()) cfg.matcher = vo::backendFromString(a.matcher);
    if (!a.ransac.empty()) cfg.ransac = vo::backendFromString(a.ransac);
    cfg.cpuThreads = a.threads;
    if (a.quiet) vo::logLevel() = vo::LogLevel::Warn;

    const bool usesCuda =
        cfg.features == vo::Backend::Cuda || cfg.matcher == vo::Backend::Cuda || cfg.ransac == vo::Backend::Cuda;
    const std::string gpu = vo::cudaDeviceSummary();
    if (usesCuda) {
      if (gpu.empty()) throw std::runtime_error("CUDA backend requested but no CUDA device is available");
      if (gpu.find("NVIDIA") == std::string::npos) throw std::runtime_error("device 0 is not an NVIDIA GPU: " + gpu);
      VO_INFO("GPU: %s", gpu.c_str());
    }

    const auto dsPtr = vo::openDataset(a.dataset, a.root, a.seq, vo::backendFromString(a.rectify), a.threads);
    const vo::IDataset& ds = *dsPtr;
    const size_t first = static_cast<size_t>(a.start);
    const size_t last = a.frames > 0 ? std::min(ds.size(), first + a.frames) : ds.size();
    if (first >= last) usage("empty frame range");
    const size_t n = last - first;
    VO_INFO("%s: frames %zu..%zu (%zu)", ds.name().c_str(), first, last - 1, n);

    std::vector<vo::StereoPair> frames;
    if (a.preload) {
      const auto t0 = Clock::now();
      frames.reserve(n);
      for (size_t i = first; i < last; ++i) frames.push_back(ds.loadPair(i));
      VO_INFO("preloaded %zu frames in %.1f s", n,
              std::chrono::duration<double>(Clock::now() - t0).count());
    }
    auto frameAt = [&](size_t k) { return a.preload ? frames[k] : ds.loadPair(first + k); };

    fs::create_directories(a.out);
    vo::saveConfig((fs::path(a.out) / "config_used.yaml").string(), cfg);

    // ---- warm-up: CUDA context creation, allocations, caches, clocks ramp-up ----
    if (a.warmup > 0) {
      vo::VoPipeline warm(cfg, ds.calib());
      const size_t w = std::min<size_t>(a.warmup, n);
      for (size_t k = 0; k < w; ++k) warm.process(frameAt(k), nullptr);
      VO_INFO("warm-up: %zu frames", w);
    }

    std::vector<std::map<std::string, double>> repMeans;
    std::vector<double> repTotals;
    std::vector<double> lastTotals;
    vo::StageTimer lastTimer;
    std::vector<vo::FrameStats> stats;
    std::vector<vo::Pose> traj;
    int failures = 0;
    std::string desc;

    for (int r = 0; r < a.reps; ++r) {
      vo::VoPipeline vo(cfg, ds.calib());
      desc = vo.description();
      vo::StageTimer timer;
      std::vector<double> totals;
      stats.clear();
      for (size_t k = 0; k < n; ++k) {
        const vo::StereoPair p = frameAt(k);  // copy-free for preload (cv::Mat is ref-counted)
        timer.beginFrame();
        const auto t0 = Clock::now();
        vo.process(p, &timer);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        timer.add("total", ms);
        timer.endFrame();
        totals.push_back(ms);
        stats.push_back(vo.lastStats());
        if (a.progress > 0 && (k % a.progress == 0 || k + 1 == n)) {
          const auto t = vo.trajectory().back().translation();
          std::printf("@progress %d %zu %zu %.3f %.4f %.4f %.4f %d\n", r, k + 1, n, ms, t.x(), t.y(), t.z(),
                      vo.lastStats().inliers);
          std::fflush(stdout);
        }
        if (!a.quiet && (k % 100 == 0 || k + 1 == n)) {
          const auto& s = vo.lastStats();
          const auto t = vo.trajectory().back().translation();
          VO_INFO("rep %d frame %zu/%zu  %.2f ms  feat %d/%d stereo %d corr %d inl %d  pos (%.1f %.1f %.1f)", r, k + 1,
                  n, ms, s.featLeft, s.featRight, s.stereoMatches, s.correspondences, s.inliers, t.x(), t.y(), t.z());
        }
      }
      std::map<std::string, double> means;
      for (const auto& st : timer.stages()) {
        double sum = 0;
        for (const auto& f : timer.frames()) {
          auto it = f.find(st);
          if (it != f.end()) sum += it->second;
        }
        means[st] = sum / n;
      }
      repMeans.push_back(means);
      repTotals.push_back(means["total"]);
      lastTotals = totals;
      lastTimer = timer;
      traj = vo.trajectory();
      failures = vo.failures();
    }

    // ---- outputs ----
    const fs::path out(a.out);
    vo::writeKittiPoses(out / "traj_est.txt", traj);
    if (ds.hasGroundTruth()) {
      std::vector<vo::Pose> gt(ds.groundTruth().begin() + first, ds.groundTruth().begin() + last);
      // Express ground truth relative to the first evaluated frame, like the estimate.
      const vo::Pose T0inv = gt.front().inverse();
      for (auto& g : gt) g = T0inv * g;
      vo::writeKittiPoses(out / "traj_gt.txt", gt);
    }
    lastTimer.writeCsv((out / "timings.csv").string());
    {
      std::ofstream f(out / "stats.csv");
      f << "frame,feat_left,feat_right,stereo_matches,points3d,temporal_matches,correspondences,hypotheses,inliers,"
           "pose_ok,rms_px\n";
      for (size_t k = 0; k < stats.size(); ++k) {
        const auto& s = stats[k];
        f << first + k << ',' << s.featLeft << ',' << s.featRight << ',' << s.stereoMatches << ',' << s.points3d << ','
          << s.temporalMatches << ',' << s.correspondences << ',' << s.hypotheses << ',' << s.inliers << ','
          << (s.poseOk ? 1 : 0) << ',' << s.rmsPx << '\n';
      }
    }

    std::vector<std::string> stageNames = lastTimer.stages();
    std::ofstream js(out / "summary.json");
    js << "{\n";
    js << "  \"sequence\": \"" << ds.name() << "\",\n";
    js << "  \"first_frame\": " << first << ", \"frames\": " << n << ",\n";
    js << "  \"pipeline\": \"" << jsonEscape(desc) << "\",\n";
    js << "  \"reps\": " << a.reps << ", \"warmup\": " << a.warmup << ", \"preload\": " << (a.preload ? "true" : "false")
       << ",\n";
    js << "  \"pose_failures\": " << failures << ",\n";
    js << "  \"total_ms_median_of_rep_means\": " << median(repTotals) << ",\n";
    js << "  \"fps\": " << (median(repTotals) > 0 ? 1000.0 / median(repTotals) : 0) << ",\n";
    js << "  \"total_ms_p50\": " << median(lastTotals) << ", \"total_ms_p95\": " << percentile(lastTotals, 0.95)
       << ",\n";
    js << "  \"stage_ms_mean\": {";
    for (size_t i = 0; i < stageNames.size(); ++i) {
      std::vector<double> v;
      for (const auto& m : repMeans) v.push_back(m.count(stageNames[i]) ? m.at(stageNames[i]) : 0.0);
      js << (i ? ", " : "") << "\"" << stageNames[i] << "\": " << median(v);
    }
    js << "},\n";
    js << "  \"env\": {\n";
    js << "    \"gpu\": \"" << jsonEscape(gpu) << "\",\n";
    js << "    \"cpu\": \"" << jsonEscape(cpuBrand()) << "\",\n";
    js << "    \"opencv\": \"" << CV_VERSION << "\",\n";
#if defined(_MSC_FULL_VER)
    js << "    \"compiler\": \"MSVC " << _MSC_FULL_VER << "\",\n";
#else
    js << "    \"compiler\": \"other\",\n";
#endif
    js << "    \"build_type\": \"" << VO_BUILD_TYPE << "\",\n";
    js << "    \"git_sha\": \"" << VO_GIT_SHA << "\"\n";
    js << "  }\n}\n";
    js.close();

    std::printf("%s | %s | %zu frames | %.2f ms/frame (%.1f FPS) | pose failures %d | out: %s\n", ds.name().c_str(),
                desc.c_str(), n, median(repTotals), median(repTotals) > 0 ? 1000.0 / median(repTotals) : 0.0,
                failures, a.out.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
