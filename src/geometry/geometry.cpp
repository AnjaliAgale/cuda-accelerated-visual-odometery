#include "vo/geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>

#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

#include "vo/core/log.hpp"

namespace vo {

std::vector<Match> filterMatches(const std::vector<NnResult>& fwd, const std::vector<NnResult>* bwd,
                                 const MatchParams& p) {
  std::vector<Match> out;
  out.reserve(fwd.size());
  for (int i = 0; i < static_cast<int>(fwd.size()); ++i) {
    const NnResult& r = fwd[i];
    if (r.bestIdx < 0 || r.best > p.maxHamming) continue;
    if (r.second < (1 << 20) && !(static_cast<float>(r.best) < p.ratio * static_cast<float>(r.second)))
      continue;
    if (bwd && p.mutualCheck && (*bwd)[r.bestIdx].bestIdx != i) continue;
    out.push_back({i, r.bestIdx, r.best});
  }
  return out;
}

MatchConstraint stereoConstraint(const MatchParams& p) {
  MatchConstraint c;
  c.mode = MatchMode::Stereo;
  c.maxDy = p.stereoMaxDy;
  c.minDisp = p.minDisparity;
  c.maxDisp = p.maxDisparity;
  c.maxOctaveDiff = 0;
  return c;
}

MatchConstraint temporalConstraint(const MatchParams& p) {
  MatchConstraint c;
  c.mode = MatchMode::Temporal;
  c.radius = p.temporalRadius;
  c.maxOctaveDiff = 1;
  return c;
}

// ---------------------------------------------------------------------------------------
namespace {

int sad(const cv::Mat& L, const cv::Mat& R, int xl, int xr, int y, int hw) {
  int s = 0;
  for (int dy = -hw; dy <= hw; ++dy) {
    const uint8_t* a = L.ptr<uint8_t>(y + dy);
    const uint8_t* b = R.ptr<uint8_t>(y + dy);
    for (int dx = -hw; dx <= hw; ++dx) s += std::abs(a[xl + dx] - b[xr + dx]);
  }
  return s;
}

}  // namespace

void triangulateStereo(const Features& left, const Features& right, const std::vector<Match>& m,
                       const cv::Mat& L, const cv::Mat& R, const StereoCalib& cal,
                       const StereoParams& p, std::vector<Eigen::Vector3d>& pts) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  pts.assign(left.size(), Eigen::Vector3d(nan, nan, nan));
  const double maxDepth = p.maxDepthBaselines * cal.baseline;
  const int hw = p.sadHalfWin;
  for (const Match& mm : m) {
    const Keypoint& kl = left.kps[mm.query];
    const Keypoint& kr = right.kps[mm.train];
    double d = static_cast<double>(kl.x) - kr.x;
    const int xl = static_cast<int>(std::lround(kl.x)), y = static_cast<int>(std::lround(kl.y));

    if (p.subpixel) {
      const int s = (1 << kl.octave) + 1;
      const int d0 = static_cast<int>(std::lround(d));
      const int dLo = std::max(1, d0 - s), dHi = d0 + s;
      // Window must fit in both images for every candidate disparity (+-1 for the parabola).
      if (y - hw >= 0 && y + hw < L.rows && xl + hw < L.cols && xl - dHi - 1 - hw >= 0) {
        int bestD = -1, bestC = std::numeric_limits<int>::max();
        for (int dd = dLo; dd <= dHi; ++dd) {
          const int c = sad(L, R, xl, xl - dd, y, hw);
          if (c < bestC) { bestC = c; bestD = dd; }
        }
        double sub = bestD;
        if (bestD - 1 >= 1) {
          const double cm = sad(L, R, xl, xl - (bestD - 1), y, hw);
          const double cp = sad(L, R, xl, xl - (bestD + 1), y, hw);
          const double den = cm - 2.0 * bestC + cp;
          if (den > 0) sub += std::clamp(0.5 * (cm - cp) / den, -0.5, 0.5);
        }
        d = sub;
      }
    }
    if (d < 0.5) continue;
    const double Z = cal.fx * cal.baseline / d;
    if (Z < p.minDepth || Z > maxDepth) continue;
    pts[mm.query] = Eigen::Vector3d((kl.x - cal.cx) * Z / cal.fx, (kl.y - cal.cy) * Z / cal.fy, Z);
  }
}

// ---------------------------------------------------------------------------------------
std::vector<Hypothesis> generateP3PHypotheses(const std::vector<Correspondence>& corr,
                                              const StereoCalib& cal, int samples, unsigned seed, int threads) {
  std::vector<Hypothesis> hyps;
  const int n = static_cast<int>(corr.size());
  if (n < 4) return hyps;
  // 1) Draw all minimal samples sequentially (mt19937 output is fully specified by the standard).
  std::vector<std::array<int, 3>> ids(samples);
  std::mt19937 rng(seed);
  for (auto& id : ids) {
    id[0] = static_cast<int>(rng() % n);
    do { id[1] = static_cast<int>(rng() % n); } while (id[1] == id[0]);
    do { id[2] = static_cast<int>(rng() % n); } while (id[2] == id[0] || id[2] == id[1]);
  }
  // 2) Solve the samples in parallel; 3) concatenate in sample order -> identical for any thread count.
  std::vector<std::vector<Hypothesis>> per(samples);
  const cv::Matx33d K(cal.fx, 0, cal.cx, 0, cal.fy, cal.cy, 0, 0, 1);
  (void)threads;
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(dynamic, 8)
  for (int s = 0; s < samples; ++s) {
    std::vector<cv::Point3d> obj(3);
    std::vector<cv::Point2d> img(3);
    std::vector<cv::Mat> rvecs, tvecs;
    for (int k = 0; k < 3; ++k) {
      const auto& c = corr[ids[s][k]];
      obj[k] = {c.p3.x(), c.p3.y(), c.p3.z()};
      img[k] = {c.uv.x(), c.uv.y()};
    }
    int ns = 0;
    try {
      ns = cv::solveP3P(obj, img, K, cv::noArray(), rvecs, tvecs, cv::SOLVEPNP_P3P);
    } catch (const cv::Exception&) {
      continue;  // degenerate sample (e.g. collinear points)
    }
    for (int k = 0; k < ns; ++k) {
      cv::Matx33d Rm;
      cv::Rodrigues(rvecs[k], Rm);
      const cv::Vec3d t(tvecs[k].at<double>(0), tvecs[k].at<double>(1), tvecs[k].at<double>(2));
      if (!std::isfinite(t[0]) || !std::isfinite(t[1]) || !std::isfinite(t[2])) continue;
      Hypothesis h;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) h.R[r * 3 + c] = static_cast<float>(Rm(r, c));
        h.t[r] = static_cast<float>(t[r]);
      }
      per[s].push_back(h);
    }
  }
  hyps.reserve(static_cast<size_t>(samples) * 2);
  for (const auto& v : per) hyps.insert(hyps.end(), v.begin(), v.end());
  return hyps;
}

namespace {

Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d S;
  S << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return S;
}

std::vector<int> inliersOf(const std::vector<Correspondence>& corr, const StereoCalib& cal,
                           const Eigen::Isometry3d& T, double thPx) {
  std::vector<int> idx;
  for (int i = 0; i < static_cast<int>(corr.size()); ++i) {
    const Eigen::Vector3d P = T * corr[i].p3;
    if (P.z() <= 0.01) continue;
    const double du = cal.fx * P.x() / P.z() + cal.cx - corr[i].uv.x();
    const double dv = cal.fy * P.y() / P.z() + cal.cy - corr[i].uv.y();
    const double th = thPx * corr[i].scale;
    if (du * du + dv * dv < th * th) idx.push_back(i);
  }
  return idx;
}

}  // namespace

double refinePose(const std::vector<Correspondence>& corr, const std::vector<int>& idx,
                  const StereoCalib& cal, int iters, double huberPx, Eigen::Isometry3d& T) {
  double rms = 0;
  for (int it = 0; it <= iters; ++it) {
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
    double sq = 0;
    int used = 0;
    for (int i : idx) {
      const Correspondence& c = corr[i];
      const Eigen::Vector3d P = T * c.p3;
      if (P.z() <= 0.01) continue;
      const double iz = 1.0 / P.z();
      const Eigen::Vector2d proj(cal.fx * P.x() * iz + cal.cx, cal.fy * P.y() * iz + cal.cy);
      const double invS = 1.0 / c.scale;
      const Eigen::Vector2d r = (proj - c.uv) * invS;  // normalised by pyramid scale
      const double e = r.norm();
      sq += (proj - c.uv).squaredNorm();
      ++used;
      const double w = e <= huberPx ? 1.0 : huberPx / e;
      Eigen::Matrix<double, 2, 3> Jp;
      Jp << cal.fx * iz, 0, -cal.fx * P.x() * iz * iz, 0, cal.fy * iz, -cal.fy * P.y() * iz * iz;
      Jp *= invS;
      Eigen::Matrix<double, 3, 6> Jx;
      Jx.leftCols<3>().setIdentity();
      Jx.rightCols<3>() = -skew(P);
      const Eigen::Matrix<double, 2, 6> J = Jp * Jx;
      H.noalias() += w * J.transpose() * J;
      g.noalias() += w * J.transpose() * r;
    }
    rms = used ? std::sqrt(sq / used) : 0;
    if (it == iters || used < 6) break;
    H.diagonal().array() += 1e-9;
    const Eigen::Matrix<double, 6, 1> dx = H.ldlt().solve(-g);
    if (!dx.allFinite()) break;
    const Eigen::Vector3d v = dx.head<3>(), w = dx.tail<3>();
    const double ang = w.norm();
    const Eigen::Matrix3d dR =
        ang > 1e-12 ? Eigen::AngleAxisd(ang, w / ang).toRotationMatrix() : Eigen::Matrix3d::Identity();
    Eigen::Isometry3d Tn = Eigen::Isometry3d::Identity();
    Tn.linear() = dR * T.linear();
    Tn.translation() = dR * T.translation() + v;
    T = Tn;
    if (dx.norm() < 1e-10) break;
  }
  return rms;
}

PoseResult estimatePoseRansac(const std::vector<Correspondence>& corr, const StereoCalib& cal,
                              const PoseParams& p, unsigned seed, IHypothesisScorer& scorer,
                              StageTimer* timer) {
  PoseResult res;
  if (static_cast<int>(corr.size()) < std::max(6, p.minInliers)) return res;

  int bestH = -1, bestCount = 0;
  std::vector<Hypothesis> hyps;
  {
    ScopedTimer t(timer, "ransac");
    {
      ScopedTimer tg(timer, "ransac_p3p");
      hyps = generateP3PHypotheses(corr, cal, p.ransacIters, seed, p.threads);
    }
    std::vector<int> counts;
    const Intrinsics K{static_cast<float>(cal.fx), static_cast<float>(cal.fy),
                       static_cast<float>(cal.cx), static_cast<float>(cal.cy)};
    {
      ScopedTimer ts(timer, "ransac_score");
      scorer.score(hyps, corr, K, p.inlierPx, counts);
    }
    for (int h = 0; h < static_cast<int>(counts.size()); ++h)
      if (counts[h] > bestCount) { bestCount = counts[h]; bestH = h; }
  }
  res.hypotheses = static_cast<int>(hyps.size());
  if (bestH < 0 || bestCount < p.minInliers) return res;

  ScopedTimer t(timer, "refine");
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  Eigen::Matrix3d R;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) R(r, c) = hyps[bestH].R[r * 3 + c];
  // Re-orthonormalise the float rotation.
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
  R = svd.matrixU() * svd.matrixV().transpose();
  T.linear() = R;
  T.translation() = Eigen::Vector3d(hyps[bestH].t[0], hyps[bestH].t[1], hyps[bestH].t[2]);

  std::vector<int> in = inliersOf(corr, cal, T, p.inlierPx);
  refinePose(corr, in, cal, p.refineIters, p.huberPx, T);
  in = inliersOf(corr, cal, T, p.inlierPx);
  res.rmsPx = refinePose(corr, in, cal, p.refineIters, p.huberPx, T);
  res.inliers = static_cast<int>(in.size());
  res.T_cur_prev = T;
  res.ok = res.inliers >= p.minInliers;
  return res;
}

PoseResult estimatePoseOpenCv(const std::vector<Correspondence>& corr, const StereoCalib& cal,
                              const PoseParams& p, StageTimer* timer) {
  PoseResult res;
  if (static_cast<int>(corr.size()) < std::max(6, p.minInliers)) return res;
  std::vector<cv::Point3d> obj;
  std::vector<cv::Point2d> img;
  obj.reserve(corr.size());
  img.reserve(corr.size());
  for (const auto& c : corr) {
    obj.emplace_back(c.p3.x(), c.p3.y(), c.p3.z());
    img.emplace_back(c.uv.x(), c.uv.y());
  }
  const cv::Matx33d K(cal.fx, 0, cal.cx, 0, cal.fy, cal.cy, 0, 0, 1);
  cv::Mat rvec, tvec;
  std::vector<int> inl;
  bool ok;
  {
    ScopedTimer t(timer, "ransac");
    cv::setRNGSeed(static_cast<int>(p.seed));
    ok = cv::solvePnPRansac(obj, img, K, cv::noArray(), rvec, tvec, false, p.ransacIters,
                            p.inlierPx, 0.999, inl, cv::SOLVEPNP_P3P);
  }
  if (!ok || static_cast<int>(inl.size()) < p.minInliers) return res;
  {
    ScopedTimer t(timer, "refine");
    std::vector<cv::Point3d> o2;
    std::vector<cv::Point2d> i2;
    for (int i : inl) { o2.push_back(obj[i]); i2.push_back(img[i]); }
    cv::solvePnPRefineLM(o2, i2, K, cv::noArray(), rvec, tvec);
  }
  cv::Matx33d Rm;
  cv::Rodrigues(rvec, Rm);
  Eigen::Matrix3d R;
  cv::cv2eigen(Rm, R);
  res.T_cur_prev.linear() = R;
  res.T_cur_prev.translation() =
      Eigen::Vector3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
  res.inliers = static_cast<int>(inl.size());
  res.ok = true;
  return res;
}

}  // namespace vo
