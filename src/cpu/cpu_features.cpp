#include "vo/features/cpu_features.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>

#include "vo/features/shared.hpp"

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace vo::cpu {
namespace {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline int popcount64(uint64_t x) {
#if defined(_MSC_VER)
  return static_cast<int>(__popcnt64(x));
#else
  return __builtin_popcountll(x);
#endif
}

}  // namespace

void blur5(const cv::Mat& src, cv::Mat& dst, int threads) {
  CV_Assert(src.type() == CV_8UC1);
  const int w = src.cols, h = src.rows;
  cv::Mat tmp(h, w, CV_32S);
  dst.create(h, w, CV_8UC1);
  (void)threads;
#pragma omp parallel for num_threads(threads) if (threads > 1)
  for (int y = 0; y < h; ++y) {
    const uint8_t* s = src.ptr<uint8_t>(y);
    int* t = tmp.ptr<int>(y);
    for (int x = 0; x < w; ++x) {
      t[x] = s[clampi(x - 2, 0, w - 1)] + 4 * s[clampi(x - 1, 0, w - 1)] + 6 * s[x] +
             4 * s[clampi(x + 1, 0, w - 1)] + s[clampi(x + 2, 0, w - 1)];
    }
  }
#pragma omp parallel for num_threads(threads) if (threads > 1)
  for (int y = 0; y < h; ++y) {
    const int* r0 = tmp.ptr<int>(clampi(y - 2, 0, h - 1));
    const int* r1 = tmp.ptr<int>(clampi(y - 1, 0, h - 1));
    const int* r2 = tmp.ptr<int>(y);
    const int* r3 = tmp.ptr<int>(clampi(y + 1, 0, h - 1));
    const int* r4 = tmp.ptr<int>(clampi(y + 2, 0, h - 1));
    uint8_t* d = dst.ptr<uint8_t>(y);
    for (int x = 0; x < w; ++x)
      d[x] = static_cast<uint8_t>((r0[x] + 4 * r1[x] + 6 * r2[x] + 4 * r3[x] + r4[x] + 128) >> 8);
  }
}

void buildPyramid(const cv::Mat& img, int levels, std::vector<cv::Mat>& level,
                  std::vector<cv::Mat>& blurred, int threads) {
  level.resize(levels);
  blurred.resize(levels);
  level[0] = img;
  for (int k = 0; k < levels; ++k) {
    blur5(level[k], blurred[k], threads);
    if (k + 1 < levels) {
      const int w = level[k].cols / 2, h = level[k].rows / 2;
      level[k + 1].create(h, w, CV_8UC1);
      for (int y = 0; y < h; ++y) {
        const uint8_t* s = blurred[k].ptr<uint8_t>(2 * y);
        uint8_t* d = level[k + 1].ptr<uint8_t>(y);
        for (int x = 0; x < w; ++x) d[x] = s[2 * x];
      }
    }
  }
}

void fastScoreMap(const cv::Mat& img, int t, int border, cv::Mat& score, int threads) {
  CV_Assert(img.type() == CV_8UC1);
  const int w = img.cols, h = img.rows;
  score.create(h, w, CV_32S);
  score.setTo(0);
  const int b = std::max(border, 3);
  (void)threads;
#pragma omp parallel for num_threads(threads) if (threads > 1)
  for (int y = b; y < h - b; ++y) {
    int* out = score.ptr<int>(y);
    for (int x = b; x < w - b; ++x) {
      const int c = img.at<uint8_t>(y, x);
      int v[kFastCircle];
      for (int i = 0; i < kFastCircle; ++i) v[i] = img.at<uint8_t>(y + fastDy(i), x + fastDx(i));
      out[x] = fastScore(v, c, t);
    }
  }
}

void selectCellMaxima(const cv::Mat& score, int cellSize, int octave, std::vector<Keypoint>& out) {
  const int w = score.cols, h = score.rows;
  const int cw = (w + cellSize - 1) / cellSize, ch = (h + cellSize - 1) / cellSize;
  for (int cy = 0; cy < ch; ++cy) {
    for (int cx = 0; cx < cw; ++cx) {
      int bestS = 0, bestIdx = -1;
      const int y1 = std::min(h, (cy + 1) * cellSize), x1 = std::min(w, (cx + 1) * cellSize);
      for (int y = cy * cellSize; y < y1; ++y) {
        for (int x = cx * cellSize; x < x1; ++x) {
          const int s = score.at<int>(y, x);
          if (s == 0) continue;
          const int idx = y * w + x;
          bool isMax = true;
          for (int dy = -1; dy <= 1 && isMax; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              if (!dx && !dy) continue;
              const int yy = y + dy, xx = x + dx;
              if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
              const int sn = score.at<int>(yy, xx);
              if (sn && !fastBeats(s, idx, sn, yy * w + xx)) { isMax = false; break; }
            }
          if (isMax && (bestIdx < 0 || fastBeats(s, idx, bestS, bestIdx))) {
            bestS = s;
            bestIdx = idx;
          }
        }
      }
      if (bestIdx >= 0) {
        Keypoint k;
        k.lx = bestIdx % w;
        k.ly = bestIdx / w;
        k.octave = octave;
        k.x = static_cast<float>(k.lx << octave);
        k.y = static_cast<float>(k.ly << octave);
        k.score = bestS;
        out.push_back(k);
      }
    }
  }
}

static bool canonicalLess(const Keypoint& a, const Keypoint& b) {
  if (a.score != b.score) return a.score > b.score;
  if (a.octave != b.octave) return a.octave < b.octave;
  if (a.ly != b.ly) return a.ly < b.ly;
  return a.lx < b.lx;
}

std::vector<int> canonicalOrder(const std::vector<Keypoint>& kps) {
  std::vector<int> idx(kps.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return canonicalLess(kps[a], kps[b]); });
  return idx;
}

void sortAndCap(std::vector<Keypoint>& kps, int maxN) {
  std::sort(kps.begin(), kps.end(), canonicalLess);
  if (maxN > 0 && static_cast<int>(kps.size()) > maxN) kps.resize(maxN);
}

void describe(const std::vector<cv::Mat>& blurred, std::vector<Keypoint>& kps, cv::Mat& desc,
              int threads) {
  const OrbTables& T = orbTables();
  const int n = static_cast<int>(kps.size());
  desc.create(n, kDescBytes, CV_8U);
  (void)threads;
#pragma omp parallel for num_threads(threads) if (threads > 1)
  for (int i = 0; i < n; ++i) {
    Keypoint& k = kps[i];
    const cv::Mat& img = blurred[k.octave];
    // Intensity centroid on the circular patch of radius 15.
    int m10 = 0, m01 = 0;
    for (int dv = -kOrbPatchRadius; dv <= kOrbPatchRadius; ++dv) {
      const uint8_t* row = img.ptr<uint8_t>(k.ly + dv);
      const int hw = orbRowHalfWidth(dv);
      for (int du = -hw; du <= hw; ++du) {
        const int I = row[k.lx + du];
        m10 += du * I;
        m01 += dv * I;
      }
    }
    k.angleBin = angleBinFromMoments(m10, m01);
    k.angle = k.angleBin * (360.0f / kAngleBins);
    const int8_t* pat = &T.rotated[static_cast<size_t>(k.angleBin) * kBriefPairs * 4];
    uint8_t* d = desc.ptr<uint8_t>(i);
    for (int byte = 0; byte < kDescBytes; ++byte) {
      uint8_t v = 0;
      for (int bit = 0; bit < 8; ++bit) {
        const int8_t* p = pat + (byte * 8 + bit) * 4;
        const int a = img.at<uint8_t>(k.ly + p[1], k.lx + p[0]);
        const int b = img.at<uint8_t>(k.ly + p[3], k.lx + p[2]);
        v |= static_cast<uint8_t>((a < b) << bit);
      }
      d[byte] = v;
    }
  }
}

int hamming(const uint8_t* a, const uint8_t* b) {
  int d = 0;
  for (int i = 0; i < kDescBytes; i += 8) {
    uint64_t x, y;
    std::memcpy(&x, a + i, 8);
    std::memcpy(&y, b + i, 8);
    d += popcount64(x ^ y);
  }
  return d;
}

}  // namespace vo::cpu
