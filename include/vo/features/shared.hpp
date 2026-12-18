#pragma once
// Definitions shared bit-for-bit by the own-CPU and CUDA feature code.
// Everything here is integer-exact or a host-generated table that the GPU copies,
// so CPU and GPU produce identical keypoints and (almost always) identical descriptors.
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#define VO_HD __host__ __device__ __forceinline__
#else
#define VO_HD inline
#endif

namespace vo {

constexpr int kFastCircle = 16;
constexpr int kFastArc = 9;            // FAST-9: 9 contiguous brighter/darker pixels
constexpr int kAngleBins = 30;         // rBRIEF orientation quantisation (12 degrees)
constexpr int kOrbPatchRadius = 15;    // intensity-centroid patch radius
constexpr int kBriefPairs = 256;

// FAST Bresenham circle of radius 3, clockwise from 12 o'clock.
VO_HD int fastDx(int i) {
  const int d[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
  return d[i];
}
VO_HD int fastDy(int i) {
  const int d[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};
  return d[i];
}

// FAST-9 score for the pixel whose 16 circle values are v[] and centre is c.
// Returns 0 if not a corner, else Rosten's SAD score:
// max(sum over brighter (v - c - t), sum over darker (c - v - t)) >= 9.
VO_HD int fastScore(const int* v, int c, int t) {
  int brightMask = 0, darkMask = 0, sumB = 0, sumD = 0;
  for (int i = 0; i < kFastCircle; ++i) {
    if (v[i] > c + t) { brightMask |= 1 << i; sumB += v[i] - c - t; }
    else if (v[i] < c - t) { darkMask |= 1 << i; sumD += c - v[i] - t; }
  }
  // Need >= 9 contiguous set bits on the circular 16-bit ring.
  const unsigned b2 = static_cast<unsigned>(brightMask) | (static_cast<unsigned>(brightMask) << 16);
  const unsigned d2 = static_cast<unsigned>(darkMask) | (static_cast<unsigned>(darkMask) << 16);
  bool corner = false;
  const unsigned arc = (1u << kFastArc) - 1u;
  for (int s = 0; s < kFastCircle && !corner; ++s)
    corner = ((b2 >> s) & arc) == arc || ((d2 >> s) & arc) == arc;
  if (!corner) return 0;
  return sumB > sumD ? sumB : sumD;
}

// Deterministic non-maximum suppression order: a beats b if higher score,
// or equal score and smaller raster index.
VO_HD bool fastBeats(int scoreA, int idxA, int scoreB, int idxB) {
  return scoreA > scoreB || (scoreA == scoreB && idxA < idxB);
}

// Orientation bin from intensity-centroid moments (float atan2 on both CPU and GPU).
VO_HD int angleBinFromMoments(int m10, int m01) {
  const float twoPi = 6.28318530717958647692f;
#ifdef __CUDA_ARCH__
  float a = atan2f(static_cast<float>(m01), static_cast<float>(m10));
#else
  float a = static_cast<float>(std::atan2(static_cast<float>(m01), static_cast<float>(m10)));
#endif
  if (a < 0.f) a += twoPi;
  int bin = static_cast<int>(a * (kAngleBins / twoPi) + 0.5f);
  return bin % kAngleBins;
}

// Rotated BRIEF test pairs: table[(bin * 256 + i) * 4 + {0,1,2,3}] = ax, ay, bx, by.
struct OrbTables {
  std::vector<int8_t> rotated;  // kAngleBins * kBriefPairs * 4
  std::vector<int8_t> base;     // kBriefPairs * 4 (bin 0, unrotated)
};
const OrbTables& orbTables();   // built once, deterministic (own LCG, no std distributions)

// Offsets (du, dv) of the circular orientation patch: rowHalfWidth[dv + R] = max |du| on that row.
VO_HD int orbRowHalfWidth(int dv) {
  // floor(sqrt(R^2 - dv^2)) for R = 15, precomputed so CPU and GPU agree exactly.
  const int w[31] = {0,  5,  7,  9,  10, 11, 12, 12, 13, 13, 14, 14, 14, 14, 14, 15,
                     14, 14, 14, 14, 14, 13, 13, 12, 12, 11, 10, 9,  7,  5,  0};
  return w[dv + kOrbPatchRadius];
}

// ---- Matching constraints (used identically by CPU and GPU matchers) ----
enum class MatchMode : int { Stereo = 0, Temporal = 1, None = 2 };

struct MatchConstraint {
  MatchMode mode = MatchMode::None;
  float maxDy = 2.f;         // stereo: row band (level-0 px), scaled by 2^octave
  float minDisp = 1.f;       // stereo: x_left - x_right range
  float maxDisp = 160.f;
  float radius = 180.f;      // temporal: max displacement
  int maxOctaveDiff = 1;
};

// qx.. = query keypoint, tx.. = train keypoint. reversed = query is the right/previous image,
// i.e. the roles in the stereo disparity are swapped (used for the mutual check).
VO_HD bool admissible(const MatchConstraint& c, bool reversed, float qx, float qy, int qo, float tx,
                      float ty, int to) {
  if (c.mode == MatchMode::None) return true;
  const int od = qo > to ? qo - to : to - qo;
  if (od > c.maxOctaveDiff) return false;
  if (c.mode == MatchMode::Stereo) {
    const int oMax = qo > to ? qo : to;
    const float dy = qy > ty ? qy - ty : ty - qy;
    if (dy > c.maxDy * static_cast<float>(1 << oMax)) return false;
    const float disp = reversed ? (tx - qx) : (qx - tx);  // x_left - x_right
    return disp >= c.minDisp && disp <= c.maxDisp;
  }
  // Temporal. Keypoint coordinates are integers (lx * 2^octave) for own features,
  // so these products are exact in float and FMA contraction cannot change the result.
  const float dx = qx - tx, dy = qy - ty;
  return dx * dx + dy * dy <= c.radius * c.radius;
}

}  // namespace vo
