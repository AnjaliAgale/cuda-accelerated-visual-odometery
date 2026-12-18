#include <cmath>

#include "vo/features/shared.hpp"

namespace vo {
namespace {

// Small portable LCG (Numerical Recipes constants) + Box-Muller, so the
// pattern is identical on every compiler/standard library.
struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  double uniform() {  // (0, 1)
    s = 1664525u * s + 1013904223u;
    return (static_cast<double>(s >> 8) + 0.5) / 16777216.0;
  }
  double gaussian() {
    const double u1 = uniform(), u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
};

int clampPattern(double v) {
  // BRIEF "G II" sampling: isotropic Gaussian, sigma^2 = S^2 / 25 with S = 31 (sigma = 6.2).
  const long r = std::lround(v * 6.2);
  return static_cast<int>(r < -13 ? -13 : (r > 13 ? 13 : r));
}

OrbTables build() {
  OrbTables T;
  T.base.resize(kBriefPairs * 4);
  Lcg rng(0x0BADC0DEu);
  for (int i = 0; i < kBriefPairs; ++i) {
    int ax, ay, bx, by;
    do {
      ax = clampPattern(rng.gaussian());
      ay = clampPattern(rng.gaussian());
      bx = clampPattern(rng.gaussian());
      by = clampPattern(rng.gaussian());
    } while (ax == bx && ay == by);  // a test comparing a pixel with itself is useless
    T.base[i * 4 + 0] = static_cast<int8_t>(ax);
    T.base[i * 4 + 1] = static_cast<int8_t>(ay);
    T.base[i * 4 + 2] = static_cast<int8_t>(bx);
    T.base[i * 4 + 3] = static_cast<int8_t>(by);
  }
  T.rotated.resize(static_cast<size_t>(kAngleBins) * kBriefPairs * 4);
  for (int b = 0; b < kAngleBins; ++b) {
    const double th = b * 6.283185307179586 / kAngleBins;
    const double c = std::cos(th), s = std::sin(th);
    for (int i = 0; i < kBriefPairs * 2; ++i) {
      const double x = T.base[i * 2 + 0], y = T.base[i * 2 + 1];
      T.rotated[(static_cast<size_t>(b) * kBriefPairs * 2 + i) * 2 + 0] =
          static_cast<int8_t>(std::lround(c * x - s * y));
      T.rotated[(static_cast<size_t>(b) * kBriefPairs * 2 + i) * 2 + 1] =
          static_cast<int8_t>(std::lround(s * x + c * y));
    }
  }
  return T;
}

}  // namespace

const OrbTables& orbTables() {
  static const OrbTables T = build();  // thread-safe static init (C++11)
  return T;
}

}  // namespace vo
