#pragma once
// Own CPU implementation of the feature front-end (baseline B).
// Each function is the reference ("oracle") for the matching CUDA kernel.
#include <vector>

#include <opencv2/core.hpp>

#include "vo/core/config.hpp"
#include "vo/core/types.hpp"

namespace vo::cpu {

// Integer 5-tap binomial blur [1 4 6 4 1]/16 in x then y, clamped borders,
// result = (sum + 128) >> 8. Exact; the CUDA kernels compute the same integers.
void blur5(const cv::Mat& src, cv::Mat& dst, int threads = 1);

// level[0] = img; blurred[k] = blur5(level[k]); level[k+1](x,y) = blurred[k](2x,2y).
void buildPyramid(const cv::Mat& img, int levels, std::vector<cv::Mat>& level,
                  std::vector<cv::Mat>& blurred, int threads = 1);

// FAST-9 score map (CV_32S), 0 where not a corner or within `border` of the edge.
void fastScoreMap(const cv::Mat& img, int threshold, int border, cv::Mat& score, int threads = 1);

// 3x3 non-maximum suppression + best corner per cellSize x cellSize cell.
// Appends keypoints with level-0 coordinates (lx << octave).
void selectCellMaxima(const cv::Mat& score, int cellSize, int octave, std::vector<Keypoint>& out);

// Canonical order: score desc, octave asc, ly asc, lx asc. Then keep the first maxN.
void sortAndCap(std::vector<Keypoint>& kps, int maxN);
std::vector<int> canonicalOrder(const std::vector<Keypoint>& kps);  // permutation, same order

// Intensity-centroid orientation bin + 256-bit rotated BRIEF on the blurred level images.
void describe(const std::vector<cv::Mat>& blurred, std::vector<Keypoint>& kps, cv::Mat& desc,
              int threads = 1);

int hamming(const uint8_t* a, const uint8_t* b);  // 32-byte descriptors

}  // namespace vo::cpu
