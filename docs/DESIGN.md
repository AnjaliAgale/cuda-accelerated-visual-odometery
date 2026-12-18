# Design

## Pipeline (per stereo frame *t*)
| # | Stage | Timer key | CPU (baseline B) | CUDA |
|---|---|---|---|---|
| 1 | Rectify | — (done in the loader, outside the timed loop) | KITTI: identity (already rectified). EuRoC: `cpu::remapBilinear` | `remapKernel` (`cuda::Remapper`, maps resident on the device) |
| 2 | Pyramid: 3 levels, factor 2, integer 5-tap binomial blur | `pyramid` | `cpu::buildPyramid` | `blurFusedKernel` (shared-memory tile, blur and downsample fused) |
| 3 | FAST-9 score + 3×3 NMS + best corner per 16×16 cell, top 2000 | `fast` | `cpu::fastScoreMap`, `selectCellMaxima` | `fastScoreKernel`, `selectCellsKernel` (one warp per cell, shuffle reduction, atomic append) |
| 4 | Orientation (intensity centroid, r = 15) + 256-bit rotated BRIEF (30 angle bins) | `orb` | `cpu::describe` | `orbKernel` (one warp per keypoint; lane *j* produces descriptor byte *j*) |
| 5 | Stereo matching: same octave, \|Δy\| ≤ 2·2^o, disparity 1–160, ratio 0.8, mutual check | `stereo_match` | `CpuMatcher` | `nnKernel` (one thread per query, train tiles in shared memory, `__popc`) |
| 6 | Sub-pixel disparity (11×11 SAD + parabola), triangulation Z = f·b/d | `triangulate` | CPU | CPU (cheap) |
| 7 | Temporal matching, left(t−1) → left(t), radius 180 px | `temporal_match` | `CpuMatcher` | `nnKernel` |
| 8 | P3P-RANSAC: 256 fixed samples, up to 4 hypotheses each, scored over all correspondences | `ransac`, `ransac_score` | `CpuScorer` | `scoreKernel` (one block per hypothesis, block reduction) |
| 9 | Huber Gauss-Newton refinement on the inliers (twice) | `refine` | Eigen | CPU (6×6 system) |
| 10 | Pose composition T_w,t = T_w,t−1 · (T_t,t−1)⁻¹ | — | — | — |

If the pose fails (fewer than 15 inliers, or more than 5 m per frame), the previous motion is reused (constant-velocity model) and counted in `pose_failures`.

## Why these choices
- **Pyramid factor 2 rather than ORB's 1.2:** downsampling is then exactly "take every second pixel", so CPU and GPU agree bit for bit, and pyramid coordinates map to integer level-0 coordinates. The cost is a coarser scale space. Inlier thresholds and refinement weights therefore scale with 2^octave, as ORB-SLAM does with σ² per level.
- **Integer blur, integer FAST score:** every CPU-vs-GPU comparison for the pyramid, FAST and keypoints can be *exact*, which makes kernel bugs obvious. Rounding is `(sum + 128) >> 8` on both sides.
- **Deterministic tie-breaking everywhere:**
  - NMS and cell selection: higher score wins, then lower raster index.
  - Keypoint order: score, octave, row, column.
  - Matching: lowest train index wins.
  - RANSAC: the lowest hypothesis index wins, and the random seed is `seed + frame index`.

  GPU atomics produce keypoints in arbitrary order, so the host sorts them into the canonical order.
- **Orientation bins:** both sides use float `atan2` (GPU `atan2f` is within 2 ulp). The angle is quantised into 30 bins, and the rotated test patterns come from one host-generated table that is copied to the GPU. A bin can differ only when the angle lies within a few ulp of a bin boundary (target ≥ 99 % identical).
- **RANSAC scoring:** the CUDA kernel uses `__fmul_rn` / `__fadd_rn` / `__fdiv_rn` in the same order as the CPU float code. This prevents FMA contraction, so inlier counts are identical. With the same hypotheses, both backends therefore choose the same model.
- **Hypotheses generated on the CPU:** P3P via OpenCV `solveP3P`. Scoring is the parallel part, O(hypotheses × correspondences). A GPU P3P solver is a Tier-3 extension.
- **Constraints shared through `vo/features/shared.hpp`:** `__host__ __device__` inline functions mean CPU and GPU run literally the same code for the FAST score, NMS order, orientation bin and match admissibility.

## Memory (6 GB VRAM)
All device buffers are grow-only. They are allocated on the first frame and reused, with no `cudaMalloc` in steady state.

| Buffer | Size (KITTI) |
|---|---|
| Pyramid levels + blurred levels | 2 × 0.61 MB |
| FAST score map (int32, level 0) | 1.87 MB |
| Keypoint candidates (≤ 2.4k × 20 B) + descriptors (≤ 2.4k × 32 B) | 0.13 MB |
| Matcher (2 × 2000 descriptors + positions) | 0.2 MB |
| RANSAC (≤ 1024 hypotheses + 2000 correspondences) | 0.1 MB |

The total is under 5 MB per extractor instance; the CUDA context itself takes about 300 MB. VRAM is not a constraint for sparse VO.

## Transfers (what Tier 2 would remove)
- The feature extractor stages the image in pinned memory and makes **one** async H2D copy and **one** D2H copy (keypoints + descriptors) per image, with a single `cudaStreamSynchronize`.
- The matcher re-uploads both descriptor sets on every call (four calls per frame). A device-resident `Features` object would remove these copies. Measure them first with Nsight Systems: about 64 KB per set at PCIe 4.0 x8 bandwidth is microseconds, plus about 10 µs of launch and sync latency per call.
- Left and right images are processed one after the other on one stream. Two streams (or one batched launch over both images) would let them overlap.

## Learning map (where each concept appears in the code)
| Concept | File |
|---|---|
| Grid/block/thread indexing, bounds checks | `fastScoreKernel` |
| Shared-memory tiling with halo, `__syncthreads` | `blurFusedKernel` (compare with `blurHKernel`/`blurVKernel`) |
| Warp-level programming: `__shfl_down_sync`, `__shfl_xor_sync` | `selectCellsKernel`, `orbKernel` |
| Atomics and stream compaction | `selectCellsKernel` (`atomicAdd` append) |
| Read-only cache `__ldg`, `char4` vector loads | `orbKernel` |
| Bit operations, `__popc` | `nnKernel` |
| Block reduction | `scoreKernel` |
| Floating-point determinism (FMA contraction, rounding intrinsics) | `scoreKernel` vs `isInlierF` |
| Pinned memory, streams, events | `CudaExtractor`, `cuda::Remapper` |
| Scattered reads through the read-only cache, exact rounding (`__float2int_rn`) | `remapKernel` |

## Rectification (EuRoC)
- `EurocDataset` parses `sensor.yaml` (pinhole, radial-tangential). It calls `cv::stereoRectify` with
  `T_10 = T_BS1⁻¹ · T_BS0` and builds float maps with `cv::initUndistortRectifyMap`. Ground truth
  (body poses at 200 Hz) becomes `T_WB · T_BC0 · R1ᵀ`, the rectified left camera, at the nearest timestamp (≤ 5 ms).
- The remap is fixed-point with 5 fractional bits. `X = round_half_even(mx·32)` is exact because ×32 never rounds.
  The four weights sum to 1024, taps outside the image read 0, and the result is `(Σ + 512) >> 10`. CPU (`std::nearbyint`)
  and GPU (`__float2int_rn`) therefore agree bit for bit. Against `cv::remap` (15-bit weight table) the difference is ≤ 1 grey level.
