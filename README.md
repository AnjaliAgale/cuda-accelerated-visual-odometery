# cuda-vo: CUDA-accelerated stereo visual odometry

A stereo, feature-based visual odometry (VO) pipeline. A CPU baseline is written first, then
the performance-critical stages are re-implemented as **hand-written CUDA kernels**:
- image pyramid
- FAST corners with NMS and grid selection
- oriented BRIEF descriptors
- Hamming matching
- RANSAC hypothesis scoring
- stereo rectification (bilinear remap, for raw datasets such as EuRoC)

Speedups are measured per stage and end to end. The CUDA kernels are checked bit for bit
against the CPU reference, so the speedups cost no accuracy.

```
stereo pair -> [rectify] -> pyramid -> FAST + NMS -> ORB (rBRIEF) -> stereo match -> triangulate
            -> temporal match -> P3P-RANSAC -> Gauss-Newton refine -> trajectory
```

## Quick start: one command
```powershell
cd D:\dev\cuda-vo
.\run.ps1
```
If PowerShell blocks scripts, use `powershell -ExecutionPolicy Bypass -File .\run.ps1`.

`run.ps1` does all of the following:
1. Creates `.env` from `.env.example` on the first run. `.env` sets every path and default.
2. Checks the prerequisites: Visual Studio 2022 C++ tools, NVIDIA driver and CUDA toolkit.
3. Creates `.venv` and installs `requirements.txt`. This step is skipped when nothing changed.
4. Downloads OpenCV 4.10 and Eigen 3.4 into `VO_DEPS_DIR`, if they are missing.
5. Configures and builds the project with CMake and Ninja. It falls back to the CPU-only preset when there is no CUDA toolkit.
6. Generates the synthetic stereo sequence if it is missing, and reports which KITTI/EuRoC sequences are present. If the default dataset (KITTI 07, from `.env`) has no images, it falls back to synthetic.
7. Runs the unit tests (CUDA == CPU) and the regression tests (accuracy gates).
8. Runs a demo: CPU 1 thread vs CUDA, accuracy evaluation, plots and tables in `results\demo_<time>\`.
9. Opens the **dashboard** at http://127.0.0.1:8765. If a dashboard is already running there, it opens that one instead.

Useful switches:

| Switch | What it does |
|---|---|
| `-Quick` | build if needed, then go straight to the dashboard (no tests, no demo run) |
| `-Live` | build, then open the web app on its **Live camera** tab: choose **Laptop camera** or **Phone camera (Phone Link)** and press Start |
| `-LiveWindow` (`-Phone`) | the same in a desktop window instead of the browser; `-Phone` uses the Phone Link camera; `-Url http://…` or `-Video FILE` for a Wi-Fi stream or a recorded clip |
| `-Backend cuda\|cpu\|cpu1`, `-Fov 70` | backend and lens field of view for `-LiveWindow` |
| `-SkipTests` | skip the unit and regression tests |
| `-SkipDemo` | skip the demo run |
| `-NoDashboard` | stop after the demo instead of opening the dashboard |
| `-Clean` | wipe the build folder first |
| `-Dataset kitti -Seq 7 -Frames 0` | run the demo on another dataset, sequence or frame count |

## Dashboard
`.\scripts\dashboard.ps1` (or the last step of `run.ps1`) starts a local web app. It uses only the
Python standard library and vanilla JS/SVG, so it needs no internet.

| Tab | What it shows |
|---|---|
| **Overview** | Headline tiles: CUDA ms/frame, FPS, speedup over CPU 1 and N threads, and accuracy CPU vs CUDA. Also the per-stage time comparison, the trajectory vs ground truth, and the pipeline. |
| **Live run** | Start `vo_run` with any dataset, sequence, backend or thread count. The trajectory is drawn live over the ground truth, together with per-frame latency, progress and the log, and accuracy metrics when the run finishes. |
| **Live camera** | Pick **Laptop camera** or **Phone camera (Phone Link)**; both are found by name from Windows' camera list, and **Rescan** picks up a phone connected later. Choose a backend and lens FOV and press Start: the annotated camera view and the path (no GPS, monocular so arbitrary units) update in real time. **Stop & save** writes `traj_est.txt`, `path.csv` and `path.png` to `results\live\<time>_<source>_<backend>\`. Open it directly with `.\run.ps1 -Live` or `http://127.0.0.1:8765/#camera`. |
| **Runs & compare** | Every run under `results\`. Select up to 3 to overlay trajectories, stage breakdowns and per-frame latency. |
| **Feature viewer** | Renders `viz_features` for any frame and backend: keypoints by octave, stereo matches and temporal flow. |
| Header | Live GPU telemetry: temperature, SM clock, power and utilisation. |

## Results so far (synthetic stereo sequence, 300 frames, 314 m)
KITTI access requires registration (see `docs/DATASETS.md`). Until then, every number comes from
the **synthetic KITTI-format sequence** made by `scripts/make_synthetic.py`. It uses KITTI's
calibration and resolution (1241×376, fx = 718.856, baseline 0.537 m) and has exact ground truth.
The numbers below are from the benchmark-protocol run in
[`docs/results/synthetic_seq90/report.md`](docs/results/synthetic_seq90/report.md):
3 repetitions, telemetry recorded, "Balanced" power plan.

| Configuration | ms/frame | FPS | t_err % | r_err °/100 m | ATE m |
|---|---:|---:|---:|---:|---:|
| OpenCV baseline A (ORB + BFMatcher + solvePnPRansac) | 97.4 | 10.3 | 0.29 | 0.355 | 0.25 |
| Own CPU, 1 thread | 146.5 | 6.8 | 0.24 | 0.215 | 0.12 |
| Own CPU, 16 threads (OpenMP) | 34.7 | 28.8 | 0.24 | 0.215 | 0.12 |
| **CUDA** (host side single-threaded) | **7.51** | **133** | 0.24 | 0.215 | 0.12 |
| **CUDA + 16 host threads for P3P** | **4.83** | **207** | 0.24 | 0.215 | 0.12 |

| Stage | CPU 1 thread | CPU 16 threads | CUDA | Speedup vs 1 / 16 threads |
|---|---:|---:|---:|---:|
| Features (pyramid + FAST + ORB, both images, including H2D/D2H) | 84.7 ms | 23.1 ms | 1.13 ms | **75× / 20×** |
| Stereo matching | 27.3 ms | 4.50 ms | 0.59 ms | **46× / 7.6×** |
| Temporal matching | 29.3 ms | 4.83 ms | 0.85 ms | **34× / 5.7×** |
| RANSAC scoring | 0.54 ms | 0.18 ms | 0.27 ms | 2.0× / **0.7×** |
| End to end | 146.5 ms | 34.7 ms | 4.83 ms | **30× / 7.2×** |

What these results show:
- **Accuracy:** the CUDA trajectory is bit-identical to the own-CPU trajectory.
- **RANSAC scoring is a negative result end to end:** at about 1000 × 600, launch and transfer costs dominate.
- **Laptop GPU clocks fall when the GPU is underused.** In "CUDA features only" the kernels run 15–20× slower.
- **Single runs vary:** quick runs (`run.ps1` demo, dashboard) are 1 repetition with no protocol, so expect ±30 %. Use `scripts\bench.ps1` for numbers you report.

![stage times](docs/results/synthetic_seq90/stage_times.png)

## Status against the project tiers
| Tier | Item | Status |
|---|---|---|
| 1 | CPU baselines (OpenCV A, own B), trajectory error, per-stage profile | done (synthetic); KITTI pending data |
| 1 | CUDA: pyramid, FAST + NMS, ORB, Hamming matching, RANSAC scoring | done, bit-exact vs CPU |
| 1 | CPU-vs-GPU per-stage and end-to-end benchmarks with protocol | done (`bench.ps1`, `bench_stage`) |
| 1 | Unit tests for every kernel, regression gate | done (49 unit tests; `golden_metrics.json`, KITTI seq 04 case waiting for data) |
| 2 | Pinned memory, fused blur + downsample, shared-memory tiling, warp shuffles | done |
| 2 | CUDA rectification remap + EuRoC loader | done (bit-exact vs CPU; real EuRoC run pending download) |
| 2 | Device-resident features between stages, 2 streams | not yet (see `docs/DESIGN.md`, "Transfers") |
| 2 | Nsight Systems / Compute analysis | script ready (`profile_nsight.ps1`); needs the official CUDA toolkit |
| 3 | GPU bundle adjustment, dense VO, OpenCV-CUDA/cuVSLAM comparison | not started (optional) |

## Repository layout
| Path | What |
|---|---|
| `run.ps1` | one-command setup + build + test + demo + dashboard |
| `.env.example` → `.env` | all paths and defaults (deps, datasets, CUDA root, preset, dashboard port) |
| `requirements.txt` | Python tools: cmake, ninja, numpy, matplotlib, pillow, pandas, pyyaml, evo |
| `include/vo/`, `src/` | library: `core/`, `io/` (KITTI, EuRoC, rectification, dataset factory), `cpu/`, `cuda/`, `geometry/`, `pipeline/` |
| `apps/` | `vo_run` (pipeline), `live_demo` (webcam / stereo replay with live timings), `viz_features` (feature/match images), `bench_stage` (per-stage micro-benchmark), `kitti_info`, `hello_cuda` |
| `configs/` | `default.yaml`, `kitti_00.yaml`, `euroc_mh01.yaml`, `bench_default.yaml`, `local.yaml.example` |
| `tests/unit/` | GoogleTest: loaders, CPU stages, geometry, rectification, **CUDA == CPU** |
| `tests/regression/` | accuracy gates from `golden_metrics.json` (synthetic seq 90; KITTI seq 04 when present) |
| `scripts/` | see the scripts table below |
| `dashboard/` | `server.py` (stdlib JSON API) + `static/` (HTML/CSS/JS) |
| `docs/` | `DESIGN.md`, `BENCHMARK_PROTOCOL.md`, `DATASETS.md`, `learning_log.md`, `weekly/`, `results/` |

### Scripts
| Script | Purpose |
|---|---|
| `scripts\build.ps1 [-Preset p] [-Test] [-Clean]` | configure + build (loads MSVC and CUDA by itself) |
| `scripts\setup_deps.ps1` | download OpenCV + Eigen into `VO_DEPS_DIR` |
| `scripts\demo.ps1` | CPU vs CUDA on one sequence, with plots, tables and the dashboard |
| `scripts\run_all_seqs.ps1 -Dataset kitti -Seqs 0,...,10 -Backends opencv,cpu1,cpuN,cuda` | many sequences × backends, then tables and plots |
| `scripts\bench.ps1 -Root <root> -Seqs 0,5,7 -Reps 5` | full benchmark protocol: telemetry, reps, `report.md` |
| `scripts\profile_nsight.ps1` | Nsight Systems timeline + Nsight Compute kernel reports into `docs\report\profiles` |
| `scripts\sanitize.ps1` | compute-sanitizer memcheck/racecheck/initcheck/synccheck on the CUDA tests |
| `scripts\dashboard.ps1` | start the dashboard |
| `scripts\eval_kitti.py` | KITTI t_err/r_err, ATE, RPE + trajectory plot |
| `scripts\plot_traj.py`, `plot_timings.py` | comparison plots for any set of run folders |
| `scripts\make_report_tables.py` | accuracy + speed tables (Markdown + CSV) with speedups vs cpu1/cpuN |
| `scripts\make_report.py`, `make_synthetic.py` | benchmark report; synthetic dataset generator |

## Backends
Each stage can be switched on its own (`--features`, `--matcher`, `--ransac`, `--rectify`):

| Backend | Meaning |
|---|---|
| `opencv` | Baseline A: `cv::ORB`, `cv::BFMatcher`, `cv::solvePnPRansac` + `solvePnPRefineLM`, `cv::remap` |
| `cpu` | Baseline B: own C++ implementation of every stage (OpenMP with `--threads N`); the CUDA oracle |
| `cuda` | Own CUDA kernels (no OpenCV-CUDA, NPP or cuVSLAM) |

## Manual commands
```powershell
. .\scripts\env.ps1                                   # load .env into this shell
build\win-release\vo_run.exe --root $env:VO_SYNTH_ROOT --seq 90 --backend cuda --out results\syn_cuda
build\win-release\vo_run.exe --dataset kitti --root $env:VO_KITTI_ROOT --seq 7 --backend cuda --out results\k07_cuda
build\win-release\vo_run.exe --dataset euroc --root $env:VO_EUROC_ROOT --config configs\euroc_mh01.yaml --backend cuda --rectify cuda --out results\euroc_cuda
build\win-release\viz_features.exe --root $env:VO_SYNTH_ROOT --seq 90 --frame 20 --backend cuda --out viz.png
build\win-release\bench_stage.exe --root $env:VO_SYNTH_ROOT --seq 90 --iters 200 --out results\stage_bench.csv
.venv\Scripts\python scripts\eval_kitti.py --gt results\syn_cuda\traj_gt.txt --est results\syn_cuda\traj_est.txt --out results\syn_cuda
```
Each `vo_run` writes these files to its `--out` folder:
- `traj_est.txt` (KITTI format)
- `traj_gt.txt`
- `timings.csv` (ms per stage per frame)
- `stats.csv` (features, matches and inliers per frame)
- `summary.json` (stage means, FPS, environment)
- `config_used.yaml`

`--progress N` adds machine-readable `@progress` lines; the dashboard uses them.

## Live demo (`live_demo.exe`)
A window with the camera image, the detected features and their motion, live per-stage timings
and a top-down plot of the camera path. Press **g** during the demo to switch between GPU,
CPU (all threads) and CPU (1 thread) and watch the timings change.

```powershell
# 1. Laptop webcam (monocular). Move the laptop slowly sideways/forward, or walk with it.
build\win-release\live_demo.exe
# 2. The real project pipeline: stereo replay with ground truth (grey) vs estimate (orange)
build\win-release\live_demo.exe --root D:\data\synthetic\dataset --seq 90
build\win-release\live_demo.exe --root D:\data\kitti\dataset --seq 0
# Record the demo window for slides/report
build\win-release\live_demo.exe --record results\demo.avi
```
Keys: `g` switch backend, `r` reset, `space` pause, `s` screenshot (to `results\`), `q` quit.
Options: `--camera N`, `--video FILE|URL`, `--realtime`, `--out DIR`, `--no-gt`, `--width/--height`, `--fov DEG`, `--calib FILE`, `--frames N`, `--headless`, `--verbose`, `--snapshot FILE`.

**Live path while you move (no GPS):**
```powershell
# Laptop camera, live; the path is saved when you press q
build\win-release\live_demo.exe --out results\walk1
# Phone as a live camera over Wi-Fi (e.g. the "IP Webcam" Android app shows the URL)
build\win-release\live_demo.exe --video http://192.168.1.5:8080/video --out results\walk2
# Phone as a USB/Wi-Fi webcam (Windows Phone Link, DroidCam, Iriun): it appears as another camera
build\win-release\live_demo.exe --camera 1 --out results\walk3
# A recorded clip, replayed at its real speed as if it were live
build\win-release\live_demo.exe --video D:\videos\walk.mp4 --realtime --out results\walk4
```
`--out` writes `traj_est.txt` (KITTI format, one pose per keyframe), `path.csv` (frame, time, x, y, z)
and `path.png`. Monocular units are arbitrary (no metric scale); `scripts\plot_traj.py DIR --no-gt` also plots it.

**What the webcam mode does and does not show.**
- **One camera means no depth.** The webcam path therefore has the right *shape* but an *unknown scale*: each keyframe step is drawn with length 1. A new step only starts after the same amount of image motion, so equal steps stay roughly proportional to real movement. Estimating each step's length from triangulated points was tried; without bundle adjustment its scale drifted badly (KITTI 07: 54–60 m instead of 6.9 m position error), so it was dropped.
- **Standing still or shaking adds no path.** Hand shake and turning are rotations. Before the motion step, the tracker checks whether one rotation (homography K R K⁻¹) explains the image motion. If it does, only the heading changes. Without this check a pure rotation makes the essential matrix degenerate and returns a random direction, which is what made the path wander. Steps with weak geometry (few or inconsistent inliers, often moving people) are skipped. Test: 300 frames of simulated hand shake (up to 2° yaw and pitch, 1° roll) leave the position at exactly 0.
- **Loop closure.** Every keyframe is kept. Each new keyframe is compared with a few old ones (the nearest on the current path, plus one in rotation). When it matches an old one under a near-pure rotation, the camera is back at that place, and the accumulated drift is spread along the loop so the path closes. The dashboard redraws the corrected path and marks the loop. Test: KITTI 07 as a single camera (694 m) closes its loop at the start; position error is 6.9 m RMSE after scale alignment.
- **Phone pictures in black bars** (portrait video in a landscape frame, as Phone Link sends it) are cropped automatically, and `--fov` applies to the picture's long side.
- **This is still odometry plus a simple loop correction, not full SLAM.** There is no global map or bundle adjustment, scale drift is not corrected (a loop fixes position, not scale), and a loop is only found if you come back facing roughly the same way.
- **The fast parts are the project's own CUDA kernels.** Feature extraction (pyramid, FAST, ORB) and matching use exactly the project's CPU/CUDA stages, which is where the GPU speed-up shows.
- **The motion step is OpenCV, on the CPU.** It uses OpenCV's 5-point essential-matrix solver (USAC) and `recoverPose`, not our stereo PnP.
- **Full stereo VO with metric scale and accuracy needs a stereo camera.** Use the stereo replay mode (KITTI, EuRoC or synthetic) for that.

Measured with `--headless` (1 run each, not the benchmark protocol):

| Input | GPU (CUDA) | CPU 16 threads | CPU 1 thread |
|---|---:|---:|---:|
| Monocular, synthetic 1241×376 | 7.0 ms | 47.0 ms | 81.4 ms |
| Laptop webcam 1280×720, static scene | 1.8 ms | – | – |

**Tips for a good webcam demo:**
- Point the camera at a textured scene (bookshelf, posters, a cluttered desk), not a blank wall.
- Translate the camera (slide it sideways or walk forward) rather than only turning it. Pure turning is detected and shown as "rotation only".
- For a better lens model, calibrate once with `D:\dev\deps\opencv\build\x64\vc16\bin\opencv_interactive-calibration.exe` and pass `--calib camera.yml`.

## Tests
```powershell
ctest --test-dir build\win-release -L unit         # 49 tests: loaders, CPU stages, geometry, rectify, CUDA == CPU
ctest --test-dir build\win-release -L regression   # accuracy gates (golden_metrics.json); missing data = skipped
```

## Environment and assumptions
1. **Location:** code is in `D:\dev\cuda-vo`, dependencies in `D:\dev\deps`, and datasets in `D:\data`. All of these come from `.env`, and nothing is hard-coded to a drive. The CMake build reads `VO_DEPS_DIR`.
2. **Compiler:** Visual Studio 2022 Build Tools 17.14 (MSVC 19.44).
3. **CUDA toolkit:** the official CUDA 12.9 installer needs admin rights.
   - Until it is installed, the build uses a **user-level CUDA 12.9.86 toolkit** from conda-forge in `D:\dev\deps\cuda-conda`. That fallback has **no Nsight or compute-sanitizer**.
   - After installing the official toolkit, `build.ps1` uses it automatically. You can also set `VO_CUDA_ROOT` in `.env`.
4. **CUDA arch `sm_89`** (RTX 4050 Laptop, Ada). Driver 581.86 supports a CUDA 12.9 runtime.
5. **Dependencies:**
   - OpenCV 4.10.0 official prebuilt (vc16, CPU-only, **no OpenCV-CUDA**)
   - Eigen 3.4.0
   - GoogleTest 1.15.2 (fetched by CMake)
   - `vcpkg.json` and the `vcpkg-release` preset are kept as an alternative.
6. **Python 3.13** venv in `.venv`.
7. **Pyramid factor 2 (3 levels)** instead of ORB's 1.2, so CPU and GPU can be bit-exact (see `docs/DESIGN.md`).
8. **Fair speedups:** every speedup is reported against both the single-threaded and the multi-threaded CPU code, and always includes transfer time.

### Using your phone through Phone Link
1. On Windows 11: **Settings > Bluetooth & devices > Mobile devices > Manage devices**, and turn on **Use as a connected camera** for your phone (the phone must already be linked in Phone Link).
2. Keep the phone **unlocked**; when it is locked Windows only sends a lock picture.
3. Run `.\run.ps1 -Live`, choose **Phone camera (Phone Link)**, press Start and walk with the phone. `live_demo --list-cameras` shows the names Windows reports.