# Benchmark protocol

Every speed number in the report is produced by `scripts/bench.ps1` under these rules.

## Conditions
- **Power:** laptop on AC power. The script refuses to run on battery unless you pass `-AllowBattery`.
- **Power plan:** Windows power mode "Best performance". Use the vendor app's performance mode, and the dGPU/MUX mode if available. Close other GPU applications.
- **Same binary:** the same Release binary is used for every backend.
- **Which GPU:** `vo_run` checks that CUDA device 0 is the NVIDIA GPU. It disables OpenCV's OpenCL backend, so CPU baselines can never be moved onto the Intel iGPU.
- **Telemetry:** `nvidia-smi` logs SM clock, memory clock, temperature, power, P-state, utilisation and the clock-event (throttle) reasons every 500 ms during the whole run. The report shows the p50/p05 SM clock, temperature and any throttle reasons seen. Runs that show thermal or power capping should be repeated after a cool-down.
- **Clock locking:** clocks are recorded, not locked. `nvidia-smi -lgc` is normally not allowed on GeForce laptop GPUs under Windows.

## Measurement
- **Images preloaded into RAM:** PNG decoding and disk I/O are never inside a timed region.
- **Warm-up:** 50 frames by default, discarded. This covers CUDA context creation, first-touch allocations, caches and the GPU clock ramp-up.
- **Repetitions:** the whole sequence runs `-Reps` times (default 5), each with a fresh pipeline. The reported value is the **median of the per-rep mean ms/frame**. p95 per-frame latency comes from the last rep.
- **Per-stage times:**
  - CPU stages use `std::chrono::steady_clock`.
  - Inside the CUDA feature extractor, the sub-stages (`h2d`, `pyramid`, `fast`, `orb`, `d2h`) are timed with `cudaEvent` pairs on the extractor's stream.
  - The enclosing stage times (`features`, `stereo_match`, ...) are host wall-clock times that **include** transfers and synchronisation, so they are directly comparable to the CPU stages.
- **End-to-end:** `total` is the host wall-clock time of `VoPipeline::process` for one frame (both images).
- **Speedup baselines:** speedup is reported against both the single-threaded (`cpu1`) and the all-threads OpenMP (`cpuN`) own-CPU baseline. OpenCV ORB (`opencv`) is shown for context.

## Reported environment (automatic)
`summary.json` and `env.json` record:
- GPU name, compute capability, SM count and memory
- driver and runtime versions
- CPU model
- OS build
- power scheme and AC state
- OpenCV version and compiler version
- build type and git SHA

## Correctness gates
- **Unit tests** (`ctest -L unit`):
  - pyramid, blur, FAST score map, keypoints, matching and RANSAC inlier counts must be **identical** between CPU and CUDA
  - at least 99 % of descriptors and orientation bins must be identical
- **Regression** (`ctest -L regression`): on the synthetic sequence, t_err must be ≤ 3 %, and CPU and CUDA t_err must differ by ≤ 0.1 percentage points.
