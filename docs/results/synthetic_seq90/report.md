# Benchmark report

## Environment

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU | CC 8.9 | 20 SMs | 6.00 GiB (4.95 GiB free) | driver API 13.0 | runtime 12.9
- CPU: 13th Gen Intel(R) Core(TM) i5-13450HX (16 logical threads)
- OS: Microsoft Windows 11 Home Single Language 26300; power scheme: Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced); AC: True
- nvidia-smi: NVIDIA GeForce RTX 4050 Laptop GPU, 581.86, 95.07.40.00.6a, [N/A], 3105 MHz
- OpenCV 4.10.0, MSVC 194435230, build Release, git 6d54207

## GPU conditions during the run

- SM clock p50 2055 MHz (p05 210), temperature p50 49 C (max 53), power p50 12.8 W, 668 samples
- Active clock-event (throttle) reason codes seen: 0x0, 0x0000000000000024

## Accuracy and speed

| run | frames | ms/frame | FPS | p95 ms | t_err % | r_err deg/100m | ATE m | pose failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| seq90_cpu1 | 300 | 146.46 | 6.8 | 166.96 | 0.24 | 0.215 | 0.12 | 0 |
| seq90_cpuN | 300 | 34.70 | 28.8 | 44.40 | 0.24 | 0.215 | 0.12 | 0 |
| seq90_cuda | 300 | 7.51 | 133.2 | 8.48 | 0.24 | 0.215 | 0.12 | 0 |
| seq90_cuda_features_only | 300 | 77.33 | 12.9 | 103.85 | 0.24 | 0.215 | 0.12 | 0 |
| seq90_cuda_mt | 300 | 4.83 | 207.0 | 5.68 | 0.24 | 0.215 | 0.12 | 0 |
| seq90_opencv | 300 | 97.40 | 10.3 | 111.17 | 0.29 | 0.355 | 0.25 | 0 |

## Per-stage mean time (ms/frame, both images where applicable)

| run | features | pyramid | fast | orb | orb_opencv | h2d | d2h | host_sort | stereo_match | triangulate | temporal_match | pose | ransac | ransac_p3p | ransac_score | refine | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| seq90_cpu1 | 84.688 | 4.779 | 77.402 | 2.478 |  |  |  |  | 27.288 | 0.654 | 29.262 | 4.416 | 4.120 | 3.577 | 0.539 | 0.293 | 146.455 |
| seq90_cpuN | 23.073 | 2.660 | 19.752 | 0.653 |  |  |  |  | 4.503 | 0.898 | 4.825 | 1.357 | 0.994 | 0.794 | 0.183 | 0.360 | 34.703 |
| seq90_cuda | 1.126 | 0.152 | 0.230 | 0.077 |  | 0.098 | 0.110 | 0.289 | 0.594 | 0.645 | 0.852 | 4.252 | 3.951 | 3.674 | 0.273 | 0.299 | 7.507 |
| seq90_cuda_features_only | 14.073 | 3.848 | 5.365 | 0.772 |  | 0.602 | 1.958 | 0.371 | 28.514 | 0.670 | 29.620 | 4.430 | 4.131 | 3.586 | 0.543 | 0.297 | 77.331 |
| seq90_cuda_mt | 1.153 | 0.139 | 0.229 | 0.077 |  | 0.103 | 0.094 | 0.326 | 0.586 | 0.862 | 0.872 | 1.321 | 0.960 | 0.734 | 0.220 | 0.355 | 4.832 |
| seq90_opencv | 22.336 |  |  |  | 22.332 |  |  |  | 45.550 | 0.869 | 26.906 | 1.544 | 0.847 |  |  | 0.688 | 97.395 |

## Speedup of CUDA over own CPU baseline

| sequence | stage | cpu1 ms | cpuN ms | cuda ms | vs cpu1 | vs cpuN |
|---|---|---:|---:|---:|---:|---:|
| seq90 | features | 84.69 | 23.07 | 1.13 | 75.2x | 20.5x |
| seq90 | stereo_match | 27.29 | 4.50 | 0.59 | 46.0x | 7.6x |
| seq90 | temporal_match | 29.26 | 4.83 | 0.85 | 34.3x | 5.7x |
| seq90 | ransac_score | 0.54 | 0.18 | 0.27 | 2.0x | 0.7x |
| seq90 | pose | 4.42 | 1.36 | 4.25 | 1.0x | 0.3x |
| seq90 | total | 146.46 | 34.70 | 7.51 | 19.5x | 4.6x |
| seq90 | total (cuda_mt: GPU + 16 host threads) | 146.46 | 34.70 | 4.83 | 30.3x | 7.2x |
