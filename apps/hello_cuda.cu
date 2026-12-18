// hello_cuda: verifies the toolchain, the driver and that CUDA uses the NVIDIA GPU.
// Exit code 0 = all checks passed.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err_ = (call);                                                  \
    if (err_ != cudaSuccess) {                                                  \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,     \
                   __LINE__, cudaGetErrorString(err_));                         \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (count == 0) { std::fprintf(stderr, "No CUDA devices found\n"); return 1; }

  int driverVer = 0, runtimeVer = 0;
  CUDA_CHECK(cudaDriverGetVersion(&driverVer));
  CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVer));
  std::printf("CUDA driver API %d.%d, runtime %d.%d, devices: %d\n",
              driverVer / 1000, (driverVer % 1000) / 10,
              runtimeVer / 1000, (runtimeVer % 1000) / 10, count);

  for (int d = 0; d < count; ++d) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, d));
    std::printf("[%d] %s | CC %d.%d | %d SMs | %.2f GiB | L2 %d KiB | smem/block %zu KiB\n",
                d, p.name, p.major, p.minor, p.multiProcessorCount,
                p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), p.l2CacheSize / 1024,
                p.sharedMemPerBlock / 1024);
  }

  cudaDeviceProp p0{};
  CUDA_CHECK(cudaGetDeviceProperties(&p0, 0));
  if (std::strstr(p0.name, "NVIDIA") == nullptr) {
    std::fprintf(stderr, "Device 0 is not an NVIDIA GPU: %s\n", p0.name);
    return 1;
  }
  CUDA_CHECK(cudaSetDevice(0));

  const int n = 1 << 20;
  std::vector<float> a(n), b(n), c(n);
  for (int i = 0; i < n; ++i) { a[i] = float(i); b[i] = 2.0f * i; }

  float *da, *db, *dc;
  CUDA_CHECK(cudaMalloc(&da, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&db, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dc, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  cudaEvent_t t0, t1;
  CUDA_CHECK(cudaEventCreate(&t0));
  CUDA_CHECK(cudaEventCreate(&t1));
  const int block = 256, grid = (n + block - 1) / block;
  vecAdd<<<grid, block>>>(da, db, dc, n);  // warm-up
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(t0));
  vecAdd<<<grid, block>>>(da, db, dc, n);
  CUDA_CHECK(cudaEventRecord(t1));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(t1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

  CUDA_CHECK(cudaMemcpy(c.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost));
  int errors = 0;
  for (int i = 0; i < n; ++i)
    if (c[i] != 3.0f * i) ++errors;

  std::printf("vecAdd n=%d: %.3f ms, %s (%d errors)\n", n, ms,
              errors ? "FAIL" : "PASS", errors);

  cudaEventDestroy(t0); cudaEventDestroy(t1);
  cudaFree(da); cudaFree(db); cudaFree(dc);
  return errors ? 1 : 0;
}
