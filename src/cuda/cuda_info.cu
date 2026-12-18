#include <cstdio>
#include <string>

#include "cuda_common.cuh"
#include "vo/backend.hpp"

namespace vo {

bool cudaAvailable() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    cudaGetLastError();  // clear the sticky error
    return false;
  }
  return n > 0;
}

std::string cudaDeviceSummary() {
  if (!cudaAvailable()) return "";
  cudaDeviceProp p{};
  VO_CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  int drv = 0, rt = 0;
  cudaDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rt);
  size_t freeB = 0, totalB = 0;
  cudaMemGetInfo(&freeB, &totalB);
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "%s | CC %d.%d | %d SMs | %.2f GiB (%.2f GiB free) | driver API %d.%d | runtime %d.%d",
                p.name, p.major, p.minor, p.multiProcessorCount, totalB / 1073741824.0, freeB / 1073741824.0,
                drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10);
  return buf;
}

}  // namespace vo
