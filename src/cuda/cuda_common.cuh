#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace vo::cuda {

[[noreturn]] inline void throwCuda(cudaError_t e, const char* what, const char* file, int line) {
  throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorName(e) + " (" +
                           cudaGetErrorString(e) + ") in " + what + " at " + file + ":" +
                           std::to_string(line));
}

#define VO_CUDA_CHECK(call)                                                   \
  do {                                                                        \
    cudaError_t e_ = (call);                                                  \
    if (e_ != cudaSuccess) ::vo::cuda::throwCuda(e_, #call, __FILE__, __LINE__); \
  } while (0)

// Check a kernel launch. In debug builds also synchronise so errors point at the right kernel.
#ifdef NDEBUG
#define VO_CUDA_LAUNCH_CHECK() VO_CUDA_CHECK(cudaGetLastError())
#else
#define VO_CUDA_LAUNCH_CHECK()               \
  do {                                       \
    VO_CUDA_CHECK(cudaGetLastError());       \
    VO_CUDA_CHECK(cudaDeviceSynchronize());  \
  } while (0)
#endif

// Grow-only device buffer: allocated once, reused every frame (no cudaMalloc in the loop
// after warm-up).
template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() { if (p_) cudaFree(p_); }
  void ensure(std::size_t n) {
    if (n <= cap_) return;
    if (p_) VO_CUDA_CHECK(cudaFree(p_));
    p_ = nullptr;
    VO_CUDA_CHECK(cudaMalloc(&p_, n * sizeof(T)));
    cap_ = n;
  }
  T* get() const { return p_; }
  std::size_t capacity() const { return cap_; }

 private:
  T* p_ = nullptr;
  std::size_t cap_ = 0;
};

// Grow-only pinned (page-locked) host buffer for fast async transfers.
template <typename T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  ~PinnedBuffer() { if (p_) cudaFreeHost(p_); }
  void ensure(std::size_t n) {
    if (n <= cap_) return;
    if (p_) VO_CUDA_CHECK(cudaFreeHost(p_));
    p_ = nullptr;
    VO_CUDA_CHECK(cudaHostAlloc(&p_, n * sizeof(T), cudaHostAllocDefault));
    cap_ = n;
  }
  T* get() const { return p_; }

 private:
  T* p_ = nullptr;
  std::size_t cap_ = 0;
};

// Pair of CUDA events measuring GPU time of work submitted to a stream.
class EventTimer {
 public:
  EventTimer() {
    VO_CUDA_CHECK(cudaEventCreate(&a_));
    VO_CUDA_CHECK(cudaEventCreate(&b_));
  }
  ~EventTimer() { cudaEventDestroy(a_); cudaEventDestroy(b_); }
  EventTimer(const EventTimer&) = delete;
  EventTimer& operator=(const EventTimer&) = delete;
  void start(cudaStream_t s) { VO_CUDA_CHECK(cudaEventRecord(a_, s)); }
  void stop(cudaStream_t s) { VO_CUDA_CHECK(cudaEventRecord(b_, s)); }
  float ms() const {  // call after the stream is synchronised
    float t = 0;
    VO_CUDA_CHECK(cudaEventElapsedTime(&t, a_, b_));
    return t;
  }

 private:
  cudaEvent_t a_{}, b_{};
};

inline int divUp(int a, int b) { return (a + b - 1) / b; }

}  // namespace vo::cuda
