#pragma once
// Per-frame, per-stage timing. CPU stages use steady_clock; CUDA stages push
// times measured with cudaEvent pairs through add().
#include <chrono>
#include <map>
#include <string>
#include <vector>

namespace vo {

class StageTimer {
 public:
  void beginFrame() { current_.clear(); }
  void add(const std::string& stage, double ms) {
    if (current_.find(stage) == current_.end()) order(stage);
    current_[stage] += ms;
  }
  void endFrame() { frames_.push_back(current_); }

  const std::vector<std::string>& stages() const { return stageOrder_; }
  const std::vector<std::map<std::string, double>>& frames() const { return frames_; }

  // Writes frame,stage1,stage2,... (ms). Missing values written as 0.
  void writeCsv(const std::string& path, std::size_t skipFirst = 0) const;

 private:
  void order(const std::string& s) {
    for (const auto& x : stageOrder_)
      if (x == s) return;
    stageOrder_.push_back(s);
  }
  std::map<std::string, double> current_;
  std::vector<std::map<std::string, double>> frames_;
  std::vector<std::string> stageOrder_;
};

// RAII CPU scope timer: ScopedTimer t(timer, "fast");
class ScopedTimer {
 public:
  ScopedTimer(StageTimer* t, const char* stage)
      : t_(t), stage_(stage), start_(std::chrono::steady_clock::now()) {}
  ~ScopedTimer() {
    if (t_) t_->add(stage_, elapsedMs());
  }
  double elapsedMs() const {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
  }

 private:
  StageTimer* t_;
  const char* stage_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace vo
