#pragma once
// Minimal logging (no external dependency): VO_INFO("fmt", ...), VO_WARN, VO_ERROR.
#include <cstdio>

namespace vo {
enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3 };
LogLevel& logLevel();
}  // namespace vo

#define VO_LOG_IMPL(lvl, tag, ...)                                   \
  do {                                                               \
    if (static_cast<int>(lvl) >= static_cast<int>(::vo::logLevel())) { \
      std::fprintf(stderr, "[" tag "] " __VA_ARGS__);                \
      std::fputc('\n', stderr);                                      \
    }                                                                \
  } while (0)

#define VO_DEBUG(...) VO_LOG_IMPL(::vo::LogLevel::Debug, "debug", __VA_ARGS__)
#define VO_INFO(...) VO_LOG_IMPL(::vo::LogLevel::Info, "info", __VA_ARGS__)
#define VO_WARN(...) VO_LOG_IMPL(::vo::LogLevel::Warn, "warn", __VA_ARGS__)
#define VO_ERROR(...) VO_LOG_IMPL(::vo::LogLevel::Error, "error", __VA_ARGS__)
