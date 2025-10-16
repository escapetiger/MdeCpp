// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/timer.h
// Author: Yi Cai
// Date: 2025-11-09
// ============================================================================

#ifndef CORE_TIMER_H_
#define CORE_TIMER_H_

#include <chrono>
#include <string>

#include "core/globals.h"

namespace mde {

/// Time unit for timer output.
enum TimeUnit { kSecond = 0, kMilliSecond = 1 };

/// High-resolution timer for performance measurement.
class Timer {
 private:
  using Duration = std::chrono::duration<double>;
  using Clock = std::chrono::steady_clock;
  using TimePoint = std::chrono::steady_clock::time_point;
  static constexpr int kNTimeDeltas = 128;

 public:
  /// Default constructor.
  Timer() : offset_(0) {}

  /// Start counting times.
  void Start() { start_time_ = Clock::now(); }

  /// Stop counting times and return elapsed time in seconds.
  double Stop();

  /// Returns average time delta.
  double AverageTime() { return TotalTime() / static_cast<double>(offset_); }

  /// Returns total time delta.
  double TotalTime();

  /// Returns last time delta.
  double LastTime() { return time_deltas_[offset_ - 1]; }

  /// Returns accumulated time deltas.
  void AccumulateTime(double *result);

  /// Compress all recorded time data to the sum of them.
  void Compress();

  /// Print runtime message with specified time unit.
  void Print(std::ostream &os, std::string msg, int unit = kMilliSecond);

 private:
  TimePoint start_time_;
  TimePoint stop_time_;
  double time_deltas_[kNTimeDeltas];
  int offset_;
};

}  // namespace mde

#endif  // CORE_TIMER_H_
