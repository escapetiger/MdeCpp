/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-20 22:01:18
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-20 23:04:50
 */

#ifndef MDE_UTILS_TIMER_H_
#define MDE_UTILS_TIMER_H_

#include <chrono>  // NOLINT [build/c++11]
#include <cstring>
#include <ctime>
#include <iostream>
#include <numeric>
#include <string_view>
#include <vector>

namespace mde {

#define MAX_NUM_TIME_DELTAS 128

template <typename _T> class Timer {
 public:
  using Duration = std::chrono::duration<_T>;
  using Clock = std::chrono::steady_clock;
  using TimePoint = std::chrono::steady_clock::time_point;

  enum UnitType { kSecond = 0, kMilliSecond = 1 };

 private:
  TimePoint start_time_;
  TimePoint stop_time_;
  _T time_deltas_[MAX_NUM_TIME_DELTAS];
  int offset_;

 public:
  /** Default constructor. */
  Timer() : offset_(0) {}

  /** Start counting times. */
  void Start() { start_time_ = Clock::now(); }

  /** Stop counting times and print message. */
  _T Stop() {
    if (offset_ >= MAX_NUM_TIME_DELTAS) Compress();
    stop_time_ = Clock::now();
    Duration diff = Duration(stop_time_ - start_time_);
    time_deltas_[offset_++] = diff.count();
    return time_deltas_[offset_];
  }

  /** Return average time deltas stored in this timer. */
  _T AverageTime() { return TotalTime() / static_cast<_T>(offset_); }

  /** Return total time deltas stored in this timer. */
  _T TotalTime() {
    return std::accumulate(time_deltas_, time_deltas_ + offset_, 0.);
  }

  /** Return last time deltas stored in this timer. */
  _T LastTime() { return time_deltas_[offset_ - 1]; }

  /** Return accumulate time deltas stored in this timer. */
  void AccumulateTime(_T *result) {
    std::partial_sum(time_deltas_, time_deltas_ + offset_, result);
  }

  /** Compress all recorded time data to the sum of them. */
  void Compress() {
    time_deltas_[0] = TotalTime();
    offset_ = 1;
    std::fill(time_deltas_ + 1, time_deltas_ + MAX_NUM_TIME_DELTAS, 0);
  }

  /** Print log. */
  void PrintLog(std::string_view msg, int unit = kMilliSecond,
                std::ostream &os = std::cout) {
    switch (unit) {
      case kSecond:
        os << msg << ": " << LastTime() << " s" << std::endl;
        return;
      case kMilliSecond:
        os << msg << ": " << LastTime() * 1.e3 << " ms" << std::endl;
        return;
    }
  }
};

}  // namespace mde

#endif  // MDE_UTILS_TIMER_H_
