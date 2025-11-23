// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/timer.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "generic/utility/timer.h"

namespace mdecpp {

real_t Timer::Stop() {
  if (offset_ >= kNTimeDeltas) {
    Compress();
  }
  stop_time_ = Clock::now();
  Duration diff = Duration(stop_time_ - start_time_);
  time_deltas_[offset_++] = diff.count();
  return time_deltas_[offset_];
}

real_t Timer::TotalTime(int unit) {
  real_t result = 0;
  for (int i = 0; i < offset_; ++i) {
    result += time_deltas_[i];
  }
  switch (unit) {
    case kSecond:
      break;
    case kMilliSecond:
      result *= 1.e3;
      break;
  }
  return result;
}

void Timer::AccumulateTime(real_t* result) {
  result[0] = time_deltas_[0];
  for (int i = 1; i < offset_; ++i) {
    result[i] = result[i - 1] + time_deltas_[i];
  }
}

void Timer::Compress() {
  time_deltas_[0] = TotalTime();
  offset_ = 1;
  std::fill(time_deltas_ + 1, time_deltas_ + kNTimeDeltas, 0);
}

void Timer::Print(std::ostream& os, std::string msg, int unit) {
  os << msg << ": ";
  switch (unit) {
    case kSecond:
      PPrint(os, LastTime());
      os << " s";
      return;
    case kMilliSecond:
      PPrint(os, LastTime() * 1.e3);
      os << " ms";
  }
  os << '\n';
}

}  // namespace mdecpp
