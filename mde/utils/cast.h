/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-30
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-30
 */

#ifndef MDE_UTILS_CAST_H_
#define MDE_UTILS_CAST_H_

#include <cstddef>
#include <limits>

#include "error.h"

namespace mde {

template <typename Ti, typename To> struct Cast {
  static To Map(Ti x) { return static_cast<To>(x); }
};

// Safely convert from size_t to int.
// Throws a std::overflow_error exception if the conversion is impossible.
template <> struct Cast<size_t, int> {
  static int Map(size_t value) {
    constexpr int kIntMax = (std::numeric_limits<int>::max)();
    MDE_THROW(
        value > static_cast<size_t>(kIntMax),
        std::overflow_error("size_t value is too big to fit into an int."));
    return static_cast<int>(value);
  }
};

// Fast cast of 32-bit unsigned int to float in [0..1) interval.
// See: http://xoshiro.di.unimi.it/#remarks, "Generating uniform doubles in
// the unit interval"
template <> struct Cast<uint32_t, float> {
  static float Map(uint32_t x) {
    // Fast cast of 32-bit unsigned int to float in [0..1) interval.
    // See: http://xoshiro.di.unimi.it/#remarks, "Generating uniform doubles in
    // the unit interval"
    union {
      uint32_t u;
      float f;
    } r;
    r.u = 0x3f800000ul | (x >> 9);
    return r.f - 1.0f;
  }
};

// Fast cast of 64-bit unsigned int to double in [0..1) interval.
// See: http://xoshiro.di.unimi.it/#remarks, "Generating uniform doubles in
// the unit interval"
template <> struct Cast<uint64_t, double> {
  static double Map(uint64_t x) {
    union {
      uint64_t u;
      double d;
    } r;
    r.u = 0x3ff0000000000000ull | (x >> 12);
    return r.d - 1.0;
  }
};

using SizeToInt = Cast<size_t, int>;
using UInt32ToFloat = Cast<uint32_t, float>;
using UInt64ToDouble = Cast<uint64_t, double>;

}  // namespace mde

#endif  // MDE_UTILS_CAST_H_
