// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/casts.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "generic/casts.h"

namespace mdecpp {

template <>
int StaticCast<size_t, int>(size_t x) {
  MDECPP_ASSERT(x > static_cast<size_t>(std::numeric_limits<int>::max()),
             "size_t value is too big to fit into an int.");
  return static_cast<int>(x);
}

// Fast cast of 32-bit unsigned int to float in [0..1) interval.
// See: http://xoshiro.di.unimi.it/#remarks, "Generating uniform doubles in
// the unit interval"
template <>
float StaticCast<uint32_t, float>(uint32_t x) {
  union {
    uint32_t u;
    float f;
  } r;
  r.u = 0x3f800000ul | (x >> 9);
  return r.f - 1.0f;
}

// Fast cast of 64-bit unsigned int to double in [0..1) interval.
// See: http://xoshiro.di.unimi.it/#remarks, "Generating uniform doubles in
// the unit interval"
template <>
double StaticCast<uint64_t, double>(uint64_t x) {
  union {
    uint64_t u;
    double d;
  } r;
  r.u = 0x3ff0000000000000ull | (x >> 12);
  return r.d - 1.0;
}

}  // namespace mdecpp
