// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/numeric.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "generic/core/numeric.h"

namespace mdecpp {

template <>
int Pow<int>(int base, int exp) {
  MDECPP_VERIFY(exp >= 0, "exponential power must be non-negative");

  int result = 1;
  for (;;) {
    if (exp & 1) result *= base;
    exp >>= 1;
    if (!exp) break;
    base *= base;
  }
  return result;
}

}  // namespace mdecpp
