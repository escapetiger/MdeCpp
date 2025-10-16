// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: utils/numerics.cc
// Author: Yi Cai
// Date: 2025-07-04
// ============================================================================

#include "utils/numerics.h"

namespace mde {

template struct AbsoluteValue<int>;
template struct AbsoluteValue<float>;
template struct AbsoluteValue<double>;

template struct FuzzyVanish<int>;
template struct FuzzyVanish<float>;
template struct FuzzyVanish<double>;

template struct Equal<int>;
template struct Equal<float>;
template struct Equal<double>;

template struct NotEqual<int>;
template struct NotEqual<float>;
template struct NotEqual<double>;

template struct Less<int>;
template struct Less<float>;
template struct Less<double>;

template struct LessEqual<int>;
template struct LessEqual<float>;
template struct LessEqual<double>;

template struct Greater<int>;
template struct Greater<float>;
template struct Greater<double>;

template struct GreaterEqual<int>;
template struct GreaterEqual<float>;
template struct GreaterEqual<double>;

template struct FuzzyLess<float>;
template struct FuzzyLess<double>;

template struct FuzzyGreater<float>;
template struct FuzzyGreater<double>;

template struct Maximum<int, int>;
template struct Maximum<float, float>;
template struct Maximum<double, double>;

template struct Minimum<int, int>;
template struct Minimum<float, float>;
template struct Minimum<double, double>;

template struct Sign<int, int>;
template struct Sign<float, float>;
template struct Sign<double, double>;

template struct Modulo<int>;
template struct Modulo<float>;
template struct Modulo<double>;

template struct Sqrt<float>;
template struct Sqrt<double>;

template struct Pow<int>;
template struct Pow<float>;
template struct Pow<double>;

template struct Factorial<int>;

template struct Binomial<int>;

template struct Sum<int>;
template struct Sum<float>;
template struct Sum<double>;

template struct Product<int>;
template struct Product<float>;
template struct Product<double>;

template struct InnerProduct<int>;
template struct InnerProduct<float>;
template struct InnerProduct<double>;

}  // namespace mde
