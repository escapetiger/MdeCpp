// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: generic/marray.cc
// Author: Yi Cai
// ============================================================================

#include "generic/marray.h"

namespace mdecpp {

/// Macro for generating dynamic-size vector instantiations
#define MDECPP_MAKE_DYNAMIC_VECTOR(Type) \
  template class MArray<Type, MShape<kDynamic>>;

/// Macro for generating dynamic-size matrix instantiations
#define MDECPP_MAKE_DYNAMIC_MATRIX(Type) \
  template class MArray<Type, MShape<kDynamic, kDynamic>>;

/// Macro for generating static-size vector instantiations
#define MDECPP_MAKE_STATIC_VECTOR(Type, Size) \
  template class MArray<Type, MShape<Size>>;

/// Macro for generating static-size vector instantiations
#define MDECPP_MAKE_STATIC_MATRIX(Type, Size) \
  template class MArray<Type, MShape<Size, Size>>;

// Generate instantiations of dynamic-size arrays
MDECPP_MAKE_DYNAMIC_VECTOR(int)
MDECPP_MAKE_DYNAMIC_VECTOR(float)
MDECPP_MAKE_DYNAMIC_VECTOR(double)
MDECPP_MAKE_DYNAMIC_MATRIX(int)
MDECPP_MAKE_DYNAMIC_MATRIX(float)
MDECPP_MAKE_DYNAMIC_MATRIX(double)

// Generate instantiations of static-size arrays
MDECPP_MAKE_STATIC_VECTOR(int, 1)
MDECPP_MAKE_STATIC_VECTOR(int, 2)
MDECPP_MAKE_STATIC_VECTOR(int, 3)
MDECPP_MAKE_STATIC_VECTOR(float, 1)
MDECPP_MAKE_STATIC_VECTOR(float, 2)
MDECPP_MAKE_STATIC_VECTOR(float, 3)
MDECPP_MAKE_STATIC_VECTOR(double, 1)
MDECPP_MAKE_STATIC_VECTOR(double, 2)
MDECPP_MAKE_STATIC_VECTOR(double, 3)
MDECPP_MAKE_STATIC_MATRIX(int, 1)
MDECPP_MAKE_STATIC_MATRIX(int, 2)
MDECPP_MAKE_STATIC_MATRIX(int, 3)
MDECPP_MAKE_STATIC_MATRIX(float, 1)
MDECPP_MAKE_STATIC_MATRIX(float, 2)
MDECPP_MAKE_STATIC_MATRIX(float, 3)
MDECPP_MAKE_STATIC_MATRIX(double, 1)
MDECPP_MAKE_STATIC_MATRIX(double, 2)
MDECPP_MAKE_STATIC_MATRIX(double, 3)

#undef MDECPP_MAKE_DYNAMIC_VECTOR
#undef MDECPP_MAKE_DYNAMIC_MATRIX
#undef MDECPP_MAKE_STATIC_VECTOR
#undef MDECPP_MAKE_STATIC_MATRIX

}  // namespace mdecpp
