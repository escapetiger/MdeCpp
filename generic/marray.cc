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
  template class MArray<Type, MShape<kDynamicExtent>>;

/// Macro for generating dynamic-size matrix instantiations
#define MDECPP_MAKE_DYNAMIC_MATRIX(Type) \
  template class MArray<Type, MShape<kDynamicExtent, kDynamicExtent>>;

/// Macro for generating static-size vector instantiations
#define MDECPP_MAKE_STATIC_VECTOR(Type, Size) \
  template class MArray<Type, MShape<Size>>;

/// Macro for generating static-size vector instantiations
#define MDECPP_MAKE_STATIC_MATRIX(Type, Size) \
  template class MArray<Type, MShape<Size, Size>>;

// Generate instantiations of dynamic-size arrays
MDECPP_MAKE_DYNAMIC_VECTOR(int)
MDECPP_MAKE_DYNAMIC_VECTOR(real_t)
MDECPP_MAKE_DYNAMIC_MATRIX(int)
MDECPP_MAKE_DYNAMIC_MATRIX(real_t)

// Generate instantiations of static-size arrays
MDECPP_MAKE_STATIC_VECTOR(int, 2)
MDECPP_MAKE_STATIC_VECTOR(int, 3)
MDECPP_MAKE_STATIC_VECTOR(int, 4)
MDECPP_MAKE_STATIC_VECTOR(real_t, 2)
MDECPP_MAKE_STATIC_VECTOR(real_t, 3)
MDECPP_MAKE_STATIC_VECTOR(real_t, 4)
MDECPP_MAKE_STATIC_MATRIX(int, 2)
MDECPP_MAKE_STATIC_MATRIX(int, 3)
MDECPP_MAKE_STATIC_MATRIX(int, 4)
MDECPP_MAKE_STATIC_MATRIX(real_t, 2)
MDECPP_MAKE_STATIC_MATRIX(real_t, 3)
MDECPP_MAKE_STATIC_MATRIX(real_t, 4)

#undef MDECPP_MAKE_DYNAMIC_VECTOR
#undef MDECPP_MAKE_DYNAMIC_MATRIX
#undef MDECPP_MAKE_STATIC_VECTOR
#undef MDECPP_MAKE_STATIC_MATRIX

}  // namespace mdecpp
