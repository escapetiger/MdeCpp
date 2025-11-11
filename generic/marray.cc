// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: generic/marray.cc
// Author: Yi Cai
// ============================================================================

#include "generic/marray.h"

namespace mdecpp {

// Explicit template instantiations for common types
#define MDECPP_MAKE_DYNAMIC_MARRAYS(Type, Suffix)      \
  template class MArray<Type, MShape<kDynamicExtent>>; \
  template class MArray<Type, MShape<kDynamicExtent, kDynamicExtent>>;

#define MDECPP_MAKE_STATIC_MARRAYS(Type, Suffix, Size) \
  template class MArray<Type, MShape<Size>>;           \
  template class MArray<Type, MShape<Size, Size>>;

// Generate instantiations of dynamic-size arrays
MDECPP_MAKE_DYNAMIC_MARRAYS(int, i)
MDECPP_MAKE_DYNAMIC_MARRAYS(float, f)
MDECPP_MAKE_DYNAMIC_MARRAYS(double, d)

// Generate instantiations of static-size arrays
MDECPP_MAKE_STATIC_MARRAYS(int, i, 1)
MDECPP_MAKE_STATIC_MARRAYS(int, i, 2)
MDECPP_MAKE_STATIC_MARRAYS(int, i, 3)
MDECPP_MAKE_STATIC_MARRAYS(float, f, 1)
MDECPP_MAKE_STATIC_MARRAYS(float, f, 2)
MDECPP_MAKE_STATIC_MARRAYS(float, f, 3)
MDECPP_MAKE_STATIC_MARRAYS(double, d, 1)
MDECPP_MAKE_STATIC_MARRAYS(double, d, 2)
MDECPP_MAKE_STATIC_MARRAYS(double, d, 3)

#undef MDECPP_MAKE_DYNAMIC_MARRAYS
#undef MDECPP_MAKE_STATIC_MARRAYS

}  // namespace mdecpp
