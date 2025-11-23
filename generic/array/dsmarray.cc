// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/dsmarray.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

/// @file marray.cc
/// @brief Explicit template instantiations for DenseMArray
///
/// This file contains explicit instantiations of DenseMArray for common types
/// to reduce compilation time and binary size. By compiling these templates
/// once, we avoid recompiling them in every translation unit.

#include "generic/array/dsmarray.h"

namespace mdecpp {

/// Macro for generating dynamic-size vector instantiations and aliases
#define MDECPP_MAKE_DYNAMIC_VECTOR(Type, Suffix) \
  template class DenseMArray<Type, DShape<1>>;

/// Macro for generating dynamic-size matrix instantiations and aliases
#define MDECPP_MAKE_DYNAMIC_MATRIX(Type, Suffix) \
  template class DenseMArray<Type, DShape<2>>;

/// Macro for generating static-size vector instantiations and aliases
#define MDECPP_MAKE_STATIC_VECTOR(Type, Suffix, Size) \
  template class DenseMArray<Type, MShape<Size>>;

/// Macro for generating static-size matrix instantiations and aliases
#define MDECPP_MAKE_STATIC_MATRIX(Type, Suffix, Size) \
  template class DenseMArray<Type, MShape<Size, Size>>;

// Generate instiantiations and aliases for dynamic vectors
MDECPP_MAKE_DYNAMIC_VECTOR(int, i)
MDECPP_MAKE_DYNAMIC_VECTOR(bool, b)
MDECPP_MAKE_DYNAMIC_VECTOR(real_t, r)

// Generate instiantiations and aliases for dynamic matrices
MDECPP_MAKE_DYNAMIC_MATRIX(int, i)
MDECPP_MAKE_DYNAMIC_MATRIX(bool, b)
MDECPP_MAKE_DYNAMIC_MATRIX(real_t, r)

// Generate instiantiations and aliases for static vectors
MDECPP_MAKE_STATIC_VECTOR(int, i, 2)
MDECPP_MAKE_STATIC_VECTOR(int, i, 3)
MDECPP_MAKE_STATIC_VECTOR(int, i, 4)
MDECPP_MAKE_STATIC_VECTOR(bool, b, 2)
MDECPP_MAKE_STATIC_VECTOR(bool, b, 3)
MDECPP_MAKE_STATIC_VECTOR(bool, b, 4)
MDECPP_MAKE_STATIC_VECTOR(real_t, r, 2)
MDECPP_MAKE_STATIC_VECTOR(real_t, r, 3)
MDECPP_MAKE_STATIC_VECTOR(real_t, r, 4)

// Generate instiantiations and aliases for static matrices
MDECPP_MAKE_STATIC_MATRIX(int, i, 2)
MDECPP_MAKE_STATIC_MATRIX(int, i, 3)
MDECPP_MAKE_STATIC_MATRIX(int, i, 4)
MDECPP_MAKE_STATIC_MATRIX(bool, b, 2)
MDECPP_MAKE_STATIC_MATRIX(bool, b, 3)
MDECPP_MAKE_STATIC_MATRIX(bool, b, 4)
MDECPP_MAKE_STATIC_MATRIX(real_t, r, 2)
MDECPP_MAKE_STATIC_MATRIX(real_t, r, 3)
MDECPP_MAKE_STATIC_MATRIX(real_t, r, 4)

#undef MDECPP_MAKE_DYNAMIC_VECTOR
#undef MDECPP_MAKE_DYNAMIC_MATRIX
#undef MDECPP_MAKE_STATIC_VECTOR
#undef MDECPP_MAKE_STATIC_MATRIX

}  // namespace mdecpp
