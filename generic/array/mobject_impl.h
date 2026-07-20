// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/mobject_impl.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MOBJECT_IMPL_H_
#define MDECPP_MOBJECT_IMPL_H_

/// @file mobject_impl.h
/// @brief Implementation of MObject free function operators
///
/// This file contains the implementations of free function operators for
/// MObject (scalar on left side). Arithmetic operation implementations are
/// handled by the expression template system in expr.h.
/// It should be included at the end of mobject.h.

#include "generic/array/expr.h"
#include "generic/core/operators.h"
#include "generic/array/mobject.h"

namespace mdecpp {

// ============================================================================
// Free Function Operators (scalar on left)
// ============================================================================

template <Arithmetic U, typename Derived>
inline auto operator-(U scalar, const MObject<Derived>& array) {
  const Derived& derived = array.derived();
  return ScalarExpr<U>(scalar, derived.GetSize(), derived.UseDevice()) -
         ObjectExpr<Derived>(derived);
}

template <Arithmetic U, typename Derived>
inline auto operator/(U scalar, const MObject<Derived>& array) {
  const Derived& derived = array.derived();
  return ScalarExpr<U>(scalar, derived.GetSize(), derived.UseDevice()) /
         ObjectExpr<Derived>(derived);
}

}  // namespace mdecpp

#endif  // MDECPP_MOBJECT_IMPL_H_
