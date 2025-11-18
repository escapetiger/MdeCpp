// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/mobject_impl.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_GENERIC_MOBJECT_IMPL_H_
#define MDECPP_GENERIC_MOBJECT_IMPL_H_

/// @file mobject_impl.h
/// @brief Implementation of MObject free function operators
///
/// This file contains the implementations of free function operators for
/// MObject (scalar on left side). Arithmetic operation implementations are
/// handled by the expression template system in expr.h.
/// It should be included at the end of mobject.h.

#include "generic/expr.h"
#include "generic/operators.h"

namespace mdecpp {

// ============================================================================
// Free Function Operators (scalar on left)
// ============================================================================

template <Arithmetic U, typename Derived>
inline auto operator-(U scalar, const MObject<Derived>& array) {
  return BinaryExpr<SubOp<typename Derived::ValueType>, ScalarExpr<U>,
                    Derived>(ScalarExpr<U>(scalar), array.derived());
}

template <Arithmetic U, typename Derived>
inline auto operator/(U scalar, const MObject<Derived>& array) {
  return BinaryExpr<DivOp<typename Derived::ValueType>, ScalarExpr<U>,
                    Derived>(ScalarExpr<U>(scalar), array.derived());
}

}  // namespace mdecpp

#endif  // MDECPP_GENERIC_MOBJECT_IMPL_H_
