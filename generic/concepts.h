// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/concepts.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_GENERIC_CONCEPTS_H_
#define MDECPP_GENERIC_CONCEPTS_H_

/// @file concepts.h
/// @brief C++20 concepts for type constraints in MdeCpp
///
/// This header provides C++20 concepts to replace SFINAE-based constraints,
/// improving compilation speed and error messages.

#include <concepts>
#include <type_traits>
#include <string_view>

#include "generic/typedefs.h"

namespace mdecpp {

/// @brief Concept for types convertible to another type
/// @tparam From Source type
/// @tparam To Target type
template <typename From, typename To>
concept ConvertibleTo = std::is_convertible_v<From, To>;

/// @brief Concept for trivial types (POD types)
/// @tparam T Type to check
template <typename T>
concept Trivial = std::is_trivial_v<T>;

/// @brief Concept for copyable types
/// @tparam T Type to check
template <typename T>
concept Copyable =
    std::is_copy_constructible_v<T> && std::is_copy_assignable_v<T>;

/// @brief Concept for movable types
/// @tparam T Type to check
template <typename T>
concept Movable =
    std::is_move_constructible_v<T> && std::is_move_assignable_v<T>;

/// @brief Concept for arithmetic types (integral or floating-point)
/// @tparam T Type to check
template <typename T>
concept Arithmetic = std::is_arithmetic_v<T>;

/// @brief Concept for integral types
/// @tparam T Type to check
template <typename T>
concept Integral = std::is_integral_v<T>;

/// @brief Concept for floating-point types
/// @tparam T Type to check
template <typename T>
concept FloatingPoint = std::is_floating_point_v<T>;

/// @brief Concept for string-like types
/// @tparam T Type to check
template <typename T>
concept String = std::constructible_from<std::string_view, T>;

/// @brief Concept for arithmetic or string-like types
/// @tparam T Type to check
template <typename T>
concept ArithmeticOrString = Arithmetic<T> || String<T>;

/// @brief Concept for static shapes (all extents known at compile-time)
/// @tparam Shape Shape type
template <typename Shape>
concept StaticShape = std::decay_t<Shape>::IsStatic();

/// @brief Concept for dynamic shapes (at least one extent runtime-determined)
/// @tparam Shape Shape type
template <typename Shape>
concept DynamicShape = std::decay_t<Shape>::IsDynamic();

/// @brief Concept for shapes with rank > 1
/// @tparam Shape Shape type
template <typename Shape>
concept HighRankShape = (std::decay_t<Shape>::GetRank() > 1);

/// @brief Concept for aligned shapes with specific rank
/// @tparam Shape Shape type
/// @tparam Rank Required rank
template <typename Shape, int Rank>
concept AlignedShape = std::decay_t<Shape>::IsStatic() ||
                       (std::decay_t<Shape>::GetDynamicRank() == Rank);

/// @brief Concept for non-stride layouts (LayoutLeft or LayoutRight)
/// @tparam L Layout type
///
/// Replaces: std::enable_if_t<!std::is_same_v<L, LayoutStride>>
template <typename L>
concept NonStrideLayout =
    std::is_same_v<L, LayoutLeft> || std::is_same_v<L, LayoutRight>;

/// @brief Concept for stride-based layout
/// @tparam L Layout type
template <typename L>
concept StrideLayout = std::is_same_v<L, LayoutStride>;

/// @brief Concept for tensor types
/// @tparam T Type to check
template <typename T>
concept TensorLike = IsMArray<std::decay_t<T>>::value;

/// @brief Concept for scalar types (rank-0 tensor)
/// @tparam T Type to check
template <typename T>
concept ScalarLike = Arithmetic<T> || IsScalar<std::decay_t<T>>::value;

/// @brief Concept for vector types (rank-1 tensor)
/// @tparam T Type to check
template <typename T>
concept VectorLike =
    IsVector<std::decay_t<T>>::value || IsScalar<std::decay_t<T>>::value;

/// @brief Concept for dynamic vector types (rank-1 dynamic tensor)
/// @tparam T Type to check
template <typename T>
concept DynamicVectorLike =
    IsDVector<std::decay_t<T>>::value || IsScalar<std::decay_t<T>>::value;

/// @brief Concept for static vector types (rank-1 static tensor)
/// @tparam T Type to check
template <typename T>
concept StaticVectorLike =
    IsSVector<std::decay_t<T>>::value || IsScalar<std::decay_t<T>>::value;

/// @brief Concept for matrix types (rank-2 tensor)
/// @tparam T Type to check
template <typename T>
concept MatrixLike = IsMatrix<std::decay_t<T>>::value || VectorLike<T>;

/// @brief Concept for dynamic matrix types (rank-2 dynamic tensor)
/// @tparam T Type to check
template <typename T>
concept DynamicMatrixLike =
    IsDMatrix<std::decay_t<T>>::value || DynamicVectorLike<T>;

/// @brief Concept for static matrix types (rank-2 static tensor)
/// @tparam T Type to check
template <typename T>
concept StaticMatrixLike =
    IsSMatrix<std::decay_t<T>>::value || StaticVectorLike<T>;

/// @brief Concept for expression types
template <typename T>
concept ExprLike = IsExpr<std::decay_t<T>>::value;

/// @brief Concept for tensor or expression types
template <typename T>
concept TensorOrExpr = TensorLike<T> || ExprLike<T>;

}  // namespace mdecpp

#endif  // MDECPP_GENERIC_CONCEPTS_H_
