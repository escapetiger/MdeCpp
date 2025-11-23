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
/// improving compilation speed and error messages. The concept system is
/// organized into several categories:
///
/// @par Concept Categories:
/// - **Basic Types**: Arithmetic, Integral, FloatingPoint, String, etc.
/// - **MObject Interface**: ObjectLike (requires MObject CRTP interface)
/// - **Storage Types**: DenseMArrayLike, SparseMArrayLike, MArrayLike
/// - **Shape Properties**: StaticShape, DynamicShape, HighRankShape
/// - **Layout Properties**: NonStrideLayout, StrideLayout
/// - **Mathematical Types**: ScalarLike, VectorLike, MatrixLike, TensorLike
/// - **Expression Types**: ExpressionLike
///
/// @par Design Philosophy:
/// Concepts are organized hierarchically, with more specific concepts building
/// on more general ones. The ObjectLike concept is the foundation for all
/// mathematical object types in MdeCpp.

#include <concepts>
#include <type_traits>
#include <string_view>

#include "generic/core/typedefs.h"

namespace mdecpp {

// ============================================================================
// Basic Type Concepts
// ============================================================================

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

/// @brief Concept for signed integral types
/// @tparam T Type to check
template <typename T>
concept SignedIntegral = std::is_signed_v<T>;

/// @brief Concept for unsigned integral types
/// @tparam T Type to check
template <typename T>
concept UnsignedIntegral = std::is_unsigned_v<T>;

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

// ============================================================================
// MObject Interface Concept
// ============================================================================

/// @brief Concept for types that satisfy the MObject interface
///
/// A type T satisfies ObjectLike if it provides the complete MObject interface:
/// - Shape queries: GetSize(), GetRank(), GetExtent(int)
/// - Memory access: Read(), Write(), ReadWrite()
/// - Host access: HostRead(), HostWrite(), HostReadWrite()
/// - Device control: UseDevice() query and setter
///
/// @tparam T Type to check
///
/// @par Usage:
/// @code
/// template <ObjectLike Obj>
/// void ProcessObject(const Obj& obj) {
///   const auto* data = obj.Read();
///   int size = obj.GetSize();
///   // ...
/// }
/// @endcode
template <typename T>
concept MObjectLike =
    requires(T obj, const T const_obj, int dim, bool use_dev) {
      // Shape query interface
      { const_obj.GetSize() } -> std::convertible_to<int>;
      { const_obj.GetRank() } -> std::convertible_to<int>;
      { const_obj.GetExtent(dim) } -> std::convertible_to<int>;
      { const_obj.IsEmpty() } -> std::convertible_to<bool>;

      // Memory access interface (unified)
      {
        const_obj.Read(use_dev)
      } -> std::convertible_to<const typename T::ValueType*>;
      { obj.Write(use_dev) } -> std::convertible_to<typename T::ValueType*>;
      { obj.ReadWrite(use_dev) } -> std::convertible_to<typename T::ValueType*>;

      // Host-specific access
      {
        const_obj.HostRead()
      } -> std::convertible_to<const typename T::ValueType*>;
      { obj.HostWrite() } -> std::convertible_to<typename T::ValueType*>;
      { obj.HostReadWrite() } -> std::convertible_to<typename T::ValueType*>;

      // Device control
      { const_obj.UseDevice() } -> std::convertible_to<bool>;
      { obj.UseDevice(use_dev) } -> std::same_as<void>;

      // Type aliases required
      typename T::ValueType;
    };

// ============================================================================
// Storage Type Concepts (based on type traits)
// ============================================================================

/// @brief Concept for dense array types (DenseMArray)
/// @tparam T Type to check
template <typename T>
concept DenseMArrayLike = IsDenseMArray<std::decay_t<T>>::value;

/// @brief Concept for sparse array types (SparseMArray)
/// @tparam T Type to check
template <typename T>
concept SparseMArrayLike = IsSparseMArray<std::decay_t<T>>::value;

/// @brief Concept for any array type (dense or sparse)
/// @tparam T Type to check
template <typename T>
concept MArrayLike = DenseMArrayLike<T> || SparseMArrayLike<T>;

// ============================================================================
// Shape Property Concepts
// ============================================================================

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

// ============================================================================
// Layout Property Concepts
// ============================================================================

/// @brief Concept for non-stride layouts (LayoutLeft or LayoutRight)
/// @tparam L Layout type
template <typename L>
concept NonStrideLayout =
    std::is_same_v<L, LayoutLeft> || std::is_same_v<L, LayoutRight>;

/// @brief Concept for stride-based layout
/// @tparam L Layout type
template <typename L>
concept StrideLayout = std::is_same_v<L, LayoutStride>;

/// @brief Concept for column-major layout
/// @tparam L Layout type
template <typename L>
concept ColumnMajorLayout = std::is_same_v<L, LayoutLeft>;

/// @brief Concept for row-major layout
/// @tparam L Layout type
template <typename L>
concept RowMajorLayout = std::is_same_v<L, LayoutRight>;

// ============================================================================
// Mathematical Type Concepts (Rank-based)
// ============================================================================

/// @brief Concept for scalar types (rank-0 tensor or arithmetic)
/// @tparam T Type to check
template <typename T>
concept ScalarLike = Arithmetic<T> || IsScalar<std::decay_t<T>>::value;

/// @brief Concept for vector types (rank-1 tensor or scalar)
/// @tparam T Type to check
template <typename T>
concept VectorLike =
    IsVector<std::decay_t<T>>::value || IsScalar<std::decay_t<T>>::value;

/// @brief Concept for dynamic vector types
/// @tparam T Type to check
template <typename T>
concept DynamicVectorLike =
    IsDVector<std::decay_t<T>>::value || IsScalar<std::decay_t<T>>::value;

/// @brief Concept for static vector types
/// @tparam T Type to check
template <typename T>
concept StaticVectorLike =
    IsSVector<std::decay_t<T>>::value || IsScalar<std::decay_t<T>>::value;

/// @brief Concept for matrix types (rank-2 tensor or lower rank)
/// @tparam T Type to check
template <typename T>
concept MatrixLike = IsMatrix<std::decay_t<T>>::value || VectorLike<T>;

/// @brief Concept for dynamic matrix types
/// @tparam T Type to check
template <typename T>
concept DynamicMatrixLike =
    IsDMatrix<std::decay_t<T>>::value || DynamicVectorLike<T>;

/// @brief Concept for static matrix types
/// @tparam T Type to check
template <typename T>
concept StaticMatrixLike =
    IsSMatrix<std::decay_t<T>>::value || StaticVectorLike<T>;

/// @brief Concept for general tensor types (alias for MArrayLike)
/// @tparam T Type to check
template <typename T>
concept TensorLike = MArrayLike<T>;

// ============================================================================
// Expression Template Concepts
// ============================================================================

/// @brief Concept for expression types
/// @tparam T Type to check
template <typename T>
concept ExpressionLike = IsExpression<std::decay_t<T>>::value;

// ============================================================================
// Sparse Array Concepts
// ============================================================================

/// @brief Concept for sparse layout types
/// @tparam T Type to check
template <typename T>
concept SparseLayoutLike = IsSparseLayout<T>::value;

/// @brief Concept for sparse matrix types (rank-2 sparse arrays)
/// @tparam T Type to check
template <typename T>
concept SparseMatrixLike = SparseMArrayLike<T> && IsMatrix<std::decay_t<T>>::value;

/// @brief Concept for dense matrix types (rank-2 dense arrays)
/// @tparam T Type to check
template <typename T>
concept DenseMatrixLike = DenseMArrayLike<T> && IsMatrix<std::decay_t<T>>::value;

/// @brief Concept for sparse tensor types (alias for SparseMArrayLike)
/// @tparam T Type to check
template <typename T>
concept SparseTensorLike = SparseMArrayLike<T>;

/// @brief Concept for dense tensor types (alias for DenseMArrayLike)
/// @tparam T Type to check
template <typename T>
concept DenseTensorLike = DenseMArrayLike<T>;

}  // namespace mdecpp

#endif  // MDECPP_GENERIC_CONCEPTS_H_
