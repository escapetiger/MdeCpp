// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/typedefs.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_TYPEDEFS_H_
#define MDECPP_TYPEDEFS_H_

/// @file typedefs.h
/// @brief Common type definitions and aliases
/// This module provides common type definitions and aliases used throughout
/// MdeCpp, including:
/// - Standard integer types (e.g., int32, uint64)
/// - Floating-point types (e.g., float32, float64)
/// - Complex number types (e.g., complex64, complex128)
/// - Type traits for numeric types

#include <cstdint>
#include <utility>

#include "generic/core/error.h"

namespace mdecpp {

namespace details {
// Build an integer_sequence<int, I, I, ..., I> (length N)
template <int I, class Seq>
struct RepeatIntImpl;

template <int I, std::size_t... Is>
struct RepeatIntImpl<I, std::index_sequence<Is...>> {
  // (void)Is silences "unused" and expands N times; each element is I
  using Type = std::integer_sequence<int, (static_cast<void>(Is), I)...>;
};
}  // namespace details

/// @brief Generate an integer_sequence with repeated values
///
/// @tparam I Value to repeat
/// @tparam N Number of repetitions
template <int I, std::size_t N>
using RepeatInt =
    typename details::RepeatIntImpl<I, std::make_index_sequence<N>>::Type;

/// @brief Sentinel value for dynamic extent
inline constexpr int kDynamicExtent = -1;

/// @brief Repeat kDynamic N times
///
/// @tparam N Number of repetitions
template <std::size_t N>
using DynamicExtents = RepeatInt<kDynamicExtent, N>;

// ============================================================================
// CPointer/CArray declarations and type aliases
// ============================================================================

/// @brief Forward declaration of CPointerTree
///
/// @tparam T Base element type
/// @tparam N Nesting depth
template <typename T, int N>
struct CPointerTree;

/// @brief Convenient alias for nested C pointer types
///
/// @tparam T Base element type
/// @tparam N Nesting depth (default: 1 for single pointer)
///
/// @par Examples:
/// - CPointer<double, 1> is double*
/// - CPointer<double, 2> is double**
/// - CPointer<double, 3> is double***
template <typename T, int N = 1>
using CPointer = typename CPointerTree<T, N>::ElementType;

/// @brief Forward declaration of CArrayTree
///
/// @tparam T Base element type
/// @tparam Extents Dimensions of the array (variadic)
template <typename T, int... Extents>
struct CArrayTree;

/// @brief Convenient alias for nested C array types
///
/// @tparam T Base element type
/// @tparam Extents Dimensions of the array (variadic)
///
/// @par Examples:
/// - CArray<double, 5> is double[5]
/// - CArray<double, 3, 4> is double[3][4]
/// - CArray<double, 2, 3, 4> is double[2][3][4]
template <typename T, int... Extents>
using CArray = typename CArrayTree<T, (Extents)...>::ContainerType;

/// @brief Details for CVector and CMatrix type traits
namespace details {

template <typename T, int N = kDynamicExtent>
struct CVectorTraits {
  MDECPP_STATIC_ASSERT(N >= 0 || N == kDynamicExtent,
                       "N must be >= 0 or kDynamicExtent (-1).");
  using ContainerType =
      std::conditional_t<(N >= 0), CArray<T, 1, N>, CPointer<T, 1>>;
};

template <typename T, int M = kDynamicExtent, int N = kDynamicExtent>
struct CMatrixTraits {
  MDECPP_STATIC_ASSERT((M >= 0 || M == kDynamicExtent),
                       "Row extent must be >= 0 or kDynamicExtent (-1).");
  MDECPP_STATIC_ASSERT((N >= 0 || N == kDynamicExtent),
                       "Column extent must be >= 0 or kDynamicExtent (-1).");
  // If both static => CArray; otherwise fallback to pointer representation
  using ContainerType = std::conditional_t<(M >= 0 && N >= 0),
                                           CArray<T, 2, M, N>, CPointer<T, 2>>;
};

}  // namespace details

/// @brief Alias for C-style vector type
///
/// @tparam T Element type
/// @tparam N Size of the vector (default: kDynamicExtent for dynamic size)
///
// @par Usage Examples:
/// - CVector<double, 5> is double[5]
/// - CVector<double> is double*
template <typename T, int N = kDynamicExtent>
using CVector = typename details::CVectorTraits<T, N>::ContainerType;

/// @brief Alias for C-style matrix type
///
/// @tparam T Element type
/// @tparam M Number of rows (default: kDynamicExtent for dynamic size)
/// @tparam N Number of columns (default: kDynamicExtent for dynamic size)
///
/// @par Usage Examples:
/// - CMatrix<double, 3, 4> is double[3][4]
/// - CMatrix<double, 3> is double(*)[3]
/// - CMatrix<double> is double**
template <typename T, int M = kDynamicExtent, int N = kDynamicExtent>
using CMatrix = typename details::CMatrixTraits<T, M, N>::ContainerType;

// ===========================================================================
// MShape declarations, type traits, and type aliases
// ============================================================================

/// @brief Forward declaration of MShape
/// @tparam ...Extents Extents of each dimension
template <int... Extents>
class MShape;

/// @brief Check if T is a MShape type
/// @tparam T Type to check
template <typename T>
struct IsMShape : std::false_type {};
template <int... Extents>
struct IsMShape<MShape<Extents...>> : std::true_type {};

/// @brief Helper to generate dynamic shape type aliases
namespace details {

template <typename Sequence>
struct DShapeAlias;

template <int... Extents>
struct DShapeAlias<std::integer_sequence<int, Extents...>> {
  using Type = MShape<Extents...>;
};

}  // namespace details

/// @brief Generic dynamic shape with arbitrary rank
template <int Rank>
using DShape = typename details::DShapeAlias<DynamicExtents<Rank>>::Type;

// ============================================================================
// Layout tags and type traits
// ============================================================================

/// @brief Layout tag for column-major (Fortran-style) storage
struct LayoutLeft;

/// @brief Layout tag for row-major (C-style) storage
struct LayoutRight;

/// @brief Layout tag for strided storage
struct LayoutStride;

/// @brief Check if T is a valid layout type
/// @tparam T Type to check
template <typename T>
struct IsLayout : std::false_type {};
template <>
struct IsLayout<LayoutLeft> : std::true_type {};
template <>
struct IsLayout<LayoutRight> : std::true_type {};
template <>
struct IsLayout<LayoutStride> : std::true_type {};

/// @brief Default layout policy based on configuration
///
/// MdeCpp uses LayoutLeft (column-major) by default to align with traditional
/// BLAS/LAPACK conventions. This can be changed to LayoutRight (row-major)
/// by defining MDECPP_USE_ROW_MAJOR in the configuration.
#ifdef MDECPP_USE_ROW_MAJOR
using DefaultLayout = LayoutRight;
#else
using DefaultLayout = LayoutLeft;
#endif

// ============================================================================
// SparseLayout tag and type traits
// ============================================================================

/// @brief Sparse layout tag for column-major compression (CSC)
struct SparseLayoutLeft;

/// @brief Sparse layout tag for row-major compression (CSR)
struct SparseLayoutRight;

/// @brief Sparse layout tag for coordinate format (COO)
struct SparseLayoutStride;

#ifdef MDECPP_USE_ROW_MAJOR
/// @brief Default sparse layout (CSR when row-major is preferred)
using DefaultSparseLayout = SparseLayoutRight;
#else
/// @brief Default sparse layout (CSC when column-major is preferred)
using DefaultSparseLayout = SparseLayoutLeft;
#endif

/// @brief Check if T is a valid sparse layout type
/// @tparam T Type to check
template <typename T>
struct IsSparseLayout : std::false_type {};
template <>
struct IsSparseLayout<SparseLayoutLeft> : std::true_type {};
template <>
struct IsSparseLayout<SparseLayoutRight> : std::true_type {};
template <>
struct IsSparseLayout<SparseLayoutStride> : std::true_type {};

// ============================================================================
// MIndex declarations and type aliases
// ============================================================================

/// @brief Forward declaration of MIndex
///
/// @tparam Shape Multi-dimensional shape
/// @tparam Layout Memory layout policy
template <typename Shape, typename Layout = DefaultLayout>
class MIndex;

/// @brief Alias for static multi-index
/// @tparam ...Extents Extents of each dimension
template <int... Extents>
using SIndex = MIndex<MShape<Extents...>>;

/// @brief Helper to generate dynamic multi-index type aliases
namespace details {

template <typename Sequence>
struct DIndexAlias;

template <int... Extents>
struct DIndexAlias<std::integer_sequence<int, Extents...>> {
  using Type = MIndex<MShape<Extents...>>;
};

}  // namespace details

/// @brief Alias for dynamic multi-index
/// @tparam Rank Rank of the multi-index
template <int Rank>
using DIndex = typename details::DIndexAlias<DynamicExtents<Rank>>::Type;

// ============================================================================
// MIterator declarations and type aliases
// ============================================================================

/// @brief Forward declaration of MIterator
///
/// @tparam Shape Multi-dimensional shape
/// @tparam Layout Memory layout policy (default: DefaultLayout)
template <typename Shape, typename Layout = DefaultLayout>
class MIterator;

/// @brief Alias for static multi-iterator with arbitrary extents
/// @tparam ...Extents Extents of each dimension
template <int... Extents>
using SIterator = MIterator<MShape<Extents...>>;

/// @brief Helper to generate dynamic multi-iterator type aliases
namespace details {

template <typename Sequence>
struct DIteratorAlias;

template <int... Extents>
struct DIteratorAlias<std::integer_sequence<int, Extents...>> {
  using Type = MIterator<MShape<Extents...>>;
};

}  // namespace details

/// @brief Alias for dynamic multi-iterator with arbitrary rank
///
/// @tparam Rank Rank of the multi-iterator
template <int Rank>
using DIterator = typename details::DIteratorAlias<DynamicExtents<Rank>>::Type;

// ============================================================================
// DenseMArray/SparseMArray declarations and type aliases
// ============================================================================

/// @brief Forward declaration of MObject (CRTP base class)
///
/// @tparam Derived Most derived class in hierarchy
template <typename Derived>
class MObject;

/// @brief Forward declaration of DenseMArray (dense array)
///
/// @tparam T Element type
/// @tparam Shape Shape type (static or dynamic)
/// @tparam Layout Memory layout policy
template <typename T, typename Shape, typename Layout = DefaultLayout>
class DenseMArray;

/// @brief Forward declaration of SparseMArray (sparse array)
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Sparse layout type (default: DefaultSparseLayout)
template <typename T, typename Shape, typename Layout = DefaultSparseLayout>
class SparseMArray;

/// @brief View type alias for non-owning views with custom strides
///
/// MArrayView is a convenience alias for DenseMArray with LayoutStride layout.
/// All view operations (Transpose, Permute, Slice, etc.) return MArrayView
/// to enable zero-copy access patterns with custom strides.
///
/// @tparam T Element type
/// @tparam Shape Shape type (static or dynamic)
///
/// @par Usage:
/// @code
/// DMatrix<double> mat(3, 4);
/// MArrayView<double, DShape<2>> mat_T = mat.Transpose();  // Zero-copy view
/// @endcode
template <typename T, typename Shape>
using MArrayView = DenseMArray<T, Shape, LayoutStride>;

/// @brief Sparse array view type alias (COO format)
///
/// SpMArrayView is a convenience alias for SparseMArray with SparseLayoutStride.
/// Represents sparse arrays in Coordinate (COO) format.
///
/// @tparam T Element type
/// @tparam Shape Shape type (static or dynamic)
///
/// @par Usage:
/// @code
/// SpDMatrix<double> sparse_mat(100, 100);
/// SpMArrayView<double, DShape<2>> view = /* sparse view operation */;
/// @endcode
template <typename T, typename Shape>
using SpMArrayView = SparseMArray<T, Shape, SparseLayoutStride>;

// Helper template to generate MShape with N dynamic extents
namespace details {
template <typename T, class Seq>
struct DTensorAlias;

template <typename T, int... Extents>
struct DTensorAlias<T, std::integer_sequence<int, Extents...>> {
  using Type = DenseMArray<T, MShape<Extents...>>;
};
}  // namespace details

/// @brief Dense/Sparse scalar type (rank-0 tensor)
/// @tparam T Element type
/// @par Usage:
/// @code
/// Scalar<double> s;          // Scalar of type double
/// Scalar<int> si;            // Scalar of type int
/// s = 3.14;                  // Assign value
/// double val = s();          // Access value
/// @endcode
template <typename T, typename Layout = DefaultLayout>
using Scalar = DenseMArray<T, DShape<0>, Layout>;
template <typename T, typename Layout = DefaultSparseLayout>
using SpScalar = SparseMArray<T, DShape<0>, Layout>;

/// @brief Generic dynamic-size dense/sparse tensor type with arbitrary rank
/// @tparam T Element type
/// @tparam Rank Number of dimensions (rank of the tensor)
///
/// @par Usage:
/// @code
/// DTensor<double, 3> t3(10, 20, 30);           // 3D dense tensor
/// SpDTensor<double, 3> t3(10, 20, 30);         // 3D sparse tensor
/// @endcode
template <typename T, int Rank, typename Layout = DefaultLayout>
using DTensor = DenseMArray<T, DShape<Rank>, Layout>;
template <typename T, int Rank, typename Layout = DefaultSparseLayout>
using SpDTensor = SparseMArray<T, DShape<Rank>, Layout>;

/// @brief Generic dynamic-size dense/sparse vector type
/// @tparam T Element type
///
/// @par Usage:
/// @code
/// DVector<double> v(100);     // Dynamic dense vector
/// SpDVector<double> v(100);   // Dynamic sparse vector
/// @endcode
template <typename T, typename Layout = DefaultLayout>
using DVector = DTensor<T, 1, Layout>;
template <typename T, typename Layout = DefaultSparseLayout>
using SpDVector = SpDTensor<T, 1, Layout>;

/// @brief Generic dynamic-size dense/sparse matrix type
/// @tparam T Element type
///
/// @par Usage:
/// @code
/// DMatrix<double> m(10, 20);  // Dynamic dense matrix
/// SpDMatrix<double> m(10, 20); // Dynamic sparse matrix
/// @endcode
template <typename T, typename Layout = DefaultLayout>
using DMatrix = DTensor<T, 2, Layout>;
template <typename T, typename Layout = DefaultSparseLayout>
using SpDMatrix = SpDTensor<T, 2, Layout>;

/// @brief Generic static-size dense/sparse tensor type with arbitrary extents
/// @tparam T Element type
/// @tparam Extents Extents of each dimension
/// @par Usage:
/// @code
/// STensor<double, 2, 3, 4> t3;    // 3D dense tensor
/// SpSTensor<double, 2, 3, 4> t3;  // 3D sparse tensor
/// @endcode
template <typename T, typename Layout = DefaultLayout, int... Extents>
using STensor = DenseMArray<T, MShape<Extents...>, Layout>;
template <typename T, typename Layout = DefaultSparseLayout, int... Extents>
using SpSTensor = SparseMArray<T, MShape<Extents...>, Layout>;

/// @brief Generic static-size dense/sparse vector type
/// @tparam T Element type
/// @tparam N Vector dimension
///
/// @par Usage:
/// @code
/// SVector<double, 3> v;      // 3D dense vector
/// SpSVector<double, 3> v;    // 3D sparse vector
/// @endcode
template <typename T, int N, typename Layout = DefaultLayout>
using SVector = STensor<T, Layout, N>;
template <typename T, int N, typename Layout = DefaultSparseLayout>
using SpSVector = SpSTensor<T, Layout, N>;

/// @brief Generic static-size dense/sparse matrix type
/// @tparam T Element type
/// @tparam M Number of rows
/// @tparam N Number of columns
/// @tparam Layout Layout type
/// @par Usage:
/// @code
/// SMatrix<double, 3, 3> m;    // 3x3 dense matrix
/// SpSMatrix<double, 2, 4> im; // 2x4 sparse matrix
/// @endcode
template <typename T, int M, int N, typename Layout = DefaultLayout>
using SMatrix = STensor<T, Layout, M, N>;
template <typename T, int M, int N, typename Layout = DefaultSparseLayout>
using SpSMatrix = SpSTensor<T, Layout, M, N>;

/// @brief Dense/Sparse scalar view type (rank-0 tensor)
/// @tparam T Element type
/// @par Usage:
/// @code
/// ScalarView<double> s;      // Dense scalar view
/// SpScalarView<double> ss;   // Sparse scalar view (COO)
/// @endcode
template <typename T>
using ScalarView = MArrayView<T, DShape<0>>;
template <typename T>
using SpScalarView = SpMArrayView<T, DShape<0>>;

/// @brief Generic dynamic-rank dense/sparse tensor view type
/// @tparam T Element type
/// @tparam Rank Number of dimensions
///
/// View types use LayoutStride (dense) or SparseLayoutStride (sparse COO)
/// to support arbitrary stride patterns, enabling zero-copy operations.
///
/// @par Usage:
/// @code
/// DMatrix<double> m(3, 4);
/// auto m_T = m.Transpose();  // Returns DTensorView<double, 2>
/// SpDMatrix<double> sm(3, 4);
/// SpDTensorView<double, 2> sv = /* sparse COO view */;
/// @endcode
template <typename T, int Rank>
using DTensorView = MArrayView<T, DShape<Rank>>;
template <typename T, int Rank>
using SpDTensorView = SpMArrayView<T, DShape<Rank>>;

/// @brief Dynamic dense/sparse vector view type
/// @tparam T Element type
///
/// @par Usage:
/// @code
/// DVector<double> v(100);
/// DVectorView<double> v_view = v.Transpose();  // Dense view
/// SpDVector<double> sv(100);
/// SpDVectorView<double> sv_view = /* sparse COO view */;
/// @endcode
template <typename T>
using DVectorView = DTensorView<T, 1>;
template <typename T>
using SpDVectorView = SpDTensorView<T, 1>;

/// @brief Dynamic dense/sparse matrix view type
/// @tparam T Element type
///
/// @par Usage:
/// @code
/// DMatrix<double> m(10, 20);
/// DMatrixView<double> m_T = m.Transpose();  // Dense 20x10 transposed view
/// SpDMatrix<double> sm(10, 20);
/// SpDMatrixView<double> sm_view = /* sparse COO view */;
/// @endcode
template <typename T>
using DMatrixView = DTensorView<T, 2>;
template <typename T>
using SpDMatrixView = SpDTensorView<T, 2>;

/// @brief Static-shape dense/sparse tensor view type with arbitrary extents
/// @tparam T Element type
/// @tparam Extents Extents of each dimension
///
/// @par Usage:
/// @code
/// SMatrix<double, 2, 3> m;
/// STensorView<double, 3, 2> m_T = m.Transpose();  // Dense transposed view
/// SpSMatrix<double, 2, 3> sm;
/// SpSTensorView<double, 3, 2> sm_view = /* sparse COO view */;
/// @endcode
template <typename T, int... Extents>
using STensorView = MArrayView<T, MShape<Extents...>>;
template <typename T, int... Extents>
using SpSTensorView = SpMArrayView<T, MShape<Extents...>>;

/// @brief Static-shape dense/sparse vector view type
/// @tparam T Element type
/// @tparam N Vector dimension
///
/// @par Usage:
/// @code
/// SVector<double, 3> v;
/// SVectorView<double, 3> v_view = /* dense view operation */;
/// SpSVector<double, 3> sv;
/// SpSVectorView<double, 3> sv_view = /* sparse COO view */;
/// @endcode
template <typename T, int N>
using SVectorView = STensorView<T, N>;
template <typename T, int N>
using SpSVectorView = SpSTensorView<T, N>;

/// @brief Static-shape dense/sparse matrix view type
/// @tparam T Element type
/// @tparam M Number of rows
/// @tparam N Number of columns
///
/// @par Usage:
/// @code
/// SMatrix<double, 2, 3> m;
/// SMatrixView<double, 3, 2> m_T = m.Transpose();  // Dense 3x2 transposed view
/// SpSMatrix<double, 2, 3> sm;
/// SpSMatrixView<double, 3, 2> sm_view = /* sparse COO view */;
/// @endcode
template <typename T, int M, int N>
using SMatrixView = STensorView<T, M, N>;
template <typename T, int M, int N>
using SpSMatrixView = SpSTensorView<T, M, N>;

// ============================================================================
// DenseMArray/SparseMArray type traits
// ============================================================================

/// @brief Helper variable template to check for scalar types
template <typename T>
struct IsScalar : std::false_type {};
template <typename T, typename Layout>
struct IsScalar<DenseMArray<T, DShape<0>, Layout>> : std::true_type {};
template <typename T, typename Layout>
struct IsScalar<SparseMArray<T, DShape<0>, Layout>> : std::true_type {};

/// @brief Helper type trait to check for vector types
template <typename T>
struct IsVector : std::false_type {};
template <typename T, int N, typename Layout>
struct IsVector<DenseMArray<T, MShape<N>, Layout>> : std::true_type {};
template <typename T, int N, typename Layout>
struct IsVector<SparseMArray<T, MShape<N>, Layout>> : std::true_type {};
template <typename T>
struct IsDVector : std::false_type {};
template <typename T, typename Layout>
struct IsDVector<DenseMArray<T, DShape<1>, Layout>> : std::true_type {};
template <typename T, typename Layout>
struct IsDVector<SparseMArray<T, DShape<1>, Layout>> : std::true_type {};
template <typename T>
struct IsSVector : std::false_type {};
template <typename T, int N, typename Layout>
struct IsSVector<DenseMArray<T, MShape<N>, Layout>> : std::true_type {};
template <typename T, int N, typename Layout>
struct IsSVector<SparseMArray<T, MShape<N>, Layout>> : std::true_type {};

/// @brief Helper type trait to check for matrix types
template <typename T>
struct IsMatrix : std::false_type {};
template <typename T, int M, int N, typename Layout>
struct IsMatrix<DenseMArray<T, MShape<M, N>, Layout>> : std::true_type {};
template <typename T, int M, int N, typename Layout>
struct IsMatrix<SparseMArray<T, MShape<M, N>, Layout>> : std::true_type {};
template <typename T>
struct IsDMatrix : std::false_type {};
template <typename T, typename Layout>
struct IsDMatrix<DenseMArray<T, DShape<2>, Layout>> : std::true_type {};
template <typename T, typename Layout>
struct IsDMatrix<SparseMArray<T, DShape<2>, Layout>> : std::true_type {};
template <typename T>
struct IsSMatrix : std::false_type {};
template <typename T, int M, int N, typename Layout>
struct IsSMatrix<DenseMArray<T, MShape<M, N>, Layout>> : std::true_type {};
template <typename T, int M, int N, typename Layout>
struct IsSMatrix<SparseMArray<T, MShape<M, N>, Layout>> : std::true_type {};

/// @brief Helper type trait to check for tensor types
template <typename T>
struct IsTensor : std::false_type {};
template <typename T, typename Shape, typename Layout>
struct IsTensor<DenseMArray<T, Shape, Layout>> : std::true_type {};
template <typename T, typename Shape, typename Layout>
struct IsTensor<SparseMArray<T, Shape, Layout>> : std::true_type {};

/// @brief Helper variable template to check for dense array types
template <typename T>
struct IsDenseMArray : std::false_type {};
template <typename T, typename Shape, typename Layout>
struct IsDenseMArray<DenseMArray<T, Shape, Layout>> : std::true_type {};
template <typename T>
struct IsSparseMArray : std::false_type {};
template <typename T, typename Shape, typename Layout>
struct IsSparseMArray<SparseMArray<T, Shape, Layout>> : std::true_type {};

// ============================================================================
// Expression declarations and type aliases
// ============================================================================
template <typename E>
class Expression;

/// @brief Check if a type is an expression
/// @tparam T Type to check
template <typename T>
struct IsExpression : std::false_type {};

template <typename E>
struct IsExpression<Expression<E>> : std::true_type {};

}  // namespace mdecpp

#endif  // MDECPP_TYPEDEFS_H_
