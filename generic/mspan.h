// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: generic/mspan.h
// Author: Yi Cai
// ============================================================================

#ifndef MDECPP_MSPAN_H_
#define MDECPP_MSPAN_H_

/// @file mspan.h
/// @brief Multi-dimensional array shape, layout policies, and span utilities
///
/// This module provides the fundamental building blocks for multi-dimensional
/// arrays with compile-time and runtime shape specifications. It includes:
///
/// @par Key Components:
/// - MShape: Multi-dimensional shape with static or dynamic extents
/// - Layout policies: LayoutLeft (column-major), LayoutRight (row-major),
///   LayoutStride (custom)
/// - MSpan: Non-owning view descriptor with shape and layout
///
/// @par Storage Layouts:
/// - LayoutLeft (column-major): First dimension varies fastest, compatible
///   with Fortran and MATLAB
///   Example for 2x3: memory order is (0,0), (1,0), (0,1), (1,1), (0,2), (1,2)
/// - LayoutRight (row-major): Last dimension varies fastest, compatible with C
///   and NumPy
///   Example for 2x3: memory order is (0,0), (0,1), (0,2), (1,0), (1,1), (1,2)
/// - LayoutStride: Arbitrary stride pattern for custom memory layouts
///
/// @par Shape Specification:
/// - Static extents: MShape<3, 4> for a fixed 3x4 array (compile-time)
/// - Dynamic extents: MShape<kDynamic, kDynamic> for runtime-sized arrays
/// - Mixed: MShape<3, kDynamic> for partially static shapes
///
/// @par Usage Examples:
/// @code
/// // Static shape (3x4 array)
/// using StaticShape = mdecpp::MShape<3, 4>;
/// mdecpp::MSpan<StaticShape> span;
/// index_t offset = span.GetOffset(1, 2);  // Compute linear offset
///
/// // Dynamic shape (runtime-sized)
/// using DynamicShape = mdecpp::MShape<mdecpp::kDynamic, mdecpp::kDynamic>;
/// mdecpp::MSpan<DynamicShape> dyn_span(3, 4);  // 3x4 array at runtime
///
/// // Row-major layout
/// using RowMajorShape = mdecpp::MShape<3, 4>;
/// mdecpp::MSpan<RowMajorShape, mdecpp::LayoutRight> row_span;
/// @endcode
///
/// @see MArray for owning multi-dimensional arrays built on MSpan
/// @see MIndex for multi-dimensional index utilities

#include <cstddef>
#include <type_traits>
#include <initializer_list>

#include "config/config.h"
#include "generic/globals.h"
#include "generic/error.h"

namespace mdecpp {

namespace details {
static constexpr int kMaxNDims = 9;  // Maximum number of dimensions
}

/// @brief Multi-dimensional shape with static or dynamic extents
///
/// MShape<Extents...> represents the shape of a multi-dimensional array.
/// Each extent can be:
/// - A positive integer for static (compile-time) size
/// - kDynamic for dynamic (runtime) size
///
/// @tparam Extents Extent for each dimension (static or kDynamic)
///
/// @par Static vs Dynamic:
/// - Static extents are known at compile time and stored in the type
/// - Dynamic extents are specified at runtime via constructor
/// - Mixed static/dynamic shapes are supported (e.g., MShape<3, kDynamic>)
///
/// @par Memory Storage:
/// Only dynamic extents consume storage. Static extents are pure compile-time
/// information.
///
/// @par Usage Examples:
/// @code
/// // Fully static shape (3x4)
/// mdecpp::MShape<3, 4> static_shape;
/// static_shape.GetExtent(0);  // Returns 3
/// static_shape.GetExtent(1);  // Returns 4
///
/// // Fully dynamic shape
/// mdecpp::MShape<mdecpp::kDynamic, mdecpp::kDynamic> dyn_shape(3, 4);
/// dyn_shape.GetExtent(0);  // Returns 3
///
/// // Mixed shape (static first dimension, dynamic second)
/// mdecpp::MShape<3, mdecpp::kDynamic> mixed_shape(4);
/// mixed_shape.GetExtent(0);  // Returns 3 (static)
/// mixed_shape.GetExtent(1);  // Returns 4 (dynamic)
/// @endcode
template <int... Extents>
class MShape {
 public:
  /// @brief Get the rank (number of dimensions)
  /// @return Number of dimensions
  static constexpr int GetRank() { return sizeof...(Extents); }

  /// @brief Get the number of dynamic extents
  /// @return Count of kDynamic extents
  static constexpr int GetDynamicRank() {
    return ((Extents == kDynamic ? 1 : 0) + ...);
  }

  /// @brief Check if shape has any dynamic extents
  /// @return True if at least one extent is dynamic
  static constexpr bool IsDynamic() { return GetDynamicRank() > 0; }

  /// @brief Check if shape has only static extents
  /// @return True if all extents are static
  static constexpr bool IsStatic() { return !IsDynamic(); }

  /// @brief Get effective number of dimensions for array sizing
  /// @return GetRank() if rank > 0, else 1 (for rank-0 arrays)
  static constexpr int GetNDims() { return GetRank() > 0 ? GetRank() : 1; }

  /// @brief Get effective number of stored extents
  /// @return GetDynamicRank() if > 0, else 1 (for fully static shapes)
  static constexpr int GetNExtents() {
    return GetDynamicRank() > 0 ? GetDynamicRank() : 1;
  }

  /// @brief Default constructor for static shapes
  /// @note Only valid when all extents are static
  constexpr MShape() = default;

  /// @brief Constructor for dynamic extents
  /// @param extents Runtime values for each dynamic extent
  /// @note Number of arguments must equal GetDynamicRank()
  template <typename... Es>
  constexpr explicit MShape(Es... extents) {
    MDECPP_STATIC_ASSERT(sizeof...(Es) == GetDynamicRank(),
                         "number of dynamic extents must match");
    InitExtents(0, extents...);
  }

  /// @brief Get extent in dimension dim
  /// @param dim Dimension index (0 to GetRank()-1)
  /// @return Extent in dimension dim
  constexpr int GetExtent(int dim) const {
    MDECPP_ASSERT(dim < GetRank(), "extent index out of bounds");
    constexpr int static_extents[GetRank()] = {Extents...};
    int dynamic_idx = 0;
    for (int j = 0; j < GetRank(); ++j) {
      if (j == dim) {
        return (static_extents[j] == kDynamic) ? extents_[dynamic_idx]
                                               : static_extents[j];
      }
      if (static_extents[j] == kDynamic) {
        dynamic_idx++;
      }
    }
    return 0;
  }

  /// @brief Array-style access to extent
  /// @param dim Dimension index
  /// @return Extent in dimension dim
  constexpr int operator[](int dim) const { return GetExtent(dim); }

  /// @brief Get total size (product of all extents)
  /// @return Total number of elements in the shape
  constexpr int GetSize() const {
    int result = 1;
    for (int i = 0; i < GetRank(); ++i) {
      result *= GetExtent(i);
    }
    return result;
  }

 private:
  /// Storage for dynamic extents only
  int extents_[GetNExtents()];

  /// @brief Helper: Initialize single dynamic extent
  template <typename Extent>
  constexpr void InitExtents(int dim, Extent extent) {
    if constexpr (GetDynamicRank() > 0) {
      extents_[dim] = static_cast<int>(extent);
    }
  }

  /// @brief Helper: Initialize multiple dynamic extents recursively
  template <typename First, typename... Rest>
  constexpr void InitExtents(int dim, First first, Rest... rest) {
    if constexpr (GetDynamicRank() > 0) {
      extents_[dim] = static_cast<int>(first);
      InitExtents(dim + 1, rest...);
    }
  }
};

/// @brief Column-major (Fortran-style) layout policy
///
/// LayoutLeft stores multi-dimensional arrays in column-major order where the
/// first dimension varies fastest in memory. This is compatible with Fortran,
/// MATLAB, and column-major BLAS/LAPACK routines.
///
/// @par Memory Layout:
/// For a 2x3 array, elements are stored as:
/// (0,0), (1,0), (0,1), (1,1), (0,2), (1,2)
///
/// @par Stride Pattern:
/// - stride[0] = 1 (first dimension varies fastest)
/// - stride[i] = stride[i-1] * extent[i-1]
///
/// @par Usage Example:
/// @code
/// using Shape = mdecpp::MShape<3, 4>;
/// mdecpp::MSpan<Shape, mdecpp::LayoutLeft> span;
/// // Element (i, j) is at offset: i + j*3
/// @endcode
struct LayoutLeft {
  /// @brief Mapping from multi-dimensional indices to linear offset
  ///
  /// Map implements the column-major index mapping function.
  /// It stores the shape and precomputed strides for efficient access.
  template <typename Shape>
  class Map {
   public:
    /// @brief Default constructor (for static shapes)
    constexpr Map() = default;

    /// @brief Construct from shape and compute strides
    /// @param shape Multi-dimensional shape
    constexpr explicit Map(const Shape& shape) : shape_(shape) {
      ComputeStrides();
    }

    /// @brief Get the shape
    /// @return Reference to shape object
    constexpr const Shape& GetShape() const { return shape_; }

    /// @brief Compute linear offset from multi-dimensional indices
    /// @param indices Multi-dimensional indices (one per dimension)
    /// @return Linear offset in memory
    template <typename... Indices>
    constexpr int operator()(Indices... indices) const {
      MDECPP_STATIC_ASSERT(sizeof...(indices) == Shape::GetRank(),
                           "index count mismatch");
      return ComputeOffset(0, indices...);
    }

    /// @brief Get stride in dimension dim
    /// @param dim Dimension index
    /// @return Stride value
    constexpr int GetStride(int dim) const {
      MDECPP_ASSERT(dim < Shape::GetRank(), "stride index out of bounds");
      return strides_[dim];
    }

    /// @brief Get required memory size
    /// @return Total number of elements
    constexpr int GetRequiredSize() const { return shape_.GetSize(); }

   private:
    Shape shape_;
    int strides_[Shape::GetNDims()];

    /// @brief Compute column-major strides from shape
    constexpr void ComputeStrides() {
      if constexpr (Shape::GetRank() > 0) {
        strides_[0] = 1;
        for (int i = 1; i < Shape::GetRank(); ++i) {
          strides_[i] = strides_[i - 1] * shape_.GetExtent(i - 1);
        }
      }
    }

    /// @brief Helper: Compute offset for single index
    template <typename Idx>
    constexpr int ComputeOffset(int dim, Idx idx) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim];
    }

    /// @brief Helper: Compute offset recursively for multiple indices
    template <typename Idx, typename... Rest>
    constexpr int ComputeOffset(int dim, Idx idx, Rest... rest) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim] +
             ComputeOffset(dim + 1, rest...);
    }
  };
};

/// @brief Row-major (C-style) layout policy
///
/// LayoutRight stores multi-dimensional arrays in row-major order where the
/// last dimension varies fastest in memory. This is compatible with C, C++,
/// NumPy, and row-major conventions.
///
/// @par Memory Layout:
/// For a 2x3 array, elements are stored as:
/// (0,0), (0,1), (0,2), (1,0), (1,1), (1,2)
///
/// @par Stride Pattern:
/// - stride[rank-1] = 1 (last dimension varies fastest)
/// - stride[i] = stride[i+1] * extent[i+1]
///
/// @par Usage Example:
/// @code
/// using Shape = mdecpp::MShape<3, 4>;
/// mdecpp::MSpan<Shape, mdecpp::LayoutRight> span;
/// // Element (i, j) is at offset: i*4 + j
/// @endcode
struct LayoutRight {
  /// @brief Mapping from multi-dimensional indices to linear offset
  ///
  /// Map implements the row-major index mapping function.
  /// It stores the shape and precomputed strides for efficient access.
  template <typename Shape>
  class Map {
   public:
    /// @brief Default constructor (for static shapes)
    constexpr Map() = default;

    /// @brief Construct from shape and compute strides
    /// @param shape Multi-dimensional shape
    constexpr explicit Map(const Shape& shape) : shape_(shape) {
      ComputeStrides();
    }

    /// @brief Get the shape
    /// @return Reference to shape object
    constexpr const Shape& GetShape() const { return shape_; }

    /// @brief Compute linear offset from multi-dimensional indices
    /// @param indices Multi-dimensional indices (one per dimension)
    /// @return Linear offset in memory
    template <typename... Indices>
    constexpr int operator()(Indices... indices) const {
      MDECPP_STATIC_ASSERT(sizeof...(indices) == Shape::GetRank(),
                           "index count mismatch");
      return ComputeOffset(0, indices...);
    }

    /// @brief Get stride in dimension dim
    /// @param dim Dimension index
    /// @return Stride value
    constexpr int GetStride(int dim) const {
      MDECPP_ASSERT(dim < Shape::GetRank(), "stride index out of bounds");
      return strides_[dim];
    }

    /// @brief Get required memory size
    /// @return Total number of elements
    constexpr int GetRequiredSize() const { return shape_.GetSize(); }

   private:
    Shape shape_;
    int strides_[Shape::GetNDims()];

    /// @brief Compute row-major strides from shape
    constexpr void ComputeStrides() {
      if constexpr (Shape::GetRank() > 0) {
        const int rank = Shape::GetRank();
        strides_[rank - 1] = 1;
        for (int i = rank - 1; i > 0; --i) {
          strides_[i - 1] = strides_[i] * shape_.GetExtent(i);
        }
      }
    }

    /// @brief Helper: Compute offset for single index
    template <typename Idx>
    constexpr int ComputeOffset(int dim, Idx idx) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim];
    }

    /// @brief Helper: Compute offset recursively for multiple indices
    template <typename Idx, typename... Rest>
    constexpr int ComputeOffset(int dim, Idx idx, Rest... rest) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim] +
             ComputeOffset(dim + 1, rest...);
    }
  };
};

/// @brief Custom stride layout policy
///
/// LayoutStride allows arbitrary stride patterns for non-contiguous or
/// specially-ordered memory layouts. Strides are specified by the user at
/// construction time.
///
/// @par Memory Layout:
/// Memory order depends on user-specified strides. Common uses include:
/// - Subarray views (viewing a subregion of a larger array)
/// - Transposed views (swapping dimensions without copying)
/// - Padded arrays (strides larger than extents)
///
/// @par Required Size:
/// Unlike contiguous layouts, required size is computed as:
/// max_offset + 1, where max_offset = sum((extent[i]-1) * stride[i])
///
/// @par Usage Example:
/// @code
/// using Shape = mdecpp::MShape<2, 3>;
/// mdecpp::VectorNr<index_t> custom_strides = {4, 1};  // Transposed strides
/// typename mdecpp::LayoutStride::Map<Shape> map(Shape{}, custom_strides);
/// // Element (i, j) is at offset: i*4 + j*1
/// @endcode
struct LayoutStride {
  /// @brief Mapping from multi-dimensional indices to linear offset
  ///
  /// Map implements custom stride-based index mapping.
  /// Strides must be provided by the user at construction.
  template <typename Shape>
  class Map {
   public:
    /// @brief Default constructor
    constexpr Map() = default;

    /// @brief Construct from shape and user-provided strides
    /// @param shape Multi-dimensional shape
    /// @param strides User-specified stride for each dimension
    template <typename Strides>
    constexpr Map(const Shape& shape, const Strides& strides) : shape_(shape) {
      MDECPP_ASSERT(strides.GetSize() == Shape::GetRank(),
                    "strides size must match rank");
      for (int i = 0; i < Shape::GetRank(); ++i) {
        strides_[i] = strides[i];
      }
    }

    /// @brief Get the shape
    /// @return Reference to shape object
    constexpr const Shape& GetShape() const { return shape_; }

    /// @brief Compute linear offset from multi-dimensional indices
    /// @param indices Multi-dimensional indices (one per dimension)
    /// @return Linear offset in memory
    template <typename... Indices>
    constexpr int operator()(Indices... indices) const {
      MDECPP_STATIC_ASSERT(sizeof...(indices) == Shape::GetRank(),
                           "index count mismatch");
      return ComputeOffset(0, indices...);
    }

    /// @brief Get stride in dimension dim
    /// @param dim Dimension index
    /// @return Stride value
    constexpr int GetStride(int dim) const {
      MDECPP_ASSERT(dim < Shape::GetRank(), "stride index out of bounds");
      return strides_[dim];
    }

    /// @brief Get required memory size for non-contiguous layout
    /// @return Minimum memory size needed (max_offset + 1)
    constexpr int GetRequiredSize() const {
      int max_offset = 0;
      for (int i = 0; i < Shape::GetRank(); ++i) {
        if (shape_.GetExtent(i) > 1) {
          max_offset += (shape_.GetExtent(i) - 1) * strides_[i];
        }
      }
      return max_offset + 1;
    }

   private:
    Shape shape_;
    int strides_[Shape::GetNDims()];

    /// @brief Helper: Compute offset for single index
    template <typename Idx>
    constexpr int ComputeOffset(int dim, Idx idx) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim];
    }

    /// @brief Helper: Compute offset recursively for multiple indices
    template <typename Idx, typename... Rest>
    constexpr int ComputeOffset(int dim, Idx idx, Rest... rest) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim] +
             ComputeOffset(dim + 1, rest...);
    }
  };
};

/// @brief Non-owning multi-dimensional array span
///
/// MSpan<Shape, Layout> is a lightweight descriptor for multi-dimensional
/// array access patterns. It stores shape and layout information but does NOT
/// own any data. Think of it as std::span extended to multiple dimensions.
///
/// @tparam Shape Multi-dimensional shape type (e.g., MShape<3, 4>)
/// @tparam Layout Memory layout policy (default: LayoutLeft)
///
/// @par Non-Owning Nature:
/// MSpan only stores shape and stride information. To create an owning
/// container, use MArray which combines MSpan with Memory<T>.
///
/// @par Primary Use Cases:
/// - Describing multi-dimensional indexing for MArray
/// - Computing offsets for multi-dimensional access
/// - Sharing shape/layout information without data
///
/// @par Usage Example:
/// @code
/// // Create a span for a 3x4 column-major array
/// using Shape = mdecpp::MShape<3, 4>;
/// mdecpp::MSpan<Shape> span;
///
/// // Get offset for element (1, 2)
/// index_t offset = span.GetOffset(1, 2);  // Returns 7 (1 + 2*3)
///
/// // Query shape and layout
/// index_t extent0 = span.GetExtent(0);  // 3
/// index_t stride1 = span.GetStride(1);  // 3
/// @endcode
///
/// @see MArray for owning multi-dimensional arrays
/// @see MShape for shape specification
template <typename Shape, typename Layout = LayoutLeft>
class MSpan {
 public:
  using Map = typename Layout::template Map<Shape>;

  /// @brief Get the rank (number of dimensions)
  /// @return Number of dimensions
  static constexpr int GetRank() { return Shape::GetRank(); }

  /// @brief Default constructor
  constexpr MSpan() = default;

  /// @brief Construct from a layout map
  /// @param map Pre-configured layout map
  constexpr explicit MSpan(const Map& map) : map_(map) {}

  /// @brief Construct from a shape
  /// @param shape Multi-dimensional shape
  constexpr explicit MSpan(const Shape& shape) : map_(shape) {}

  /// @brief Construct from variadic extents (for dynamic shapes)
  /// @param extents Runtime extent for each dynamic dimension
  template <typename... Extents>
  constexpr explicit MSpan(Extents... extents) : map_(Shape(extents...)) {}

  /// @brief Get the shape
  /// @return Reference to shape object
  constexpr const Shape& GetShape() const { return map_.GetShape(); }

  /// @brief Get the layout map
  /// @return Reference to map object
  constexpr const Map& GetMap() const { return map_; }

  /// @brief Get extent in dimension dim
  /// @param dim Dimension index
  /// @return Extent in dimension dim
  constexpr int GetExtent(int dim) const {
    return GetShape().GetExtent(dim);
  }

  /// @brief Get total size (product of all extents)
  /// @return Total number of elements
  constexpr int GetSize() const { return GetShape().GetSize(); }

  /// @brief Compute linear offset from multi-dimensional indices
  /// @param indices Multi-dimensional indices (one per dimension)
  /// @return Linear offset in memory
  template <typename... Indices>
  constexpr int GetOffset(Indices... indices) const {
    return map_(indices...);
  }

  /// @brief Get stride in dimension dim
  /// @param dim Dimension index
  /// @return Stride in dimension dim
  constexpr int GetStride(int dim) const { return map_.GetStride(dim); }

  /// @brief Get required memory size
  /// @return Minimum memory size for this layout
  constexpr int GetRequiredSize() const { return map_.GetRequiredSize(); }

 private:
  Map map_;  ///< Layout map storing shape and strides
};

// ============================================================================
// Default Layout Type Alias
// ============================================================================

/// @brief Default layout policy based on configuration
///
/// DefaultLayout is an alias to either LayoutLeft (column-major) or
/// LayoutRight (row-major) based on the MDECPP_USE_ROW_MAJOR compile-time flag.
///
/// @par Configuration:
/// - If MDECPP_USE_ROW_MAJOR is defined: DefaultLayout = LayoutRight (C-style)
/// - Otherwise: DefaultLayout = LayoutLeft (Fortran-style, default)
///
/// @par Usage:
/// @code
/// // Use default layout (determined by configuration)
/// mdecpp::MArray<double, mdecpp::MShape<3, 4>> mat;  // Uses DefaultLayout
/// @endcode
#ifdef MDECPP_USE_ROW_MAJOR
using DefaultLayout = LayoutRight;
#else
using DefaultLayout = LayoutLeft;
#endif

namespace details {
template <typename Seq>
struct DShapeAlias;

template <int... Extents>
struct DShapeAlias<std::integer_sequence<int, Extents...>> {
  using Type = MShape<Extents...>;
};

template <typename Seq>
struct DSpanAlias;

template <int... Extents>
struct DSpanAlias<std::integer_sequence<int, Extents...>> {
  using Type = MSpan<MShape<Extents...>>;
};

// ============================================================================
// Compile-time Shape Manipulation Utilities
// ============================================================================

/// @brief Extract Nth element from parameter pack at compile time
template <size_t N, int First, int... Rest>
struct NthExtent {
  static constexpr int value = NthExtent<N - 1, Rest...>::value;
};

template <int First, int... Rest>
struct NthExtent<0, First, Rest...> {
  static constexpr int value = First;
};

/// @brief Reverse shape extents at compile time
/// Example: ReverseShape<MShape<2,3,4>> = MShape<4,3,2>
template <typename S, typename Indices>
struct ReverseShapeImpl;

template <int... Extents, size_t... Is>
struct ReverseShapeImpl<MShape<Extents...>, std::index_sequence<Is...>> {
  using Type = MShape<NthExtent<sizeof...(Extents) - 1 - Is, Extents...>::value...>;
};

/// @brief Permute shape extents at compile time using a permutation sequence
/// Example: PermuteShape<MShape<2,3,4>, 2, 0, 1> = MShape<4,2,3>
template <typename S, typename Indices>
struct PermuteShapeWithIndices;

template <int... Extents, size_t... Perm>
struct PermuteShapeWithIndices<MShape<Extents...>, std::index_sequence<Perm...>> {
  using Type = MShape<NthExtent<Perm, Extents...>::value...>;
};

}  // namespace details

template <int Rank>
using DShape = typename details::DShapeAlias<RepeatDynamic<Rank>>::Type;

template <int Rank>
using DSpan = typename details::DSpanAlias<RepeatDynamic<Rank>>::Type;

// ============================================================================
// Compile-time Shape Manipulation
// ============================================================================

/// @brief Reverse shape dimensions at compile time
/// @tparam S Source shape type (e.g., MShape<2,3,4>)
/// @return Reversed shape type (e.g., MShape<4,3,2>)
///
/// Example:
/// @code
/// using OriginalShape = MShape<2, 3, 4>;
/// using TransposedShape = ReverseShape<OriginalShape>;  // MShape<4,3,2>
/// @endcode
template <typename S>
using ReverseShape = typename details::ReverseShapeImpl<
    S, std::make_index_sequence<S::GetRank()>>::Type;

/// @brief Permute shape dimensions at compile time
/// @tparam S Source shape type (e.g., MShape<2,3,4>)
/// @tparam Perm Permutation indices (e.g., 2,0,1)
/// @return Permuted shape type (e.g., MShape<4,2,3>)
///
/// Example:
/// @code
/// using OriginalShape = MShape<2, 3, 4>;
/// using PermutedShape = PermuteShape<OriginalShape, 2, 0, 1>;  // MShape<4,2,3>
/// @endcode
template <typename S, size_t... Perm>
using PermuteShape = typename details::PermuteShapeWithIndices<
    S, std::index_sequence<Perm...>>::Type;

}  // namespace mdecpp

#endif  // MDECPP_MSPAN_H_
