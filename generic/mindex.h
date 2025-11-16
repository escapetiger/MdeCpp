// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/mindex.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MINDEX_H_
#define MDECPP_MINDEX_H_

/// @file mindex.h
/// @brief Unified multi-dimensional indexing, shape, and layout system
///
/// This module provides the complete foundation for multi-dimensional array
/// indexing with compile-time and runtime shape specifications, flexible
/// memory layouts, and efficient iteration.
///
/// @par Architecture:
/// 1. MShape: Compile-time shape manipulation and dynamic extent storage
/// 2. Layout Hierarchy: Shape + stride storage with bidirectional index mapping
///    - MapBase: CRTP base class with common functionality
///    - LayoutLeft: Column-major (Fortran-style) layout
///    - LayoutRight: Row-major (C-style) layout
///    - LayoutStride: Custom stride layout
/// 3. MIndex: Data class storing linear and multi-dimensional indices
/// 4. MIterator: Iterator using Layout::Map and MIndex
///
/// @par Key Features:
/// - Bidirectional index mapping: multi ↔ linear
/// - Layout-aware iteration with canonical column-major order
/// - Compile-time or runtime dimensionality
/// - Static or dynamic extents
/// - Zero-overhead abstractions (fully constexpr)
/// - CUDA support via MDECPP_HOST_DEVICE
///
/// @par Usage Examples:
/// @code
/// // Create a layout map
/// mdecpp::MShape<3, 4> shape;
/// mdecpp::LayoutLeft::Map<mdecpp::MShape<3, 4>> map(shape);
///
/// // Multi → linear mapping
/// int offset = map(1, 2);  // Returns 7
///
/// // Linear → multi mapping
/// int multi_idx[2];
/// map.LinearToMulti(7, multi_idx);  // Sets multi_idx to {1, 2}
///
/// // Create index and iterator
/// mdecpp::MIndex<mdecpp::MShape<3, 4>> idx(map);
/// mdecpp::MIterator<mdecpp::MShape<3, 4>> iter(map);
/// @endcode

#include <cstddef>
#include <type_traits>
#include <initializer_list>
#include <utility>

#include "config/config.h"
#include "generic/globals.h"
#include "generic/error.h"

namespace mdecpp {

// ============================================================================
// Section 1: MShape - Shape Specification
// ============================================================================

/// @brief Multi-dimensional shape with static or dynamic extents
///
/// MShape<Extents...> represents the shape of a multi-dimensional array.
/// Each extent can be:
/// - A positive integer for static (compile-time) size
/// - kDynamicExtent for dynamic (runtime) size
///
/// @tparam Extents Extent for each dimension (static or kDynamicExtent)
///
/// @par Storage:
/// Only dynamic extents consume storage. Static extents are pure compile-time
/// information.
///
/// @par Usage Examples:
/// @code
/// // Fully static shape (3x4)
/// mdecpp::MShape<3, 4> static_shape;
///
/// // Fully dynamic shape
/// mdecpp::MShape<kDynamicExtent, kDynamicExtent> dyn_shape(3, 4);
///
/// // Mixed shape (static first dimension, dynamic second)
/// mdecpp::MShape<3, kDynamicExtent> mixed_shape(4);
/// @endcode
template <int... Extents>
class MShape {
 public:
  /// @brief Get the rank (number of dimensions)
  static constexpr int GetRank() { return sizeof...(Extents); }

  /// @brief Get the number of dynamic extents
  static constexpr int GetDynamicRank() {
    return ((Extents == kDynamicExtent ? 1 : 0) + ...);
  }

  /// @brief Check if shape has any dynamic extents
  static constexpr bool IsDynamic() { return GetDynamicRank() == GetRank(); }

  /// @brief Check if shape has only static extents
  static constexpr bool IsStatic() { return GetDynamicRank() == 0; }

  /// @brief Get effective number of dimensions for array sizing
  static constexpr int GetNDims() { return GetRank() > 0 ? GetRank() : 1; }

  /// @brief Get effective number of stored extents
  static constexpr int GetNumDynamicExtents() {
    return GetDynamicRank() > 0 ? GetDynamicRank() : 1;
  }

  /// @brief Default constructor
  constexpr MShape() {
    // Zero-initialize dynamic extents
    if constexpr (GetDynamicRank() > 0) {
      for (int i = 0; i < GetDynamicRank(); ++i) {
        extents_[i] = 0;
      }
    }
  }

  /// @brief Constructor for dynamic extents (variadic)
  /// @param extents Runtime values for each dynamic extent
  template <typename... DExtents,
            typename = std::enable_if_t<
                std::conjunction_v<std::is_integral<DExtents>...> &&
                (sizeof...(DExtents) == GetDynamicRank())>>
  constexpr explicit MShape(DExtents... extents) {
    MDECPP_STATIC_ASSERT(GetDynamicRank() > 0,
                         "MShape must have dynamic extents.");
    if constexpr (GetDynamicRank() > 0) {
      InitExtents(0, extents...);
    }
  }

  /// @brief Constructor for dynamic extents (runtime array)
  /// @param extents Pointer to array of extent values
  constexpr explicit MShape(const int* extents) {
    MDECPP_STATIC_ASSERT(GetDynamicRank() > 0,
                         "MShape must have dynamic extents.");
    if constexpr (GetDynamicRank() > 0) {
      for (int i = 0; i < GetDynamicRank(); ++i) {
        extents_[i] = extents[i];
      }
    }
  }

  /// @brief Constructor for dynamic extents (initializer list)
  /// @param extents Initializer list of extent values
  constexpr MShape(std::initializer_list<int> extents) {
    MDECPP_STATIC_ASSERT(GetDynamicRank() > 0,
                         "MShape must have dynamic extents.");
    if constexpr (GetDynamicRank() > 0) {
      int i = 0;
      for (int val : extents) {
        extents_[i++] = val;
        if (i >= GetDynamicRank()) break;
      }
    }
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
        return (static_extents[j] == kDynamicExtent) ? extents_[dynamic_idx]
                                                     : static_extents[j];
      }
      if (static_extents[j] == kDynamicExtent) {
        dynamic_idx++;
      }
    }
    return 0;
  }

  /// @brief Get shape as an array of extents
  constexpr int* GetExtents() { return extents_; }
  constexpr const int* GetExtents() const { return extents_; }

  /// @brief Array-style access to extent
  constexpr int operator[](int dim) const { return GetExtent(dim); }

  /// @brief Get total size (product of all extents)
  constexpr int GetSize() const {
    int result = 1;
    for (int i = 0; i < GetRank(); ++i) {
      result *= GetExtent(i);
    }
    return result;
  }

 private:
  /// Storage for dynamic extents only
  int extents_[GetNumDynamicExtents()];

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

// ============================================================================
// Section 2: Layout Hierarchy - Shape + Stride + Mapping
// ============================================================================

// Forward declarations
struct LayoutLeft;
struct LayoutRight;
struct LayoutStride;

/// @brief Base class for all layout mapping policies (CRTP)
///
/// MapBase provides common functionality for all Layout::Map classes:
/// - Shape and stride storage
/// - Multi → linear mapping
/// - Linear → multi mapping (delegated to derived)
/// - Common query methods
///
/// @tparam Derived The derived Map class (LayoutLeft::Map, LayoutRight::Map,
/// etc.)
/// @tparam Shape The shape type
template <typename Shape, typename Derived>
class MapBase {
 public:
  static constexpr int GetRank() { return Shape::GetRank(); }
  static constexpr int GetNDims() { return Shape::GetNDims(); }

  // ========== Shape Accessors ==========

  /// @brief Get the shape object
  constexpr const Shape& GetShape() const { return shape_; }

  /// @brief Get extent in dimension dim
  constexpr int GetExtent(int dim) const {
    MDECPP_ASSERT(dim < GetRank(), "Dimension index out of bounds");
    return shape_.GetExtent(dim);
  }

  /// @brief Get total size (product of all extents)
  constexpr int GetSize() const { return shape_.GetSize(); }

  // ========== Stride Accessors ==========

  /// @brief Get stride in dimension dim
  constexpr int GetStride(int dim) const {
    MDECPP_ASSERT(dim < GetRank(), "Dimension index out of bounds");
    return strides_[dim];
  }

  /// @brief Get all strides as array
  constexpr const int* GetStrides() const { return strides_; }

  // ========== Multi → Linear Mapping ==========

  /// @brief Compute linear offset from multi-dimensional indices
  template <typename... Indices>
  constexpr int operator()(Indices... indices) const {
    MDECPP_STATIC_ASSERT(sizeof...(indices) == GetRank(),
                         "Index count mismatch");
    return ComputeOffsetImpl(0, indices...);
  }

  /// @brief Compute linear offset from index array
  constexpr int MultiToLinear(const int* indices) const {
    return MultiToLinearImpl(std::make_index_sequence<GetRank()>{}, indices);
  }

  // ========== Linear → Multi Mapping (delegated to derived) ==========

  /// @brief Convert linear index to multi-dimensional indices
  /// @param linear Linear index in iteration order
  /// @param multi_idx Output array for multi-dimensional indices
  constexpr void LinearToMulti(int linear, int* multi_idx) const {
    MDECPP_ASSERT(linear >= 0 && linear <= GetSize(),
                  "Linear index out of bounds");
    if (linear < GetSize()) {
      static_cast<const Derived*>(this)->LinearToMultiImpl(linear, multi_idx);
    }
  }

  // ========== Required Size (delegated to derived) ==========

  /// @brief Get required memory size for this layout
  constexpr int GetRequiredSize() const {
    return static_cast<const Derived*>(this)->GetRequiredSizeImpl();
  }

  // ========== Layout Properties (delegated to derived) ==========

  /// @brief Check if layout represents contiguous memory
  constexpr bool IsContiguous() const {
    return static_cast<const Derived*>(this)->IsContiguousImpl();
  }

 protected:
  Shape shape_;              ///< Multi-dimensional shape
  int strides_[GetNDims()];  ///< Stride for each dimension

  // Allow derived classes to construct
  constexpr MapBase() = default;
  constexpr explicit MapBase(const Shape& shape) : shape_(shape) {}

 private:
  // Helper: Compute offset for single index
  template <typename Idx>
  constexpr int ComputeOffsetImpl(int dim, Idx idx) const {
    MDECPP_ASSERT(
        static_cast<int>(idx) >= 0 && static_cast<int>(idx) < GetExtent(dim),
        "Index out of bounds");
    return static_cast<int>(idx) * strides_[dim];
  }

  // Helper: Compute offset recursively for multiple indices
  template <typename First, typename... Rest>
  constexpr int ComputeOffsetImpl(int dim, First first, Rest... rest) const {
    MDECPP_ASSERT(static_cast<int>(first) >= 0 &&
                      static_cast<int>(first) < GetExtent(dim),
                  "Index out of bounds");
    return static_cast<int>(first) * strides_[dim] +
           ComputeOffsetImpl(dim + 1, rest...);
  }

  // Helper: Compute offset from array using fold expression
  template <std::size_t... Is>
  constexpr int MultiToLinearImpl(std::index_sequence<Is...>,
                                  const int* indices) const {
    return ((indices[Is] * strides_[Is]) + ...);
  }
};

/// @brief Column-major (Fortran-style) layout policy
///
/// LayoutLeft stores multi-dimensional arrays in column-major order where the
/// first dimension varies fastest in memory.
///
/// @par Memory Layout:
/// For a 2x3 array: (0,0), (1,0), (0,1), (1,1), (0,2), (1,2)
///
/// @par Stride Pattern:
/// - stride[0] = 1
/// - stride[i] = stride[i-1] * extent[i-1]
struct LayoutLeft {
  template <typename Shape>
  class Map : public MapBase<Shape, Map<Shape>> {
   private:
    using Base = MapBase<Shape, Map<Shape>>;
    friend Base;

   public:
    /// @brief Default constructor
    constexpr Map() : Base() { ComputeStrides(); }

    /// @brief Construct from shape
    constexpr explicit Map(const Shape& shape) : Base(shape) {
      ComputeStrides();
    }

    /// @brief Construct from shape and strides (ignores strides, computes own)
    constexpr Map(const Shape& shape, const int* strides) : Base(shape) {
      ComputeStrides();  // Ignore user strides for LayoutLeft
    }

   private:
    using Base::shape_;
    using Base::strides_;

    /// @brief Compute column-major strides
    constexpr void ComputeStrides() {
      if constexpr (Base::GetRank() > 0) {
        strides_[0] = 1;
        for (int i = 1; i < Base::GetRank(); ++i) {
          strides_[i] = strides_[i - 1] * shape_.GetExtent(i - 1);
        }
      }
    }

    /// @brief Convert linear index to multi-dimensional (column-major)
    constexpr void LinearToMultiImpl(int linear, int* multi_idx) const {
      int tmp = linear;
      for (int i = 0; i < Base::GetRank(); ++i) {
        multi_idx[i] = tmp % shape_.GetExtent(i);
        tmp /= shape_.GetExtent(i);
      }
    }

    /// @brief Get required memory size (contiguous)
    constexpr int GetRequiredSizeImpl() const { return shape_.GetSize(); }

    /// @brief Check if contiguous (always true for LayoutLeft)
    constexpr bool IsContiguousImpl() const { return true; }
  };
};

/// @brief Row-major (C-style) layout policy
///
/// LayoutRight stores multi-dimensional arrays in row-major order where the
/// last dimension varies fastest in memory.
///
/// @par Memory Layout:
/// For a 2x3 array: (0,0), (0,1), (0,2), (1,0), (1,1), (1,2)
///
/// @par Stride Pattern:
/// - stride[rank-1] = 1
/// - stride[i] = stride[i+1] * extent[i+1]
struct LayoutRight {
  template <typename Shape>
  class Map : public MapBase<Shape, Map<Shape>> {
   private:
    using Base = MapBase<Shape, Map<Shape>>;
    friend Base;

   public:
    constexpr Map() : Base() { ComputeStrides(); }

    constexpr explicit Map(const Shape& shape) : Base(shape) {
      ComputeStrides();
    }

    constexpr Map(const Shape& shape, const int* strides) : Base(shape) {
      ComputeStrides();  // Ignore user strides for LayoutRight
    }

   private:
    using Base::shape_;
    using Base::strides_;

    /// @brief Compute row-major strides
    constexpr void ComputeStrides() {
      if constexpr (Base::GetRank() > 0) {
        const int rank = Base::GetRank();
        strides_[rank - 1] = 1;
        for (int i = rank - 2; i >= 0; --i) {
          strides_[i] = strides_[i + 1] * shape_.GetExtent(i + 1);
        }
      }
    }

    /// @brief Convert linear index to multi-dimensional (row-major)
    constexpr void LinearToMultiImpl(int linear, int* multi_idx) const {
      int tmp = linear;
      for (int i = Base::GetRank() - 1; i >= 0; --i) {
        multi_idx[i] = tmp % shape_.GetExtent(i);
        tmp /= shape_.GetExtent(i);
      }
    }

    constexpr int GetRequiredSizeImpl() const { return shape_.GetSize(); }

    constexpr bool IsContiguousImpl() const { return true; }
  };
};

/// @brief Custom stride layout policy
///
/// LayoutStride allows arbitrary stride patterns for non-contiguous or
/// specially-ordered memory layouts.
///
/// @par Usage:
/// Requires explicit stride specification at construction.
struct LayoutStride {
  template <typename Shape>
  class Map : public MapBase<Shape, Map<Shape>> {
   private:
    using Base = MapBase<Shape, Map<Shape>>;
    friend Base;

   public:
    constexpr Map() : Base() {}

    /// @brief Construct from shape and user-provided strides
    constexpr Map(const Shape& shape, const int* strides) : Base(shape) {
      for (int i = 0; i < Base::GetRank(); ++i) {
        this->strides_[i] = strides[i];
      }
    }

   private:
    using Base::shape_;
    using Base::strides_;

    /// @brief Convert linear index to multi-dimensional (canonical
    /// column-major)
    constexpr void LinearToMultiImpl(int linear, int* multi_idx) const {
      // Use canonical column-major iteration order
      int tmp = linear;
      for (int i = 0; i < Base::GetRank(); ++i) {
        multi_idx[i] = tmp % shape_.GetExtent(i);
        tmp /= shape_.GetExtent(i);
      }
    }

    /// @brief Get required memory size (non-contiguous)
    constexpr int GetRequiredSizeImpl() const {
      int max_offset = 0;
      for (int i = 0; i < Base::GetRank(); ++i) {
        if (shape_.GetExtent(i) > 1) {
          max_offset += (shape_.GetExtent(i) - 1) *
                        (strides_[i] >= 0 ? strides_[i] : -strides_[i]);
        }
      }
      return max_offset + 1;
    }

    /// @brief Check if contiguous
    constexpr bool IsContiguousImpl() const {
      // Check column-major contiguous
      {
        int expected_stride = 1;
        bool is_col_major = true;
        for (int i = 0; i < Base::GetRank(); ++i) {
          if (strides_[i] != expected_stride) {
            is_col_major = false;
            break;
          }
          expected_stride *= shape_.GetExtent(i);
        }
        if (is_col_major) return true;
      }

      // Check row-major contiguous
      {
        int expected_stride = 1;
        bool is_row_major = true;
        for (int i = Base::GetRank() - 1; i >= 0; --i) {
          if (strides_[i] != expected_stride) {
            is_row_major = false;
            break;
          }
          expected_stride *= shape_.GetExtent(i);
        }
        if (is_row_major) return true;
      }

      return false;
    }
  };
};

/// @brief Default layout policy based on configuration
#ifdef MDECPP_USE_ROW_MAJOR
using DefaultLayout = LayoutRight;
#else
using DefaultLayout = LayoutLeft;
#endif

// ============================================================================
// Section 3: MIndex - Pure Data Class
// ============================================================================

/// @brief Multi-dimensional index data class with layout support
///
/// MIndex stores both linear and multi-dimensional index representations
/// and keeps them synchronized using the Layout::Map for conversion.
///
/// @tparam Shape Multi-dimensional shape
/// @tparam Layout Memory layout policy
///
/// @par Usage:
/// @code
/// MShape<3, 4> shape;
/// LayoutLeft::Map<MShape<3, 4>> map(shape);
/// MIndex<MShape<3, 4>> idx(map);
///
/// idx.SetMulti(1, 2);
/// int linear = idx.GetLinear();  // 7
///
/// idx.SetLinear(5);
/// int i = idx[0], j = idx[1];    // (2, 1)
/// @endcode
template <typename Shape, typename Layout = DefaultLayout>
class MIndex {
 public:
  using MapType = typename Layout::template Map<Shape>;

  static constexpr int GetRank() { return Shape::GetRank(); }
  static constexpr int GetNDims() { return Shape::GetNDims(); }

  // ========== Construction ==========

  /// @brief Default constructor - initializes to (0, 0, ...)
  constexpr MIndex() : map_(), linear_idx_(0) {
    for (int i = 0; i < GetNDims(); ++i) {
      multi_idx_[i] = 0;
    }
  }

  /// @brief Construct from layout map (PRIMARY CONSTRUCTOR)
  constexpr explicit MIndex(const MapType& map) : map_(map), linear_idx_(0) {
    for (int i = 0; i < GetNDims(); ++i) {
      multi_idx_[i] = 0;
    }
  }

  /// @brief Construct from shape (convenience, LayoutLeft/LayoutRight only)
  template <typename L = Layout,
            typename = std::enable_if_t<!std::is_same_v<L, LayoutStride>>>
  constexpr explicit MIndex(const Shape& shape) : MIndex(MapType(shape)) {}

  /// @brief Construct from variadic extents (convenience, dynamic shapes only)
  template <typename... Extents,
            typename = std::enable_if_t<
                std::conjunction_v<std::is_integral<Extents>...> &&
                sizeof...(Extents) == GetRank() &&
                !std::is_same_v<Layout, LayoutStride>>>
  constexpr explicit MIndex(Extents... extents)
      : MIndex(MapType(Shape(extents...))) {}

  // ========== Accessors ==========

  /// @brief Get the layout map
  /// @return Layout map object
  constexpr const MapType& GetMap() const { return map_; }

  /// @brief Get the shape object
  /// @return Shape object
  constexpr const Shape& GetShape() const { return map_.GetShape(); }

  /// @brief Get extent in dimension dim
  /// @param dim Dimension index (0 to GetRank()-1)
  /// @return Extent in dimension dim
  constexpr int GetExtent(int dim) const { return map_.GetExtent(dim); }

  /// @brief Get stride in dimension dim
  /// @param dim Dimension index (0 to GetRank()-1)
  /// @return Stride in dimension dim
  constexpr int GetStride(int dim) const { return map_.GetStride(dim); }

  /// @brief Get total size (product of all extents)
  /// @return Total size
  constexpr int GetSize() const { return map_.GetSize(); }

  /// @brief Get linear index
  /// @return Linear index
  constexpr int GetLinear() const { return linear_idx_; }

  /// @brief Get multi-dimensional indices as array
  /// @return Multi-dimensional index array
  constexpr const int* GetMulti() const { return multi_idx_; }

  /// @brief Get multi-dimensional index at dimension dim
  /// @param dim Dimension index (0 to GetRank()-1)
  /// @return Multi-dimensional index at dimension dim
  constexpr int operator[](int dim) const {
    MDECPP_ASSERT(dim >= 0 && dim < GetNDims(),
                  "Dimension index out of bounds");
    return multi_idx_[dim];
  }

  // ========== Mutators ==========

  /// @brief Set from linear index
  /// @param linear Linear index
  constexpr void SetLinear(int linear) {
    MDECPP_ASSERT(linear >= 0 && linear <= GetSize(),
                  "Linear index out of bounds");
    linear_idx_ = linear;
    if (linear < GetSize()) {
      map_.LinearToMulti(linear, multi_idx_);
    }
  }

  /// @brief Set from multi-dimensional indices
  /// @tparam Indices Variadic index types
  /// @param indices Multi-dimensional indices
  template <typename... Indices>
  constexpr void SetMulti(Indices... indices) {
    MDECPP_STATIC_ASSERT(sizeof...(indices) == GetNDims(),
                         "Index count mismatch");
    SetMultiImpl(0, indices...);
    linear_idx_ = ComputeLinearFromMulti();
  }

  /// @brief Set from multi-dimensional index array
  /// @param indices Multi-dimensional index array
  constexpr void SetMulti(const int* indices) {
    for (int i = 0; i < GetNDims(); ++i) {
      multi_idx_[i] = indices[i];
    }
    linear_idx_ = map_(multi_idx_);
  }

 private:
  // Grant MIterator access to private members for efficient iteration
  template <typename, typename>
  friend class MIterator;
  MapType map_;                ///< Layout map (shape + strides + logic)
  int linear_idx_;             ///< Current linear index
  int multi_idx_[GetNDims()];  ///< Current multi-dimensional indices

  // Helper: Set single multi-dimensional index
  template <typename Idx>
  constexpr void SetMultiImpl(int dim, Idx idx) {
    MDECPP_ASSERT(
        static_cast<int>(idx) >= 0 && static_cast<int>(idx) < GetExtent(dim),
        "Multi-dimensional index out of bounds");
    multi_idx_[dim] = static_cast<int>(idx);
  }

  // Helper: Set multiple multi-dimensional indices
  template <typename First, typename... Rest>
  constexpr void SetMultiImpl(int dim, First first, Rest... rest) {
    MDECPP_ASSERT(static_cast<int>(first) >= 0 &&
                      static_cast<int>(first) < GetExtent(dim),
                  "Multi-dimensional index out of bounds");
    multi_idx_[dim] = static_cast<int>(first);
    SetMultiImpl(dim + 1, rest...);
  }

  // Helper: Compute linear from multi_idx array
  constexpr int ComputeLinearFromMulti() const {
    return ComputeLinearHelper(std::make_index_sequence<GetNDims()>{});
  }

  template <std::size_t... Is>
  constexpr int ComputeLinearHelper(std::index_sequence<Is...>) const {
    return map_(multi_idx_[Is]...);
  }
};

// ============================================================================
// Section 4: MIterator - Iterator with Layout::Map and MIndex
// ============================================================================

/// @brief Multi-dimensional index iterator with layout support
///
/// MIterator iterates over all indices in canonical column-major order,
/// regardless of the memory layout. It provides access to both linear
/// and multi-dimensional indices at each position.
///
/// @tparam Shape Multi-dimensional shape
/// @tparam Layout Memory layout policy
///
/// @par Iteration Order:
/// Always canonical column-major (first dimension varies fastest),
/// independent of memory layout.
///
/// @par Usage:
/// @code
/// MShape<2, 3> shape;
/// LayoutLeft::Map<MShape<2, 3>> map(shape);
/// MIterator<MShape<2, 3>> iter(map);
///
/// while (!iter.IsExhausted()) {
///   const auto& idx = iter.GetIndex();
///   int i = idx[0], j = idx[1];
///   int linear = idx.GetLinear();
///   ++iter;
/// }
/// @endcode
template <typename Shape, typename Layout = DefaultLayout>
class MIterator {
 public:
  using MapType = typename Layout::template Map<Shape>;
  using IndexType = MIndex<Shape, Layout>;

  static constexpr int GetRank() { return Shape::GetRank(); }

  // ========== Construction ==========

  /// @brief Default constructor
  constexpr MIterator()
      : index_(), limit_(index_.GetMap().GetSize()), iter_count_(0) {}

  /// @brief Construct from layout map (PRIMARY CONSTRUCTOR)
  constexpr explicit MIterator(const MapType& map)
      : index_(map), limit_(map.GetSize()), iter_count_(0) {}

  /// @brief Construct from index object
  constexpr explicit MIterator(const IndexType& index)
      : index_(index), limit_(index.GetMap().GetSize()), iter_count_(0) {}

  /// @brief Construct from shape (convenience, LayoutLeft/LayoutRight only)
  template <typename L = Layout,
            typename = std::enable_if_t<!std::is_same_v<L, LayoutStride>>>
  constexpr explicit MIterator(const Shape& shape)
      : MIterator(MapType(shape)) {}

  /// @brief Construct from variadic extents (convenience, dynamic shapes only)
  template <typename... Extents,
            typename = std::enable_if_t<
                std::conjunction_v<std::is_integral<Extents>...> &&
                sizeof...(Extents) == GetRank() &&
                !std::is_same_v<Layout, LayoutStride>>>
  constexpr explicit MIterator(Extents... extents)
      : MIterator(MapType(Shape(extents...))) {}

  // ========== Iterator State ==========

  constexpr void Reset() {
    index_.SetLinear(0);
    iter_count_ = 0;
  }
  constexpr int GetLimit() const { return limit_; }
  constexpr bool IsExhausted() const { return iter_count_ >= limit_; }

  // ========== Index Access ==========

  constexpr const IndexType& GetIndex() const { return index_; }
  constexpr IndexType& GetIndex() { return index_; }
  constexpr int operator[](int dim) const { return index_[dim]; }
  constexpr int GetLinear() const { return index_.GetLinear(); }

  // ========== Shape Access ==========

  constexpr const Shape& GetShape() const { return index_.GetShape(); }
  constexpr int GetExtent(int dim) const { return index_.GetExtent(dim); }

  // ========== Iterator Operations ==========

  constexpr MIterator& operator++() {
    if (!IsExhausted()) {
      Increment();
    }
    return *this;
  }

  MIterator operator++(int) = delete;  // No post-increment for performance

  constexpr const IndexType& operator*() const { return index_; }
  constexpr IndexType& operator*() { return index_; }
  constexpr const IndexType* operator->() const { return &index_; }
  constexpr IndexType* operator->() { return &index_; }

  // ========== Comparison ==========

  constexpr bool operator==(const MIterator& other) const {
    return iter_count_ == other.iter_count_;
  }

  constexpr bool operator!=(const MIterator& other) const {
    return iter_count_ != other.iter_count_;
  }

  // ========== Range-based For Loop Support ==========

  constexpr MIterator begin() const {
    MIterator it(*this);
    it.Reset();
    return it;
  }

  constexpr MIterator end() const {
    MIterator it(*this);
    it.iter_count_ = it.limit_;
    return it;
  }

 private:
  /// @brief Increment multi-indices in canonical column-major order
  /// Updates both multi-indices and linear index according to layout
  constexpr void Increment() {
    int* multi_idx = index_.multi_idx_;
    const Shape& shape = index_.map_.GetShape();

    // Increment iteration counter
    iter_count_++;

    // Increment in column-major order (dimension 0 varies fastest)
    for (int dim = 0; dim < Shape::GetRank(); ++dim) {
      if (multi_idx[dim] + 1 < shape.GetExtent(dim)) {
        multi_idx[dim]++;
        index_.linear_idx_ = index_.map_.MultiToLinear(multi_idx);
        return;
      } else {
        multi_idx[dim] = 0;  // Wrap this dimension
      }
    }

    // All dimensions wrapped - reached the end (keep iter_count_ at limit_)
  }

  IndexType index_;  ///< Current index (contains Map)
  int limit_;        ///< Total size to iterate
  int iter_count_;   ///< Current iteration position (0 to limit_-1)
};

// ============================================================================
// Section 5: Compile-time Shape Manipulation
// ============================================================================

namespace details {

/// @brief Extract Nth element from parameter pack
template <int N, int First, int... Rest>
struct NthExtent {
  static constexpr int kValue = NthExtent<N - 1, Rest...>::kValue;
};

template <int First, int... Rest>
struct NthExtent<0, First, Rest...> {
  static constexpr int kValue = First;
};

/// @brief Reverse shape extents at compile time
template <typename S, typename Indices>
struct ReverseShapeImpl;

template <int... Extents, size_t... Is>
struct ReverseShapeImpl<MShape<Extents...>, std::index_sequence<Is...>> {
  using Type =
      MShape<NthExtent<sizeof...(Extents) - 1 - Is, Extents...>::kValue...>;
};

/// @brief Permute shape extents at compile time
template <typename S, typename Indices>
struct PermuteShapeWithIndices;

template <int... Extents, size_t... Is>
struct PermuteShapeWithIndices<MShape<Extents...>, std::index_sequence<Is...>> {
  using Type = MShape<NthExtent<Is, Extents...>::kValue...>;
};

}  // namespace details

/// @brief Reverse shape dimensions at compile time
template <typename Shape>
using ReverseShape = typename details::ReverseShapeImpl<
    Shape, std::make_index_sequence<Shape::GetRank()>>::Type;

/// @brief Permute shape dimensions at compile time
template <typename Shape, size_t... Is>
using PermuteShape =
    typename details::PermuteShapeWithIndices<Shape,
                                              std::index_sequence<Is...>>::Type;

/// @brief Create a reversed shape object
template <typename Shape>
inline ReverseShape<Shape> CreateReverseShape(const Shape& shape) {
  if constexpr (Shape::IsStatic()) {
    return ReverseShape<Shape>{};
  } else {
    constexpr int kRank = Shape::GetRank();
    ReverseShape<Shape> rev_shape;
    for (int i = 0; i < kRank; ++i) {
      rev_shape.GetExtents()[i] = shape.GetExtent(kRank - 1 - i);
    }
    return rev_shape;
  }
}

/// @brief Create a permuted shape object
template <typename Shape, size_t... Is>
inline PermuteShape<Shape, Is...> CreatePermuteShape(const Shape& shape) {
  if constexpr (Shape::IsStatic()) {
    return PermuteShape<Shape, Is...>{};
  } else {
    PermuteShape<Shape, Is...> perm_shape;
    constexpr int kRank = Shape::GetRank();
    constexpr size_t perm_indices[] = {Is...};
    for (int i = 0; i < kRank; ++i) {
      perm_shape.GetExtents()[i] = shape.GetExtent(perm_indices[i]);
    }
    return perm_shape;
  }
}

// ============================================================================
// Section 6: Type Aliases
// ============================================================================

namespace details {

template <class Seq>
struct DShapeAlias;

template <int... Extents>
struct DShapeAlias<std::integer_sequence<int, Extents...>> {
  using Type = MShape<Extents...>;
};

template <class Seq>
struct DIndexAlias;

template <int... Extents>
struct DIndexAlias<std::integer_sequence<int, Extents...>> {
  using Type = MIndex<MShape<Extents...>>;
};

template <class Seq>
struct DIteratorAlias;

template <int... Extents>
struct DIteratorAlias<std::integer_sequence<int, Extents...>> {
  using Type = MIterator<MShape<Extents...>>;
};

}  // namespace details

/// @brief Generic dynamic-size shape with arbitrary rank
template <int Rank>
using DShape = typename details::DShapeAlias<DynamicExtents<Rank>>::Type;

/// @brief Generic dynamic-size index with arbitrary rank
template <int Rank>
using DIndex = typename details::DIndexAlias<DynamicExtents<Rank>>::Type;

/// @brief Generic dynamic-size iterator with arbitrary rank
template <int Rank>
using DIterator = typename details::DIteratorAlias<DynamicExtents<Rank>>::Type;

/// @brief Generic static-size index with arbitrary extents
template <int... Extents>
using SIndex = MIndex<MShape<Extents...>, LayoutLeft>;

/// @brief Generic static-size iterator with arbitrary extents
template <int... Extents>
using SIterator = MIterator<MShape<Extents...>, LayoutLeft>;

}  // namespace mdecpp

#endif  // MDECPP_MINDEX_H_
