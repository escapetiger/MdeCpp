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
/// @brief Multi-dimensional index data structure and iteration with layout
/// support
///
/// This module provides the MIndex and MIterator class templates for
/// multi-dimensional array indexing and traversal. MIndex stores both linear
/// and multi-dimensional index representations with conversion capabilities.
/// MIterator uses MIndex objects to iterate through all indices in a
/// multi-dimensional array.
///
/// @par Key Features:
/// - MIndex: Data class storing linear and multi-dimensional indices
/// - Bidirectional conversion between linear and multi-dimensional indices
/// - Layout-aware iteration (column-major, row-major, or custom stride)
/// - Compile-time or runtime dimensionality via Shape parameter
/// - Static or dynamic extents (e.g., MShape<3, 4> vs MShape<kDynamicExtent>)
/// - Const-correct and constexpr-enabled design
/// - Integration with MSpan layout policies
///
/// @par Storage Order:
/// - LayoutLeft (column-major): First dimension varies fastest
///   Example: (0,0), (1,0), (2,0), (0,1), (1,1), (2,1), ...
/// - LayoutRight (row-major): Last dimension varies fastest
///   Example: (0,0), (0,1), (0,2), (1,0), (1,1), (1,2), ...
/// - LayoutStride: Arbitrary stride pattern
///
/// @par Common Use Cases:
/// - Converting between multi-dimensional and linear array indices
/// - Iterating over all elements in a multi-dimensional array in memory order
/// - Implementing multi-dimensional algorithms with different memory layouts
/// - Serialization and deserialization of multi-dimensional data
///
/// @par Usage Examples:
/// @code
/// // Example 1: MIndex as a data class
/// using Shape = mdecpp::MShape<3, 4>;  // 3x4 array
/// mdecpp::MIndex<Shape, mdecpp::LayoutLeft> idx(Shape{});
///
/// // Set from multi-dimensional index
/// idx.SetMulti(1, 2);
/// int linear = idx.GetLinear();        // Get linear: 7
///
/// // Set from linear index
/// idx.SetLinear(7);
/// int i = idx[0], j = idx[1];          // Get multi: (1, 2)
///
/// // Example 2: MIterator uses MIndex objects
/// mdecpp::MIterator<Shape, mdecpp::LayoutLeft> it(Shape{});
/// while (!it.IsExhausted()) {
///   const auto& idx = it.GetIndex();   // Get MIndex object
///   int i = idx[0], j = idx[1];        // Multi-dimensional indices
///   int linear = idx.GetLinear();      // Linear index
///   ++it;                               // Advance to next
/// }
///
/// // Example 3: Direct conversion
/// mdecpp::MIndex<Shape> idx1(Shape{}, 1, 2);  // Construct from multi-index
/// mdecpp::MIndex<Shape> idx2(Shape{}, 7);     // Construct from linear index
/// @endcode
///
/// @see MSpan for layout policies and shape definitions
/// @see MArray for multi-dimensional arrays using these utilities
/// @see LayoutLeft for column-major layout
/// @see LayoutRight for row-major layout

#include <array>
#include <type_traits>

#include "generic/error.h"
#include "generic/globals.h"
#include "generic/mspan.h"

namespace mdecpp {

/// @brief Multi-dimensional index data class with layout support
///
/// MIndex<Shape, Layout> is a data class that stores both linear and
/// multi-dimensional index representations. It provides bidirectional
/// conversion and maintains consistency between the two representations.
///
/// @tparam Shape Multi-dimensional shape (e.g., MShape<3, 4> or
/// MShape<kDynamicExtent>)
/// @tparam Layout Memory layout policy (LayoutLeft for column-major,
/// LayoutRight for row-major, or LayoutStride for custom)
///
/// @par Index Conversion:
/// Linear index is computed from multi-dimensional index (i0, i1, ..., in) as:
/// - LayoutLeft: linear = i0*stride[0] + i1*stride[1] + ... + in*stride[n]
///   where stride[0]=1, stride[j]=stride[j-1]*extent[j-1]
/// - LayoutRight: linear = i0*stride[0] + i1*stride[1] + ... + in*stride[n]
///   where stride[n]=1, stride[j]=stride[j+1]*extent[j+1]
/// - LayoutStride: Uses user-specified strides
///
/// @par Thread Safety:
/// MIndex is thread-safe for const operations. Multiple threads can safely
/// call const methods on the same instance. Modification methods (SetLinear,
/// SetMulti) are not thread-safe.
///
/// @par Usage Examples:
/// @code
/// // Static shape (3x4 array)
/// using Shape = mdecpp::MShape<3, 4>;
/// mdecpp::MIndex<Shape, mdecpp::LayoutLeft> idx(Shape{});
///
/// // Set and get indices
/// idx.SetMulti(1, 2);                  // Set from multi-index
/// int linear = idx.GetLinear();        // Get linear: 7
/// idx.SetLinear(5);                    // Set from linear
/// auto multi = idx.GetMulti();         // Get multi: {2, 1}
///
/// // Construct with indices
/// mdecpp::MIndex<Shape> idx1(Shape{}, 1, 2);  // From multi-index
/// mdecpp::MIndex<Shape> idx2(Shape{}, 7);     // From linear index
/// @endcode
///
/// @see MIterator for iterating using MIndex objects
/// @see MSpan for layout policy definitions
template <typename Shape, typename Layout = LayoutLeft>
class MIndex {
 public:
  using Map = typename Layout::template Map<Shape>;

  /// @brief Get the rank (number of dimensions)
  /// @return Number of dimensions
  static constexpr int GetRank() { return Shape::GetRank(); }

  // ========== Constructors ==========

  /// @brief Default constructor - initializes to index (0, 0, ...)
  /// @note For static shapes, this is the primary constructor
  constexpr MIndex() : map_(Shape()), linear_idx_(0) {
    MDECPP_STATIC_ASSERT(Shape::IsStatic(),
                         "Default constructor only for static shapes");
    for (int i = 0; i < GetRank(); ++i) {
      multi_idx_[i] = 0;
    }
  }

  /// @brief Construct from variadic extents - initializes to index (0, 0, ...)
  /// @param extents Extent for each dimension
  /// @note For dynamic shapes, this is the primary constructor
  /// @note This constructor is only enabled when all template parameters are
  /// arithmetic types and the count matches the rank
  template <typename... Extents, typename = std::enable_if_t<
                                     (std::is_arithmetic_v<Extents> && ...) &&
                                     sizeof...(Extents) == GetRank()>>
  constexpr explicit MIndex(Extents... extents)
      : map_(Shape(extents...)), linear_idx_(0) {
    MDECPP_STATIC_ASSERT(Shape::IsDynamic(),
                         "Extent constructor only for dynamic shapes");
    for (int i = 0; i < GetRank(); ++i) {
      multi_idx_[i] = 0;
    }
  }

  // ========== Shape and Stride Accessors ==========

  /// @brief Get the shape object
  /// @return Reference to the shape
  constexpr const Shape& GetShape() const { return map_.GetShape(); }

  /// @brief Get the layout map
  /// @return Reference to the layout map
  constexpr const Map& GetMap() const { return map_; }

  /// @brief Get extent in dimension i
  /// @param i Dimension index
  /// @return Extent in dimension i
  constexpr int GetExtent(int i) const { return map_.GetShape().GetExtent(i); }

  /// @brief Get stride in dimension i
  /// @param i Dimension index
  /// @return Stride in dimension i
  constexpr int GetStride(int i) const { return map_.GetStride(i); }

  /// @brief Get total size (product of all extents)
  /// @return Total number of elements
  constexpr int GetSize() const { return map_.GetShape().GetSize(); }

  // ========== Index Accessors ==========

  /// @brief Get current linear index
  /// @return Linear index
  constexpr int GetLinear() const { return linear_idx_; }

  /// @brief Get current multi-dimensional index as array
  /// @return Array of multi-dimensional indices
  constexpr const int* GetMulti() const { return multi_idx_; }

  /// @brief Get current index in dimension i
  /// @param i Dimension index
  /// @return Index value in dimension i
  constexpr int operator[](int i) const {
    MDECPP_ASSERT(i >= 0 && i < GetRank(), "Dimension index out of bounds");
    return multi_idx_[i];
  }

  // ========== Index Setters ==========

  /// @brief Set from linear index
  /// @param linear Linear index (can be GetSize() for past-the-end iterator)
  constexpr void SetLinear(int linear) {
    MDECPP_ASSERT(linear >= 0 && linear <= GetSize(),
                  "Linear index out of bounds");
    linear_idx_ = linear;
    // Only convert if within bounds; past-the-end state keeps multi_idx_ as-is
    if (linear < GetSize()) {
      LinearToMultiImpl();
    }
  }

  /// @brief Set from multi-dimensional indices
  /// @param indices Multi-dimensional indices (one per dimension)
  template <typename... Indices>
  constexpr void SetMulti(Indices... indices) {
    MDECPP_STATIC_ASSERT(sizeof...(indices) == GetRank(),
                         "Number of indices must match rank");
    SetMultiImpl(0, indices...);
    MultiToLinearImpl();
  }

  /// @brief Set from multi-dimensional index array
  /// @param multi_idx Array of multi-dimensional indices
  constexpr void SetMulti(const int* multi_idx) {
    multi_idx_ = multi_idx;
    MultiToLinearImpl();
  }

  // ========== Static Conversion Methods ==========

  /// @brief Static conversion: multi-dimensional to linear
  /// @param extents Shape extents for each dimension
  /// @param indices Multi-dimensional indices
  /// @return Linear index
  template <typename... Args>
  static constexpr int MultiToLinear(Args... args) {
    constexpr int num_args = sizeof...(Args);
    MDECPP_STATIC_ASSERT(num_args >= GetRank(),
                         "Must provide at least rank arguments");

    // For dynamic shapes: first GetRank() args are extents, rest are indices
    // For static shapes: all args are indices
    if constexpr (Shape::IsDynamic()) {
      MDECPP_STATIC_ASSERT(num_args == 2 * GetRank(),
                           "Dynamic shape requires extents + indices");
      return MultiToLinearDynamic(std::make_index_sequence<GetRank()>{},
                                  std::make_index_sequence<GetRank()>{},
                                  args...);
    } else {
      MDECPP_STATIC_ASSERT(num_args == GetRank(),
                           "Static shape requires only indices");
      Map map;
      return map(args...);
    }
  }

  /// @brief Static conversion: linear to multi-dimensional
  /// @param extents Shape extents for each dimension (dynamic only)
  /// @param linear Linear index
  /// @return Array of multi-dimensional indices
  template <typename... Extents>
  static constexpr int* LinearToMulti(Extents... extents_and_linear) {
    constexpr int num_args = sizeof...(Extents);

    if constexpr (Shape::IsDynamic()) {
      MDECPP_STATIC_ASSERT(num_args == GetRank() + 1,
                           "Dynamic shape requires extents + linear index");
      return LinearToMultiDynamic(std::make_index_sequence<GetRank()>{},
                                  extents_and_linear...);
    } else {
      MDECPP_STATIC_ASSERT(num_args == 1,
                           "Static shape requires only linear index");
      MIndex idx;
      idx.SetLinear(extents_and_linear...);
      return idx.GetMulti();
    }
  }

 private:
  Map map_;
  int linear_idx_;
  int multi_idx_[GetRank()];

  // ========== Private Static Helper Methods ==========

  /// @brief Helper for dynamic MultiToLinear
  template <std::size_t... Extents, std::size_t... Indices, typename... Args>
  static constexpr int MultiToLinearDynamic(std::index_sequence<Extents...>,
                                            std::index_sequence<Indices...>,
                                            Args... args) {
    int arr[sizeof...(Args)] = {static_cast<int>(args)...};
    Map map(Shape(arr[Extents]...));
    return map(arr[GetRank() + Indices]...);
  }

  /// @brief Helper for dynamic LinearToMulti
  template <std::size_t... Is, typename... Args>
  static constexpr int* LinearToMultiDynamic(std::index_sequence<Is...>,
                                             Args... args) {
    int arr[sizeof...(Args)] = {static_cast<int>(args)...};
    MIndex idx(arr[Is]...);
    idx.SetLinear(arr[GetRank()]);
    return idx.GetMulti();
  }

  // ========== Private Helper Methods ==========

  /// @brief Helper: Set multi-dimensional index from variadic arguments
  template <typename Idx>
  constexpr void SetMultiImpl(int dim, Idx idx) {
    MDECPP_ASSERT(
        static_cast<int>(idx) >= 0 && static_cast<int>(idx) < GetExtent(dim),
        "Multi-dimensional index out of bounds");
    multi_idx_[dim] = static_cast<int>(idx);
  }

  template <typename Head, typename... Tails>
  constexpr void SetMultiImpl(int dim, Head head, Tails... tails) {
    MDECPP_ASSERT(
        static_cast<int>(head) >= 0 && static_cast<int>(head) < GetExtent(dim),
        "Multi-dimensional index out of bounds");
    multi_idx_[dim] = static_cast<int>(head);
    SetMultiImpl(dim + 1, tails...);
  }

  /// @brief Helper: Compute linear index from multi-dimensional index
  constexpr void MultiToLinearImpl() {
    linear_idx_ =
        MultiToLinearImplHelper(std::make_index_sequence<GetRank()>{});
  }

  template <std::size_t... Is>
  constexpr int MultiToLinearImplHelper(std::index_sequence<Is...>) const {
    return map_(multi_idx_[Is]...);
  }

  /// @brief Helper: Compute multi-dimensional index from linear index
  constexpr void LinearToMultiImpl() {
    int tmp = linear_idx_;

    if constexpr (std::is_same_v<Layout, LayoutLeft>) {
      // Column-major: first dimension varies fastest
      for (int i = 0; i < GetRank(); ++i) {
        const int extent = GetExtent(i);
        multi_idx_[i] = tmp % extent;
        tmp /= extent;
      }
    } else if constexpr (std::is_same_v<Layout, LayoutRight>) {
      // Row-major: last dimension varies fastest
      for (int i = GetRank() - 1; i >= 0; --i) {
        const int extent = GetExtent(i);
        multi_idx_[i] = tmp % extent;
        tmp /= extent;
      }
    } else {
      // LayoutStride: use greedy algorithm with sorted strides
      int sorted_dims[GetRank()] = {};
      for (int i = 0; i < GetRank(); ++i) {
        sorted_dims[i] = i;
      }

      // Sort dimensions by stride (descending)
      for (int i = 0; i < GetRank() - 1; ++i) {
        for (int j = i + 1; j < GetRank(); ++j) {
          if (GetStride(sorted_dims[i]) < GetStride(sorted_dims[j])) {
            int temp = sorted_dims[i];
            sorted_dims[i] = sorted_dims[j];
            sorted_dims[j] = temp;
          }
        }
      }

      // Extract indices starting from largest stride
      for (int i = 0; i < GetRank(); ++i) {
        const int dim = sorted_dims[i];
        const int stride = GetStride(dim);
        multi_idx_[dim] = tmp / stride;
        tmp %= stride;
      }
    }
  }
};

/// @brief Multi-dimensional index iterator with layout support
///
/// MIterator<Shape, Layout> iterates over all indices in a multi-dimensional
/// array following the specified layout order. It stores and provides access
/// to MIndex objects representing each position in the iteration.
///
/// @tparam Shape Multi-dimensional shape (e.g., MShape<2, 3> or
/// MShape<kDynamicExtent>)
/// @tparam Layout Memory layout policy (LayoutLeft for column-major,
/// LayoutRight for row-major, or LayoutStride for custom)
///
/// @par Iteration Order:
/// The iterator advances through indices according to the layout:
/// - LayoutLeft (column-major): First dimension varies fastest
///   For 2x3: (0,0), (1,0), (0,1), (1,1), (0,2), (1,2)
/// - LayoutRight (row-major): Last dimension varies fastest
///   For 2x3: (0,0), (0,1), (0,2), (1,0), (1,1), (1,2)
///
/// @par Iterator Operations:
/// - Pre-increment (++it) is supported and efficient
/// - Post-increment is deleted for performance reasons
/// - Supports range-based for loops
/// - Provides access to MIndex object with both linear and multi-dimensional
/// indices
///
/// @par Thread Safety:
/// MIterator is NOT thread-safe. Use separate instances per thread.
///
/// @par Usage Examples:
/// @code
/// // Basic iteration over 2x3 array
/// using Shape = mdecpp::MShape<2, 3>;
/// mdecpp::MIterator<Shape, mdecpp::LayoutLeft> it(Shape{});
/// while (!it.IsExhausted()) {
///   const auto& idx = it.GetIndex();   // Get MIndex object
///   int i = idx[0], j = idx[1];        // Multi-dimensional indices
///   int linear = idx.GetLinear();      // Linear index
///   ++it;
/// }
///
/// // Range-based for loop
/// for (const auto& idx : it) {
///   int linear = idx.GetLinear();
///   // Process index
/// }
///
/// // 3D iteration
/// using Shape3D = mdecpp::MShape<2, 3, 4>;
/// mdecpp::MIterator<Shape3D> it3d(Shape3D{});
/// while (!it3d.IsExhausted()) {
///   const auto& idx = it3d.GetIndex();
///   int i = idx[0], j = idx[1], k = idx[2];
///   ++it3d;
/// }
/// @endcode
///
/// @see MIndex for the index data class
/// @see MSpan for layout policy definitions
template <typename Shape, typename Layout = LayoutLeft>
class MIterator {
 public:
  using Index = MIndex<Shape, Layout>;

  /// @brief Get the rank (number of dimensions)
  /// @return Number of dimensions
  static constexpr int GetRank() { return Shape::GetRank(); }

  // ========== Constructors ==========

  /// @brief Default constructor
  /// @note For static shapes, this is the primary constructor
  constexpr MIterator() : index_(), limit_(index_.GetShape().GetSize()) {
    MDECPP_STATIC_ASSERT(Shape::IsStatic(),
                         "Default constructor only for static shapes");
  }

  /// @brief Construct from variadic extents
  /// @param extents Extent for each dimension
  /// @note For dynamic shapes, this is the primary constructor
  /// @note This constructor is only enabled when all template parameters are
  /// arithmetic types and the count matches the rank
  template <typename... Extents, typename = std::enable_if_t<
                                     (std::is_arithmetic_v<Extents> && ...) &&
                                     sizeof...(Extents) == GetRank()>>
  constexpr explicit MIterator(Extents... extents)
      : index_(extents...), limit_(index_.GetShape().GetSize()) {
    MDECPP_STATIC_ASSERT(Shape::IsDynamic(),
                         "Extent constructor only for dynamic shapes");
  }

  // ========== Iterator State Management ==========

  /// @brief Reset iterator to beginning
  constexpr void Reset() { index_.SetLinear(0); }

  /// @brief Get total number of indices to iterate
  /// @return Total size (product of all extents)
  constexpr int GetLimit() const { return limit_; }

  /// @brief Check if iteration is complete
  /// @return True if all indices have been visited
  constexpr bool IsExhausted() const { return index_.GetLinear() >= limit_; }

  // ========== Index Accessors ==========

  /// @brief Get current MIndex object
  /// @return Reference to current MIndex
  constexpr const Index& GetIndex() const { return index_; }

  /// @brief Get current MIndex object (mutable)
  /// @return Reference to current MIndex
  constexpr Index& GetIndex() { return index_; }

  /// @brief Get current index in dimension i (shorthand for GetIndex()[i])
  /// @param i Dimension index
  /// @return Index value in dimension i
  constexpr int operator[](int i) const { return index_[i]; }

  /// @brief Get current linear index (shorthand for GetIndex().GetLinear())
  /// @return Linear index of current position
  constexpr int GetLinear() const { return index_.GetLinear(); }

  // ========== Shape Accessors ==========

  /// @brief Get the shape object
  /// @return Reference to the shape
  constexpr const Shape& GetShape() const { return index_.GetShape(); }

  /// @brief Get extent in dimension i
  /// @param i Dimension index
  /// @return Extent in dimension i
  constexpr int GetExtent(int i) const { return index_.GetExtent(i); }

  // ========== Iterator Operations ==========

  /// @brief Pre-increment: advance to next index
  /// @return Reference to this iterator
  constexpr MIterator& operator++() {
    if (!IsExhausted()) {
      index_.SetLinear(index_.GetLinear() + 1);
    }
    return *this;
  }

  /// @brief Post-increment deleted (use pre-increment for efficiency)
  MIterator operator++(int) = delete;

  /// @brief Dereference operator (returns index for range-based iteration)
  /// @return Reference to current MIndex
  constexpr const Index& operator*() const { return index_; }
  constexpr Index& operator*() { return index_; }

  /// @brief Arrow operator
  /// @return Pointer to current MIndex
  constexpr const Index* operator->() const { return &index_; }
  constexpr Index* operator->() { return &index_; }

  // ========== Iterator Comparison ==========

  /// @brief Inequality comparison (for range-based loops)
  /// @param other Iterator to compare with
  /// @return True if iterators are at different positions
  constexpr bool operator!=(const MIterator& other) const {
    return index_.GetLinear() != other.index_.GetLinear();
  }

  /// @brief Equality comparison
  /// @param other Iterator to compare with
  /// @return True if iterators are at the same position
  constexpr bool operator==(const MIterator& other) const {
    return index_.GetLinear() == other.index_.GetLinear();
  }

  // ========== Range-based For Loop Support ==========

  /// @brief Begin iterator (for range-based loops)
  /// @return Iterator at the beginning
  constexpr MIterator begin() const {
    MIterator it(*this);
    it.Reset();
    return it;
  }

  /// @brief End iterator (for range-based loops)
  /// @return Iterator at the end
  constexpr MIterator end() const {
    MIterator it(*this);
    it.index_.SetLinear(it.limit_);
    return it;
  }

 private:
  Index index_;
  int limit_;
};

// ============================================================================
// Type Aliases
// ============================================================================

// Helper template to generate MShape with N dynamic extents
namespace details {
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

// template <int Rank, int... Extents>
// struct DIndexAlias {
//   using Type = typename DIndexAlias<Rank - 1, kDynamicExtent,
//   Extents...>::Type;
// };

// template <int... Extents>
// struct DIndexAlias<0, Extents...> {
//   using Type = MIndex<MShape<Extents...>, LayoutLeft>;
// };

// template <int Rank, int... Extents>
// struct DIteratorAlias {
//   using Type =
//       typename DIteratorAlias<Rank - 1, kDynamicExtent, Extents...>::Type;
// };

// template <int... Extents>
// struct DIteratorAlias<0, Extents...> {
//   using Type = MIterator<MShape<Extents...>, LayoutLeft>;
// };
}  // namespace details

/// @brief Generic dynamic-size index with arbitrary rank
/// @tparam Rank Number of dimensions (rank of the index)
///
/// @par Usage:
/// @code
/// DIndex<1> idx1(10);                      // 1D index (10 elements)
/// DIndex<2> idx2(3, 4);                    // 2D index (3x4 array)
/// DIndex<3> idx3(2, 3, 4);                 // 3D index (2x3x4 array)
/// idx2.SetMulti(1, 2);
/// int linear = idx2.GetLinear();
/// @endcode
template <int Rank>
using DIndex =
    typename details::DIndexAlias<repeat_int_t<kDynamicExtent, Rank>>::Type;

/// @brief Generic static-size index with arbitrary extents
/// @tparam Extents Extents of each dimension
///
/// @par Usage:
/// @code
/// SIndex<10> idx1(MShape<10>{});           // 1D index (10 elements)
/// SIndex<3, 4> idx2(MShape<3, 4>{});       // 2D index (3x4 array)
/// SIndex<2, 3, 4> idx3(MShape<2, 3, 4>{}); // 3D index (2x3x4 array)
/// idx2.SetMulti(1, 2);
/// int linear = idx2.GetLinear();
/// @endcode
template <int... Extents>
using SIndex = MIndex<MShape<Extents...>, LayoutLeft>;

/// @brief Generic dynamic-size iterator with arbitrary rank
/// @tparam Rank Number of dimensions (rank of the iterator)
///
/// @par Usage:
/// @code
/// DIterator<1> it1(10);                    // Iterate over 10 elements
/// DIterator<2> it2(3, 4);                  // Iterate over 3x4 array
/// DIterator<3> it3(2, 3, 4);               // Iterate over 2x3x4 array
/// while (!it2.IsExhausted()) {
///   int i = it2[0], j = it2[1];
///   ++it2;
/// }
/// @endcode
template <int Rank>
using DIterator =
    typename details::DIteratorAlias<repeat_int_t<kDynamicExtent, Rank>>::Type;

/// @brief Generic static-size iterator with arbitrary extents
/// @tparam Extents Extents of each dimension
///
/// @par Usage:
/// @code
/// SIterator<10> it1(MShape<10>{});         // Iterate over 10 elements
/// SIterator<3, 4> it2(MShape<3, 4>{});     // Iterate over 3x4 array
/// SIterator<2, 3, 4> it3(MShape<2, 3, 4>{}); // Iterate over 2x3x4 array
/// while (!it2.IsExhausted()) {
///   int i = it2[0], j = it2[1];
///   ++it2;
/// }
/// @endcode
template <int... Extents>
using SIterator = MIterator<MShape<Extents...>, LayoutLeft>;

}  // namespace mdecpp

#endif  // MDECPP_MINDEX_H_
