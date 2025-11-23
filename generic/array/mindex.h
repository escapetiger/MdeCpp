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

#include <cstddef>
#include <type_traits>
#include <initializer_list>
#include <utility>

#include "generic/core/error.h"
#include "generic/core/typedefs.h"
#include "generic/core/concepts.h"
#include "generic/array/mshape.h"
#include "generic/array/mlayout.h"

namespace mdecpp {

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
/// int linear = idx.GetOffset();  // 7
///
/// idx.SetOffset(5);
/// int i = idx[0], j = idx[1];    // (2, 1)
/// @endcode
template <typename Shape, typename Layout>
class MIndex {
 public:
  using MapType = typename Layout::template Map<Shape>;

  static constexpr int GetRank() { return Shape::GetRank(); }
  static constexpr int GetNDims() { return Shape::GetNDims(); }

  // ========== Construction ==========

  /// @brief Default constructor - initializes to (0, 0, ...)
  constexpr MIndex() : map_(), offset_(0) {
    for (int i = 0; i < GetNDims(); ++i) {
      multi_index_[i] = 0;
    }
  }

  /// @brief Construct from layout map (PRIMARY CONSTRUCTOR)
  constexpr explicit MIndex(const MapType& map) : map_(map), offset_(0) {
    for (int i = 0; i < GetNDims(); ++i) {
      multi_index_[i] = 0;
    }
  }

  /// @brief Construct from shape (convenience, LayoutLeft/LayoutRight only)
  template <typename L = Layout>
    requires NonStrideLayout<L>
  constexpr explicit MIndex(const Shape& shape) : MIndex(MapType(shape)) {}

  /// @brief Construct from variadic extents (convenience, dynamic shapes only)
  template <Integral... Extents>
    requires(sizeof...(Extents) == GetRank() && NonStrideLayout<Layout>)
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

  /// @brief Get memory offset
  /// @return Memory offset
  constexpr int GetOffset() const { return offset_; }

  /// @brief Get multi-dimensional indices as array
  /// @return Multi-dimensional index array
  constexpr int* GetMultiIndex() { return multi_index_; }
  constexpr const int* GetMultiIndex() const { return multi_index_; }

  /// @brief Get multi-dimensional index at dimension dim
  /// @param dim Dimension index (0 to GetRank()-1)
  /// @return Multi-dimensional index at dimension dim
  constexpr int operator[](int dim) const {
    MDECPP_ASSERT(dim >= 0 && dim < GetNDims(),
                  "Dimension index out of bounds");
    return multi_index_[dim];
  }

  // ========== Mutators ==========

  /// @brief Set from memory offset
  /// @param offset Memory offset
  /// @param sync Whether to synchronize multi-dimensional indices
  constexpr void SetOffset(int offset, bool sync = true) {
    MDECPP_ASSERT(!sync || (offset >= 0 && offset <= GetSize()),
                  "Memory offset out of bounds");
    offset_ = offset;
    if (sync && offset < GetSize()) {
      map_.Unfold(offset, multi_index_);
    }
  }

  /// @brief Set from index tuple
  /// @tparam Indices Variadic index types
  /// @param indices Integral indices
  template <Integral... Indices>
  constexpr void SetMultiIndex(Indices... indices) {
    MDECPP_STATIC_ASSERT(sizeof...(indices) == GetNDims(),
                         "Index count mismatch");
    SetMultiIndexImpl(0, indices...);
    offset_ = VariadicFold();
  }

  /// @brief Set from multi-index
  /// @param index Multi-dimensional index array
  /// @param sync Whether to synchronize memory offset
  constexpr void SetMultiIndex(const int* index, bool sync = true) {
    for (int i = 0; i < GetNDims(); ++i) {
      multi_index_[i] = index[i];
    }
    if (sync) {
      offset_ = map_.Fold(multi_index_);
    }
  }

 private:
  // Grant MIterator access to private members for efficient iteration
  template <typename, typename>
  friend class MIterator;
  MapType map_;                  ///< Layout map (shape + strides + logic)
  int offset_;                   ///< Current memory offset
  int multi_index_[GetNDims()];  ///< Current multi-dimensional indices

  // Helper: Set single multi-dimensional index
  template <typename Idx>
  constexpr void SetMultiIndexImpl(int dim, Idx idx) {
    MDECPP_ASSERT(
        static_cast<int>(idx) >= 0 && static_cast<int>(idx) < GetExtent(dim),
        "Multi-dimensional index out of bounds");
    multi_index_[dim] = static_cast<int>(idx);
  }

  // Helper: Set multiple multi-dimensional indices
  template <typename First, typename... Rest>
  constexpr void SetMultiIndexImpl(int dim, First first, Rest... rest) {
    MDECPP_ASSERT(static_cast<int>(first) >= 0 &&
                      static_cast<int>(first) < GetExtent(dim),
                  "Multi-dimensional index out of bounds");
    multi_index_[dim] = static_cast<int>(first);
    SetMultiIndexImpl(dim + 1, rest...);
  }

  // Helper: Compute offset from multi-index
  constexpr int VariadicFold() const {
    return VariadicFoldImpl(std::make_index_sequence<GetNDims()>{});
  }
  template <std::size_t... Is>
  constexpr int VariadicFoldImpl(std::index_sequence<Is...>) const {
    return map_(multi_index_[Is]...);
  }
};

}  // namespace mdecpp

#endif  // MDECPP_MINDEX_H_
