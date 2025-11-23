// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/mshape.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MSHAPE_H_
#define MDECPP_MSHAPE_H_

#include <initializer_list>

#include "generic/core/error.h"
#include "generic/core/typedefs.h"
#include "generic/core/concepts.h"

namespace mdecpp {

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
    if constexpr (sizeof...(Extents) == 0) {
      return 0;  // Rank-0 shape has no dynamic extents
    } else {
      return ((Extents == kDynamicExtent ? 1 : 0) + ...);
    }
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
  template <Integral... DExtents>
    requires(sizeof...(DExtents) == GetDynamicRank())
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
    if constexpr (GetRank() == 0) {
      return 1;  // Rank-0 shape: scalar with size 1
    } else {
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

/// @brief Implementation details for shape manipulations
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
struct TransposeShapeImpl;

template <int... Extents, size_t... Is>
struct TransposeShapeImpl<MShape<Extents...>, std::index_sequence<Is...>> {
  using Type =
      MShape<NthExtent<sizeof...(Extents) - 1 - Is, Extents...>::kValue...>;
};

/// @brief Permute shape extents at compile time
template <typename S, typename Indices>
struct PermuteShapeImpl;

template <int... Extents, size_t... Is>
struct PermuteShapeImpl<MShape<Extents...>, std::index_sequence<Is...>> {
  using Type = MShape<NthExtent<Is, Extents...>::kValue...>;
};

}  // namespace details

/// @brief Reverse shape dimensions at compile time
template <typename Shape>
using TransposedShape = typename details::TransposeShapeImpl<
    Shape, std::make_index_sequence<Shape::GetRank()>>::Type;

/// @brief Permute shape dimensions at compile time
template <typename Shape, size_t... Is>
using PermutedShape =
    typename details::PermuteShapeImpl<Shape, std::index_sequence<Is...>>::Type;

/// @brief Create a reversed shape object
template <typename Shape>
inline TransposedShape<Shape> CreateReverseShape(const Shape& shape) {
  if constexpr (Shape::IsStatic()) {
    return TransposedShape<Shape>{};
  } else {
    constexpr int kRank = Shape::GetRank();
    TransposedShape<Shape> rev_shape;
    for (int i = 0; i < kRank; ++i) {
      rev_shape.GetExtents()[i] = shape.GetExtent(kRank - 1 - i);
    }
    return rev_shape;
  }
}

/// @brief Create a permuted shape object
template <typename Shape, size_t... Is>
inline PermutedShape<Shape, Is...> CreatePermuteShape(const Shape& shape) {
  if constexpr (Shape::IsStatic()) {
    return PermutedShape<Shape, Is...>{};
  } else {
    PermutedShape<Shape, Is...> perm_shape;
    constexpr int kRank = Shape::GetRank();
    constexpr size_t perm_indices[] = {Is...};
    for (int i = 0; i < kRank; ++i) {
      perm_shape.GetExtents()[i] = shape.GetExtent(perm_indices[i]);
    }
    return perm_shape;
  }
}

}  // namespace mdecpp

#endif  // MDECPP_MSHAPE_H_
