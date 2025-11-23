// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/mlayout.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MLAYOUT_H_
#define MDECPP_MLAYOUT_H_

#include "generic/core/error.h"
#include "generic/core/typedefs.h"
#include "generic/core/concepts.h"

namespace mdecpp {

/// @brief Base class for all layout mapping policies (CRTP)
///
/// LayoutMapBase provides common functionality for all Layout::Map classes:
/// - Shape and stride storage
/// - Multi -> linear mapping
/// - Linear -> multi mapping (delegated to derived)
/// - Common query methods
///
/// @tparam Derived The derived Map class (LayoutLeft::Map, LayoutRight::Map,
/// etc.)
/// @tparam Shape The shape type
template <typename Shape, typename Derived>
class LayoutMapBase {
 public:
  /// @brief Get the rank (number of dimensions)
  /// @return Rank
  static constexpr int GetRank() { return Shape::GetRank(); }

  /// @brief Get the number of dimensions
  /// @return Number of dimensions
  static constexpr int GetNDims() { return Shape::GetNDims(); }

  // ========== Shape Accessors ==========

  /// @brief Get the shape object
  /// @return Shape object
  constexpr const Shape& GetShape() const { return shape_; }

  /// @brief Get extent in dimension dim
  /// @param dim Dimension index (0 to GetRank()-1)
  constexpr int GetExtent(int dim) const {
    MDECPP_ASSERT(dim < GetRank(), "Dimension index out of bounds");
    return shape_.GetExtent(dim);
  }

  /// @brief Get total size (product of all extents)
  /// @return Total size
  constexpr int GetSize() const { return shape_.GetSize(); }

  // ========== Stride Accessors ==========

  /// @brief Get stride in dimension dim
  /// @param dim Dimension index (0 to GetRank()-1)
  /// @return Stride in dimension dim
  constexpr int GetStride(int dim) const {
    MDECPP_ASSERT(dim < GetRank(), "Dimension index out of bounds");
    return strides_[dim];
  }

  /// @brief Get all strides as array
  /// @return Stride array
  constexpr const int* GetStrides() const { return strides_; }

  // ========== Multi → Linear Mapping ==========

  /// @brief Fold index tuple to linear offset
  /// @tparam Indices Variadic index types
  /// @param indices Integral indices
  /// @return Linear memory offset
  template <Integral... Indices>
  constexpr int operator()(Indices... indices) const {
    MDECPP_STATIC_ASSERT(sizeof...(indices) == GetRank(),
                         "Index count mismatch");
    return ComputeOffsetImpl(0, indices...);
  }

  /// @brief Fold multi-index to linear offset
  /// @param index Multi-dimensional index array
  /// @return Linear memory offset
  constexpr int Fold(const int* index) const {
    return FoldImpl(std::make_index_sequence<GetRank()>{}, index);
  }

  // ========== Offset → Multi Mapping (delegated to derived) ==========

  /// @brief Convert memory offset to multi-dimensional indices (Unfold offset
  /// to multi-dimensional indices)
  ///
  /// @param offset Memory offset in iteration order
  /// @param index Output array for multi-dimensional indices
  constexpr void Unfold(int offset, int* index) const {
    MDECPP_ASSERT(offset >= 0 && offset <= GetSize(),
                  "Memory offset out of bounds");
    if (offset < GetSize()) {
      static_cast<const Derived*>(this)->UnfoldImpl(offset, index);
    }
  }

  // ========== Required Size (delegated to derived) ==========

  /// @brief Get required memory size for this layout
  /// @return Required memory size
  constexpr int GetRequiredSize() const {
    return static_cast<const Derived*>(this)->GetRequiredSizeImpl();
  }

  // ========== Layout Properties (delegated to derived) ==========

  /// @brief Check if layout represents contiguous memory
  /// @return True if contiguous, false otherwise
  constexpr bool IsContiguous() const {
    return static_cast<const Derived*>(this)->IsContiguousImpl();
  }

 protected:
  Shape shape_;              ///< Multi-dimensional shape
  int strides_[GetNDims()];  ///< Stride for each dimension

  // Allow derived classes to construct
  constexpr LayoutMapBase() = default;
  constexpr explicit LayoutMapBase(const Shape& shape) : shape_(shape) {}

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
  constexpr int FoldImpl(std::index_sequence<Is...>, const int* indices) const {
    if constexpr (sizeof...(Is) == 0) {
      return 0;  // Rank-0 (scalar): always offset 0
    } else {
      return ((indices[Is] * strides_[Is]) + ...);
    }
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
  class Map : public LayoutMapBase<Shape, Map<Shape>> {
   private:
    using Base = LayoutMapBase<Shape, Map<Shape>>;
    friend Base;

   public:
    /// @brief Default constructor
    constexpr Map() : Base() { ComputeStrides(); }

    /// @brief Construct from shape
    /// @param shape Multi-dimensional shape
    constexpr explicit Map(const Shape& shape) : Base(shape) {
      ComputeStrides();
    }

    /// @brief Construct from shape and strides
    /// @param shape Multi-dimensional shape
    /// @param strides User-provided strides (ignored)
    constexpr Map(const Shape& shape, const int* strides) : Base(shape) {
      ComputeStrides();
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

    /// @brief Convert memory offset to multi-dimensional (column-major)
    constexpr void UnfoldImpl(int offset, int* multi_idx) const {
      int tmp = offset;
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
  class Map : public LayoutMapBase<Shape, Map<Shape>> {
   private:
    using Base = LayoutMapBase<Shape, Map<Shape>>;
    friend Base;

   public:
    /// @brief Default constructor
    constexpr Map() : Base() { ComputeStrides(); }

    /// @brief Construct from shape
    /// @param shape Multi-dimensional shape
    constexpr explicit Map(const Shape& shape) : Base(shape) {
      ComputeStrides();
    }

    /// @brief Construct from shape and strides
    /// @param shape Multi-dimensional shape
    /// @param strides User-provided strides (ignored)
    constexpr Map(const Shape& shape, const int* strides) : Base(shape) {
      ComputeStrides();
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

    /// @brief Convert memory offset to multi-dimensional (row-major)
    constexpr void UnfoldImpl(int offset, int* multi_idx) const {
      int tmp = offset;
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
  class Map : public LayoutMapBase<Shape, Map<Shape>> {
   private:
    using Base = LayoutMapBase<Shape, Map<Shape>>;
    friend Base;

   public:
    /// @brief Default constructor
    constexpr Map() : Base() {}

    /// @brief Construct from shape and user-provided strides
    /// @param shape Multi-dimensional shape
    /// @param strides User-provided strides
    constexpr Map(const Shape& shape, const int* strides) : Base(shape) {
      for (int i = 0; i < Base::GetRank(); ++i) {
        this->strides_[i] = strides[i];
      }
    }

   private:
    using Base::shape_;
    using Base::strides_;

    /// @brief Convert memory offset to multi-dimensional (canonical
    /// column-major)
    constexpr void UnfoldImpl(int offset, int* index) const {
      // Use canonical column-major iteration order
      int tmp = offset;
      for (int i = 0; i < Base::GetRank(); ++i) {
        index[i] = tmp % shape_.GetExtent(i);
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

}  // namespace mdecpp

#endif  // MDECPP_MLAYOUT_H_
