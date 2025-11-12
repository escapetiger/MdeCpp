// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: generic/mspan.h
// Author: Yi Cai
// ============================================================================

#ifndef MDECPP_MSPAN_H_
#define MDECPP_MSPAN_H_

#include <cstddef>
#include <type_traits>

#include "generic/globals.h"
#include "generic/error.h"

namespace mdecpp {

template <int... Extents>
class MShape {
 public:
  static constexpr int GetRank() { return sizeof...(Extents); }

  static constexpr int GetDynamicRank() {
    return ((Extents == kDynamic ? 1 : 0) + ...);
  }

  static constexpr bool IsDynamic() { return GetDynamicRank() > 0; }

  static constexpr bool IsStatic() { return !IsDynamic(); }

  static constexpr int GetNDims() { return GetRank() > 0 ? GetRank() : 1; }

  static constexpr int GetNExtents() {
    return GetDynamicRank() > 0 ? GetDynamicRank() : 1;
  }

  constexpr MShape() = default;

  template <typename... DynExtents>
  constexpr explicit MShape(DynExtents... extents) {
    MDECPP_STATIC_ASSERT(sizeof...(DynExtents) == GetDynamicRank(),
                         "number of dynamic extents must match");
    InitExtents(0, extents...);
  }

  constexpr int GetExtent(int i) const {
    MDECPP_ASSERT(i < GetRank(), "extent index out of bounds");
    constexpr int static_extents[GetRank()] = {Extents...};
    int dynamic_idx = 0;
    for (int j = 0; j < GetRank(); ++j) {
      if (j == i) {
        return (static_extents[j] == kDynamic) ? extents_[dynamic_idx]
                                               : static_extents[j];
      }
      if (static_extents[j] == kDynamic) {
        dynamic_idx++;
      }
    }
    return 0;
  }

  constexpr int operator[](int i) const { return GetExtent(i); }

  constexpr int GetSize() const {
    int result = 1;
    for (int i = 0; i < GetRank(); ++i) {
      result *= GetExtent(i);
    }
    return result;
  }

 private:
  int extents_[GetNExtents()];

  template <typename Index>
  constexpr void InitExtents(int idx, Index head) {
    if constexpr (GetDynamicRank() > 0) {
      extents_[idx] = static_cast<int>(head);
    }
  }

  template <typename Head, typename... Tails>
  constexpr void InitExtents(int idx, Head head, Tails... tails) {
    if constexpr (GetDynamicRank() > 0) {
      extents_[idx] = static_cast<int>(head);
      InitExtents(idx + 1, tails...);
    }
  }
};

struct LayoutLeft {
  template <typename Shape>
  class Map {
   public:
    constexpr Map() = default;
    constexpr explicit Map(const Shape& shape) : shape_(shape) {
      ComputeStrides();
    }

    constexpr const Shape& GetShape() const { return shape_; }

    template <typename... Indices>
    constexpr int operator()(Indices... indices) const {
      MDECPP_STATIC_ASSERT(sizeof...(indices) == Shape::GetRank(),
                           "index count mismatch");
      return ComputeOffset(0, indices...);
    }

    constexpr int GetStride(int i) const {
      MDECPP_ASSERT(i < Shape::GetRank(), "stride index out of bounds");
      return strides_[i];
    }

    constexpr int GetRequiredSize() const { return shape_.GetSize(); }

   private:
    Shape shape_;
    int strides_[Shape::GetNDims()];

    constexpr void ComputeStrides() {
      if constexpr (Shape::GetRank() > 0) {
        strides_[0] = 1;
        for (int i = 1; i < Shape::GetRank(); ++i) {
          strides_[i] = strides_[i - 1] * shape_.GetExtent(i - 1);
        }
      }
    }

    template <typename Index>
    constexpr int ComputeOffset(int dim, Index idx) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim];
    }

    template <typename Index, typename... Indices>
    constexpr int ComputeOffset(int dim, Index idx, Indices... rest) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim] +
             ComputeOffset(dim + 1, rest...);
    }
  };
};

struct LayoutRight {
  template <typename Shape>
  class Map {
   public:
    constexpr Map() = default;
    constexpr explicit Map(const Shape& shape) : shape_(shape) {
      ComputeStrides();
    }

    constexpr const Shape& GetShape() const { return shape_; }

    template <typename... Indices>
    constexpr int operator()(Indices... indices) const {
      MDECPP_STATIC_ASSERT(sizeof...(indices) == Shape::GetRank(),
                           "index count mismatch");
      return ComputeOffset(0, indices...);
    }

    constexpr int GetStride(int i) const {
      MDECPP_ASSERT(i < Shape::GetRank(), "stride index out of bounds");
      return strides_[i];
    }

    constexpr int GetRequiredSize() const { return shape_.GetSize(); }

   private:
    Shape shape_;
    int strides_[Shape::GetNDims()];

    constexpr void ComputeStrides() {
      if constexpr (Shape::GetRank() > 0) {
        const int rank = Shape::GetRank();
        strides_[rank - 1] = 1;
        for (int i = rank - 1; i > 0; --i) {
          strides_[i - 1] = strides_[i] * shape_.GetExtent(i);
        }
      }
    }

    template <typename Index>
    constexpr int ComputeOffset(int dim, Index idx) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim];
    }

    template <typename Index, typename... Indices>
    constexpr int ComputeOffset(int dim, Index idx, Indices... rest) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim] +
             ComputeOffset(dim + 1, rest...);
    }
  };
};

struct LayoutStride {
  template <typename Shape>
  class Map {
   public:
    constexpr Map() = default;

    template <typename Strides>
    constexpr Map(const Shape& shape, const Strides& strides) : shape_(shape) {
      MDECPP_ASSERT(strides.GetSize() == Shape::GetRank(),
                    "strides size must match rank");
      for (int i = 0; i < Shape::GetRank(); ++i) {
        strides_[i] = strides[i];
      }
    }

    constexpr const Shape& GetShape() const { return shape_; }

    template <typename... Indices>
    constexpr int operator()(Indices... indices) const {
      MDECPP_STATIC_ASSERT(sizeof...(indices) == Shape::GetRank(),
                           "index count mismatch");
      return ComputeOffset(0, indices...);
    }

    constexpr int GetStride(int i) const {
      MDECPP_ASSERT(i < Shape::GetRank(), "stride index out of bounds");
      return strides_[i];
    }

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

    template <typename Index>
    constexpr int ComputeOffset(int dim, Index idx) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim];
    }

    template <typename Index, typename... Indices>
    constexpr int ComputeOffset(int dim, Index idx, Indices... rest) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.GetExtent(dim),
                    "index out of bounds");
      return static_cast<int>(idx) * strides_[dim] +
             ComputeOffset(dim + 1, rest...);
    }
  };
};

template <typename Shape, typename Layout = LayoutLeft>
class MSpan {
 public:
  using Map = typename Layout::template Map<Shape>;

  static constexpr int GetRank() { return Shape::GetRank(); }

  constexpr MSpan() = default;

  constexpr explicit MSpan(const Map& map) : map_(map) {}

  constexpr explicit MSpan(const Shape& shape) : map_(shape) {}

  template <typename... Extents>
  constexpr explicit MSpan(Extents... extents) : map_(Shape(extents...)) {}

  constexpr const Shape& GetShape() const { return map_.GetShape(); }
  constexpr const Map& GetMap() const { return map_; }

  constexpr int GetExtent(int i) const { return GetShape().GetExtent(i); }
  constexpr int GetSize() const { return GetShape().GetSize(); }

  template <typename... Indices>
  constexpr int GetOffset(Indices... indices) const {
    return map_(indices...);
  }

  constexpr int GetStride(int i) const { return map_.GetStride(i); }

  constexpr int GetRequiredSize() const { return map_.GetRequiredSize(); }

 private:
  Map map_;
};

}  // namespace mdecpp

#endif  // MDECPP_MSPAN_H_
