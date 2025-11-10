// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/mspan.h
// Author: Yi Cai
// ============================================================================

#ifndef ALGEBRA_MSPAN_H_
#define ALGEBRA_MSPAN_H_

#include <cstddef>
#include <type_traits>

#include "generic/error.h"

namespace mdecpp {

constexpr int kDynamicExtent = -1;

template <int... Extents>
class Shape {
 public:
  static constexpr int Rank() { return sizeof...(Extents); }
  static constexpr int DynamicRank() {
    return ((Extents == kDynamicExtent ? 1 : 0) + ...);
  }

  static constexpr int kNDims = Rank() > 0 ? Rank() : 1;
  static constexpr int kNExts = DynamicRank() > 0 ? DynamicRank() : 1;

  constexpr Shape() = default;

  template <typename... Exts>
  constexpr explicit Shape(Exts... exts) {
    static_assert(sizeof...(Exts) == DynamicRank());
    InitExtents(0, exts...);
  }

  constexpr int Extent(int r) const {
    MDECPP_ASSERT(r < Rank(), "extent index out of bounds");
    return GetExtent(r);
  }

  constexpr int Size() const {
    int result = 1;
    for (int i = 0; i < Rank(); ++i) {
      result *= Extent(i);
    }
    return result;
  }

 private:
  int extents_[kNExts];

  template <typename Index>
  constexpr void InitExtents(int idx, Index ext) {
    if constexpr (DynamicRank() > 0) {
      extents_[idx] = static_cast<int>(ext);
    }
  }

  template <typename Head, typename... Tails>
  constexpr void InitExtents(int idx, Head ext, Tails... rest) {
    if constexpr (DynamicRank() > 0) {
      extents_[idx] = static_cast<int>(ext);
      InitExtents(idx + 1, rest...);
    }
  }

  constexpr int GetExtent(int r) const {
    constexpr int extents[Rank()] = {Extents...};
    int dynamic_idx = 0;
    for (int i = 0; i < Rank(); ++i) {
      if (i == r) {
        return (extents[i] == kDynamicExtent) ? extents_[dynamic_idx]
                                              : extents[i];
      }
      if (extents[i] == kDynamicExtent) {
        dynamic_idx++;
      }
    }
    return 0;
  }
};

struct LayoutLeft {
  template <typename ShapeType>
  class Mapping {
   public:
    using shape_type = ShapeType;

    constexpr Mapping() = default;
    constexpr explicit Mapping(const shape_type& shape) : shape_(shape) {
      ComputeStrides();
    }

    constexpr const shape_type& Shape() const { return shape_; }

    template <typename... Indices>
    constexpr int operator()(Indices... indices) const {
      static_assert(sizeof...(indices) == shape_type::Rank());
      return ComputeOffset(0, indices...);
    }

    constexpr int Stride(int r) const {
      MDECPP_ASSERT(r < shape_type::Rank(), "stride index out of bounds");
      return strides_[r];
    }

    constexpr int RequiredSpanSize() const { return shape_.Size(); }

   private:
    shape_type shape_;
    int strides_[shape_type::kNDims];

    constexpr void ComputeStrides() {
      if constexpr (shape_type::Rank() > 0) {
        strides_[0] = 1;
        for (int i = 1; i < shape_type::Rank(); ++i) {
          strides_[i] = strides_[i - 1] * shape_.Extent(i - 1);
        }
      }
    }

    template <typename Index>
    constexpr int ComputeOffset(int dim, Index idx) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.Extent(dim),
                 "index out of bounds");
      return static_cast<int>(idx) * strides_[dim];
    }

    template <typename Index, typename... Indices>
    constexpr int ComputeOffset(int dim, Index idx, Indices... rest) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.Extent(dim),
                 "index out of bounds");
      return static_cast<int>(idx) * strides_[dim] +
             ComputeOffset(dim + 1, rest...);
    }
  };
};

struct LayoutRight {
  template <typename ShapeType>
  class Mapping {
   public:
    using shape_type = ShapeType;

    constexpr Mapping() = default;
    constexpr explicit Mapping(const shape_type& shape) : shape_(shape) {
      ComputeStrides();
    }

    constexpr const shape_type& Shape() const { return shape_; }

    template <typename... Indices>
    constexpr int operator()(Indices... indices) const {
      static_assert(sizeof...(indices) == shape_type::Rank());
      return ComputeOffset(0, indices...);
    }

    constexpr int Stride(int r) const {
      MDECPP_ASSERT(r < shape_type::Rank(), "stride index out of bounds");
      return strides_[r];
    }

    constexpr int RequiredSpanSize() const { return shape_.Size(); }

   private:
    shape_type shape_;
    int strides_[shape_type::kNDims];

    constexpr void ComputeStrides() {
      if constexpr (shape_type::Rank() > 0) {
        const int rank = shape_type::Rank();
        strides_[rank - 1] = 1;
        for (int i = rank - 1; i > 0; --i) {
          strides_[i - 1] = strides_[i] * shape_.Extent(i);
        }
      }
    }

    template <typename Index>
    constexpr int ComputeOffset(int dim, Index idx) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.Extent(dim),
                 "index out of bounds");
      return static_cast<int>(idx) * strides_[dim];
    }

    template <typename Index, typename... Indices>
    constexpr int ComputeOffset(int dim, Index idx, Indices... rest) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.Extent(dim),
                 "index out of bounds");
      return static_cast<int>(idx) * strides_[dim] +
             ComputeOffset(dim + 1, rest...);
    }
  };
};

struct LayoutStride {
  template <typename ShapeType>
  class Mapping {
   public:
    using shape_type = ShapeType;

    constexpr Mapping() = default;

    template <typename Strides>
    constexpr Mapping(const shape_type& shape, const Strides& strides)
        : shape_(shape) {
      MDECPP_ASSERT(strides.size() == shape_type::Rank(),
                 "strides size must match rank");
      for (int i = 0; i < shape_type::Rank(); ++i) {
        strides_[i] = strides[i];
      }
    }

    constexpr const shape_type& Shape() const { return shape_; }

    template <typename... Indices>
    constexpr int operator()(Indices... indices) const {
      static_assert(sizeof...(indices) == shape_type::Rank());
      return ComputeOffset(0, indices...);
    }

    constexpr int Stride(int r) const {
      MDECPP_ASSERT(r < shape_type::Rank(), "stride index out of bounds");
      return strides_[r];
    }

    constexpr int RequiredSpanSize() const {
      int max_offset = 0;
      for (int i = 0; i < shape_type::Rank(); ++i) {
        if (shape_.Extent(i) > 1) {
          max_offset += (shape_.Extent(i) - 1) * strides_[i];
        }
      }
      return max_offset + 1;
    }

   private:
    shape_type shape_;
    int strides_[shape_type::kNDims];

    template <typename Index>
    constexpr int ComputeOffset(int dim, Index idx) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.Extent(dim),
                 "index out of bounds");
      return static_cast<int>(idx) * strides_[dim];
    }

    template <typename Index, typename... Indices>
    constexpr int ComputeOffset(int dim, Index idx, Indices... rest) const {
      MDECPP_ASSERT(static_cast<int>(idx) < shape_.Extent(dim),
                 "index out of bounds");
      return static_cast<int>(idx) * strides_[dim] +
             ComputeOffset(dim + 1, rest...);
    }
  };
};

template <typename ShapeType, typename LayoutPolicy = LayoutLeft>
class MSpan {
 public:
  using size_type = int;
  using shape_type = ShapeType;
  using layout_type = LayoutPolicy;
  using mapping_type = typename LayoutPolicy::template Mapping<ShapeType>;

  static constexpr int Rank() { return shape_type::Rank(); }

  constexpr MSpan() = default;

  constexpr explicit MSpan(const mapping_type& map) : map_(map) {}

  constexpr explicit MSpan(const shape_type& shape) : map_(shape) {}

  template <typename... Extents>
  constexpr explicit MSpan(Extents... exts) : map_(shape_type(exts...)) {}

  constexpr const shape_type& Shape() const { return map_.Shape(); }
  constexpr const mapping_type& Mapping() const { return map_; }

  constexpr size_type Extent(int r) const { return Shape().Extent(r); }
  constexpr size_type Size() const { return Shape().Size(); }

  template <typename... Indices>
  constexpr size_type Offset(Indices... indices) const {
    return map_(indices...);
  }

  constexpr size_type Stride(int r) const { return map_.Stride(r); }

  constexpr size_type RequiredSpanSize() const {
    return map_.RequiredSpanSize();
  }

 private:
  mapping_type map_;
};

}  // namespace mdecpp

#endif  // ALGEBRA_MSPAN_H_
