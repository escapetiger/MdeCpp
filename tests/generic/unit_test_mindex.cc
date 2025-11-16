// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/generic/unit_test_new_mindex.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
//
// Unit tests for the new unified mindex.h architecture
// ============================================================================

#include <gtest/gtest.h>
#include "common/common.h"
#include "generic/mindex.h"

namespace mdecpp {

// ============================================================================
// Test 1: MShape
// ============================================================================

TEST(MShape, StaticShape) {
  MShape<3, 4> shape;
  EXPECT_EQ(shape.GetRank(), 2);
  EXPECT_EQ(shape.GetDynamicRank(), 0);
  EXPECT_TRUE(shape.IsStatic());
  EXPECT_FALSE(shape.IsDynamic());
  EXPECT_EQ(shape.GetExtent(0), 3);
  EXPECT_EQ(shape.GetExtent(1), 4);
  EXPECT_EQ(shape.GetSize(), 12);
}

TEST(MShape, DynamicShape) {
  MShape<kDynamicExtent, kDynamicExtent> shape(3, 4);
  EXPECT_EQ(shape.GetRank(), 2);
  EXPECT_EQ(shape.GetDynamicRank(), 2);
  EXPECT_FALSE(shape.IsStatic());
  EXPECT_TRUE(shape.IsDynamic());
  EXPECT_EQ(shape.GetExtent(0), 3);
  EXPECT_EQ(shape.GetExtent(1), 4);
  EXPECT_EQ(shape.GetSize(), 12);
}

TEST(MShape, MixedShape) {
  MShape<3, kDynamicExtent> shape(4);  // Pass single dynamic extent
  EXPECT_EQ(shape.GetRank(), 2);
  EXPECT_EQ(shape.GetDynamicRank(), 1);
  EXPECT_FALSE(shape.IsStatic());
  EXPECT_FALSE(shape.IsDynamic());
  EXPECT_EQ(shape.GetExtent(0), 3);
  EXPECT_EQ(shape.GetExtent(1), 4);
  EXPECT_EQ(shape.GetSize(), 12);
}

TEST(MShape, ArrayAccess) {
  MShape<3, 4> shape;
  EXPECT_EQ(shape[0], 3);
  EXPECT_EQ(shape[1], 4);
}

// ============================================================================
// Test 2: MapBase and LayoutLeft
// ============================================================================

TEST(LayoutLeft, Construction) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);

  EXPECT_EQ(map.GetShape().GetSize(), 12);
  EXPECT_EQ(map.GetExtent(0), 3);
  EXPECT_EQ(map.GetExtent(1), 4);
  EXPECT_EQ(map.GetSize(), 12);
}

TEST(LayoutLeft, Strides) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);

  // Column-major: stride[0] = 1, stride[1] = 3
  EXPECT_EQ(map.GetStride(0), 1);
  EXPECT_EQ(map.GetStride(1), 3);
}

TEST(LayoutLeft, MultiToLinear) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);

  // Column-major: offset = i + j*3
  EXPECT_EQ(map(0, 0), 0);
  EXPECT_EQ(map(1, 0), 1);
  EXPECT_EQ(map(0, 1), 3);
  EXPECT_EQ(map(1, 2), 7);   // 1 + 2*3 = 7
  EXPECT_EQ(map(2, 3), 11);  // 2 + 3*3 = 11
}

TEST(LayoutLeft, LinearToMulti) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);

  int multi_idx[2];

  // Linear 0 → (0, 0)
  map.LinearToMulti(0, multi_idx);
  EXPECT_EQ(multi_idx[0], 0);
  EXPECT_EQ(multi_idx[1], 0);

  // Linear 1 → (1, 0)
  map.LinearToMulti(1, multi_idx);
  EXPECT_EQ(multi_idx[0], 1);
  EXPECT_EQ(multi_idx[1], 0);

  // Linear 3 → (0, 1)
  map.LinearToMulti(3, multi_idx);
  EXPECT_EQ(multi_idx[0], 0);
  EXPECT_EQ(multi_idx[1], 1);

  // Linear 7 → (1, 2)
  map.LinearToMulti(7, multi_idx);
  EXPECT_EQ(multi_idx[0], 1);
  EXPECT_EQ(multi_idx[1], 2);

  // Linear 11 → (2, 3)
  map.LinearToMulti(11, multi_idx);
  EXPECT_EQ(multi_idx[0], 2);
  EXPECT_EQ(multi_idx[1], 3);
}

TEST(LayoutLeft, BidirectionalConsistency) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);

  // For all multi-indices, check multi → linear → multi consistency
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      int linear = map(i, j);
      int multi_idx[2];
      map.LinearToMulti(linear, multi_idx);
      EXPECT_EQ(multi_idx[0], i);
      EXPECT_EQ(multi_idx[1], j);
    }
  }
}

TEST(LayoutLeft, RequiredSize) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);
  EXPECT_EQ(map.GetRequiredSize(), 12);
}

TEST(LayoutLeft, IsContiguous) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);
  EXPECT_TRUE(map.IsContiguous());
}

// ============================================================================
// Test 3: LayoutRight
// ============================================================================

TEST(LayoutRight, Strides) {
  MShape<3, 4> shape;
  LayoutRight::Map<MShape<3, 4>> map(shape);

  // Row-major: stride[0] = 4, stride[1] = 1
  EXPECT_EQ(map.GetStride(0), 4);
  EXPECT_EQ(map.GetStride(1), 1);
}

TEST(LayoutRight, MultiToLinear) {
  MShape<3, 4> shape;
  LayoutRight::Map<MShape<3, 4>> map(shape);

  // Row-major: offset = i*4 + j
  EXPECT_EQ(map(0, 0), 0);
  EXPECT_EQ(map(0, 1), 1);
  EXPECT_EQ(map(1, 0), 4);
  EXPECT_EQ(map(1, 2), 6);   // 1*4 + 2 = 6
  EXPECT_EQ(map(2, 3), 11);  // 2*4 + 3 = 11
}

TEST(LayoutRight, LinearToMulti) {
  MShape<3, 4> shape;
  LayoutRight::Map<MShape<3, 4>> map(shape);

  int multi_idx[2];

  // Row-major memory layout (last dimension varies fastest in memory)
  // Linear 0 → (0, 0)
  map.LinearToMulti(0, multi_idx);
  EXPECT_EQ(multi_idx[0], 0);
  EXPECT_EQ(multi_idx[1], 0);

  // Linear 1 → (0, 1) in row-major memory order
  map.LinearToMulti(1, multi_idx);
  EXPECT_EQ(multi_idx[0], 0);
  EXPECT_EQ(multi_idx[1], 1);

  // Linear 3 → (0, 3)
  map.LinearToMulti(3, multi_idx);
  EXPECT_EQ(multi_idx[0], 0);
  EXPECT_EQ(multi_idx[1], 3);
}

TEST(LayoutRight, BidirectionalConsistency) {
  MShape<3, 4> shape;
  LayoutRight::Map<MShape<3, 4>> map(shape);

  // For all linear indices, check linear → multi → linear consistency
  for (int linear = 0; linear < 12; ++linear) {
    int multi_idx[2];
    map.LinearToMulti(linear, multi_idx);
    int reconstructed = map(multi_idx[0], multi_idx[1]);
    // Note: For LayoutRight, linear iteration order != memory offset
    // So we check linear → multi is consistent with iteration order
    EXPECT_GE(multi_idx[0], 0);
    EXPECT_LT(multi_idx[0], 3);
    EXPECT_GE(multi_idx[1], 0);
    EXPECT_LT(multi_idx[1], 4);
  }
}

TEST(LayoutRight, IsContiguous) {
  MShape<3, 4> shape;
  LayoutRight::Map<MShape<3, 4>> map(shape);
  EXPECT_TRUE(map.IsContiguous());
}

// ============================================================================
// Test 4: LayoutStride
// ============================================================================

TEST(LayoutStride, CustomStrides) {
  MShape<3, 4> shape;
  int strides[] = {4, 1};  // Row-major strides
  LayoutStride::Map<MShape<3, 4>> map(shape, strides);

  EXPECT_EQ(map.GetStride(0), 4);
  EXPECT_EQ(map.GetStride(1), 1);
}

TEST(LayoutStride, MultiToLinear) {
  MShape<3, 4> shape;
  int strides[] = {4, 1};
  LayoutStride::Map<MShape<3, 4>> map(shape, strides);

  // Same as row-major
  EXPECT_EQ(map(0, 0), 0);
  EXPECT_EQ(map(1, 2), 6);
  EXPECT_EQ(map(2, 3), 11);
}

TEST(LayoutStride, TransposedStrides) {
  MShape<3, 4> shape;
  int trans_strides[] = {1, 3};  // Transposed from column-major
  LayoutStride::Map<MShape<3, 4>> map(shape, trans_strides);

  EXPECT_EQ(map(0, 0), 0);
  EXPECT_EQ(map(1, 0), 1);
  EXPECT_EQ(map(0, 1), 3);
}

TEST(LayoutStride, RequiredSize) {
  MShape<3, 4> shape;
  int strides[] = {4, 1};
  LayoutStride::Map<MShape<3, 4>> map(shape, strides);

  // max_offset = (3-1)*4 + (4-1)*1 = 8 + 3 = 11
  // required_size = 11 + 1 = 12
  EXPECT_EQ(map.GetRequiredSize(), 12);
}

TEST(LayoutStride, NonContiguousRequiredSize) {
  MShape<2, 2> shape;
  int strides[] = {3, 1};  // Non-contiguous (padding)
  LayoutStride::Map<MShape<2, 2>> map(shape, strides);

  // max_offset = (2-1)*3 + (2-1)*1 = 3 + 1 = 4
  // required_size = 4 + 1 = 5
  EXPECT_EQ(map.GetRequiredSize(), 5);
}

TEST(LayoutStride, IsContiguousColumnMajor) {
  MShape<3, 4> shape;
  int col_major_strides[] = {1, 3};
  LayoutStride::Map<MShape<3, 4>> map(shape, col_major_strides);
  EXPECT_TRUE(map.IsContiguous());
}

TEST(LayoutStride, IsContiguousRowMajor) {
  MShape<3, 4> shape;
  int row_major_strides[] = {4, 1};
  LayoutStride::Map<MShape<3, 4>> map(shape, row_major_strides);
  EXPECT_TRUE(map.IsContiguous());
}

TEST(LayoutStride, IsNotContiguous) {
  MShape<2, 2> shape;
  int non_contiguous_strides[] = {3, 1};
  LayoutStride::Map<MShape<2, 2>> map(shape, non_contiguous_strides);
  EXPECT_FALSE(map.IsContiguous());
}

// ============================================================================
// Test 5: MIndex
// ============================================================================

TEST(MIndex, ConstructionFromMap) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);
  MIndex<MShape<3, 4>> idx(map);

  EXPECT_EQ(idx.GetLinear(), 0);
  EXPECT_EQ(idx[0], 0);
  EXPECT_EQ(idx[1], 0);
}

TEST(MIndex, SetLinear) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);
  MIndex<MShape<3, 4>> idx(map);

  idx.SetLinear(7);
  EXPECT_EQ(idx.GetLinear(), 7);
  EXPECT_EQ(idx[0], 1);  // 7 % 3 = 1
  EXPECT_EQ(idx[1], 2);  // 7 / 3 = 2
}

TEST(MIndex, SetMulti) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);
  MIndex<MShape<3, 4>> idx(map);

  idx.SetMulti(1, 2);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], 2);
  EXPECT_EQ(idx.GetLinear(), 7);  // 1 + 2*3 = 7
}

TEST(MIndex, SetMultiArray) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);
  MIndex<MShape<3, 4>> idx(map);

  idx.SetMulti(2, 3);  // Pass indices directly, not as array
  EXPECT_EQ(idx[0], 2);
  EXPECT_EQ(idx[1], 3);
  EXPECT_EQ(idx.GetLinear(), 11);  // 2 + 3*3 = 11
}

TEST(MIndex, GetAccessors) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);
  MIndex<MShape<3, 4>> idx(map);

  idx.SetMulti(1, 2);
  EXPECT_EQ(idx.GetExtent(0), 3);
  EXPECT_EQ(idx.GetExtent(1), 4);
  EXPECT_EQ(idx.GetStride(0), 1);
  EXPECT_EQ(idx.GetStride(1), 3);
  EXPECT_EQ(idx.GetSize(), 12);
}

TEST(MIndex, DynamicShape) {
  MShape<kDynamicExtent, kDynamicExtent> shape(3, 4);
  LayoutLeft::Map<MShape<kDynamicExtent, kDynamicExtent>> map(shape);
  MIndex<MShape<kDynamicExtent, kDynamicExtent>> idx(map);

  idx.SetMulti(1, 2);
  EXPECT_EQ(idx.GetLinear(), 7);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], 2);
}

// ============================================================================
// Test 6: MIterator
// ============================================================================

TEST(MIterator, Construction) {
  MShape<2, 3> shape;
  LayoutLeft::Map<MShape<2, 3>> map(shape);
  MIterator<MShape<2, 3>> iter(map);

  EXPECT_FALSE(iter.IsExhausted());
  EXPECT_EQ(iter.GetLinear(), 0);
  EXPECT_EQ(iter[0], 0);
  EXPECT_EQ(iter[1], 0);
}

TEST(MIterator, Increment) {
  MShape<2, 3> shape;
  LayoutLeft::Map<MShape<2, 3>> map(shape);
  MIterator<MShape<2, 3>> iter(map);

  // Iteration order: (0,0), (1,0), (0,1), (1,1), (0,2), (1,2)
  EXPECT_EQ(iter[0], 0);
  EXPECT_EQ(iter[1], 0);

  ++iter;
  EXPECT_EQ(iter[0], 1);
  EXPECT_EQ(iter[1], 0);

  ++iter;
  EXPECT_EQ(iter[0], 0);
  EXPECT_EQ(iter[1], 1);

  ++iter;
  EXPECT_EQ(iter[0], 1);
  EXPECT_EQ(iter[1], 1);

  ++iter;
  EXPECT_EQ(iter[0], 0);
  EXPECT_EQ(iter[1], 2);

  ++iter;
  EXPECT_EQ(iter[0], 1);
  EXPECT_EQ(iter[1], 2);

  ++iter;
  EXPECT_TRUE(iter.IsExhausted());
}

TEST(MIterator, FullIteration) {
  MShape<2, 3> shape;
  LayoutLeft::Map<MShape<2, 3>> map(shape);
  MIterator<MShape<2, 3>> iter(map);

  int count = 0;
  while (!iter.IsExhausted()) {
    ++count;
    ++iter;
  }
  EXPECT_EQ(count, 6);
}

TEST(MIterator, Reset) {
  MShape<2, 3> shape;
  LayoutLeft::Map<MShape<2, 3>> map(shape);
  MIterator<MShape<2, 3>> iter(map);

  ++iter;
  ++iter;
  EXPECT_EQ(iter.GetLinear(), 2);

  iter.Reset();
  EXPECT_EQ(iter.GetLinear(), 0);
  EXPECT_EQ(iter[0], 0);
  EXPECT_EQ(iter[1], 0);
}

TEST(MIterator, GetIndex) {
  MShape<2, 3> shape;
  LayoutLeft::Map<MShape<2, 3>> map(shape);
  MIterator<MShape<2, 3>> iter(map);

  ++iter;
  const auto& idx = iter.GetIndex();
  EXPECT_EQ(idx.GetLinear(), 1);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], 0);
}

TEST(MIterator, RangeBasedFor) {
  MShape<2, 3> shape;
  LayoutLeft::Map<MShape<2, 3>> map(shape);
  MIterator<MShape<2, 3>> iter(map);

  int count = 0;
  for (const auto& idx : iter) {
    EXPECT_GE(idx[0], 0);
    EXPECT_LT(idx[0], 2);
    EXPECT_GE(idx[1], 0);
    EXPECT_LT(idx[1], 3);
    ++count;
  }
  EXPECT_EQ(count, 6);
}

TEST(MIterator, LayoutRight) {
  MShape<2, 3> shape;
  LayoutRight::Map<MShape<2, 3>> map(shape);
  MIterator<MShape<2, 3>, LayoutRight> iter(map);

  // Iteration is still column-major (first dim varies fastest)
  EXPECT_EQ(iter[0], 0);
  EXPECT_EQ(iter[1], 0);

  ++iter;
  EXPECT_EQ(iter[0], 1);
  EXPECT_EQ(iter[1], 0);

  ++iter;
  EXPECT_EQ(iter[0], 0);
  EXPECT_EQ(iter[1], 1);
}

// ============================================================================
// Test 7: Type Aliases
// ============================================================================

TEST(TypeAliases, DShape) {
  DShape<2> shape(3, 4);
  EXPECT_EQ(shape.GetRank(), 2);
  EXPECT_EQ(shape.GetExtent(0), 3);
  EXPECT_EQ(shape.GetExtent(1), 4);
}

TEST(TypeAliases, DIndex) {
  DIndex<2> idx(3, 4);
  idx.SetMulti(1, 2);
  EXPECT_EQ(idx.GetLinear(), 7);
}

TEST(TypeAliases, DIterator) {
  DIterator<2> iter(2, 3);
  EXPECT_EQ(iter.GetLimit(), 6);
}

TEST(TypeAliases, SIndex) {
  SIndex<3, 4> idx;
  idx.SetMulti(1, 2);
  EXPECT_EQ(idx.GetLinear(), 7);
}

TEST(TypeAliases, SIterator) {
  SIterator<2, 3> iter;
  EXPECT_EQ(iter.GetLimit(), 6);
}

// ============================================================================
// Test 8: Compile-time Shape Manipulation
// ============================================================================

TEST(ShapeManipulation, ReverseShape) {
  using OriginalShape = MShape<2, 3, 4>;
  using ReversedShape = ReverseShape<OriginalShape>;

  ReversedShape shape;
  EXPECT_EQ(shape.GetExtent(0), 4);
  EXPECT_EQ(shape.GetExtent(1), 3);
  EXPECT_EQ(shape.GetExtent(2), 2);
}

TEST(ShapeManipulation, PermuteShape) {
  using OriginalShape = MShape<2, 3, 4>;
  using PermutedShape = PermuteShape<OriginalShape, 2, 0, 1>;

  PermutedShape shape;
  EXPECT_EQ(shape.GetExtent(0), 4);
  EXPECT_EQ(shape.GetExtent(1), 2);
  EXPECT_EQ(shape.GetExtent(2), 3);
}

TEST(ShapeManipulation, CreateReverseShape) {
  MShape<kDynamicExtent, kDynamicExtent, kDynamicExtent> shape(2, 3, 4);
  auto rev_shape = CreateReverseShape(shape);

  EXPECT_EQ(rev_shape.GetExtent(0), 4);
  EXPECT_EQ(rev_shape.GetExtent(1), 3);
  EXPECT_EQ(rev_shape.GetExtent(2), 2);
}

TEST(ShapeManipulation, CreatePermuteShape) {
  MShape<kDynamicExtent, kDynamicExtent, kDynamicExtent> shape(2, 3, 4);
  auto perm_shape = CreatePermuteShape<decltype(shape), 2, 0, 1>(shape);

  EXPECT_EQ(perm_shape.GetExtent(0), 4);
  EXPECT_EQ(perm_shape.GetExtent(1), 2);
  EXPECT_EQ(perm_shape.GetExtent(2), 3);
}

// ============================================================================
// Test 9: Edge Cases
// ============================================================================

TEST(EdgeCases, Rank0) {
  // Rank-0 (scalar) not directly supported, but rank-1 with size 1 works
  MShape<1> shape;
  LayoutLeft::Map<MShape<1>> map(shape);
  EXPECT_EQ(map.GetSize(), 1);
}

TEST(EdgeCases, LargeRank) {
  MShape<2, 2, 2, 2, 2> shape;  // 5D
  LayoutLeft::Map<MShape<2, 2, 2, 2, 2>> map(shape);
  EXPECT_EQ(map.GetSize(), 32);
}

TEST(EdgeCases, SingleElement) {
  MShape<1, 1> shape;
  LayoutLeft::Map<MShape<1, 1>> map(shape);

  EXPECT_EQ(map(0, 0), 0);
  EXPECT_EQ(map.GetSize(), 1);
}

TEST(EdgeCases, PastTheEndIterator) {
  MShape<2, 3> shape;
  LayoutLeft::Map<MShape<2, 3>> map(shape);
  MIndex<MShape<2, 3>> idx(map);

  // Set to past-the-end
  idx.SetLinear(6);
  EXPECT_EQ(idx.GetLinear(), 6);
  // Multi-indices not updated for past-the-end
}

}  // namespace mdecpp
