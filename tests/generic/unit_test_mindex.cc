// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/generic/unit_test_mindex.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include "generic/mindex.h"

namespace mdecpp {

// =============================================================================
// MIndex Tests - Data Class Functionality
// =============================================================================

TEST(MIndexTest, DefaultConstruction) {
  using Shape = MShape<3, 4>;
  MIndex<Shape, LayoutLeft> idx;

  EXPECT_EQ(idx.GetRank(), 2);
  EXPECT_EQ(idx.GetExtent(0), 3);
  EXPECT_EQ(idx.GetExtent(1), 4);
  EXPECT_EQ(idx.GetSize(), 12);

  // Default initializes to (0, 0)
  EXPECT_EQ(idx.GetLinear(), 0);
  EXPECT_EQ(idx[0], 0);
  EXPECT_EQ(idx[1], 0);
}

TEST(MIndexTest, ConstructFromLinear) {
  using Shape = MShape<3, 4>;
  MIndex<Shape, LayoutLeft> idx;
  idx.SetLinear(7);

  EXPECT_EQ(idx.GetLinear(), 7);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], 2);
}

TEST(MIndexTest, ConstructFromMulti) {
  using Shape = MShape<3, 4>;
  MIndex<Shape, LayoutLeft> idx;
  idx.SetMulti(1, 2);

  EXPECT_EQ(idx.GetLinear(), 7);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], 2);
}

TEST(MIndexTest, SetLinear) {
  using Shape = MShape<3, 4>;
  MIndex<Shape, LayoutLeft> idx;

  idx.SetLinear(7);
  EXPECT_EQ(idx.GetLinear(), 7);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], 2);

  idx.SetLinear(5);
  EXPECT_EQ(idx.GetLinear(), 5);
  EXPECT_EQ(idx[0], 2);
  EXPECT_EQ(idx[1], 1);
}

TEST(MIndexTest, SetMulti) {
  using Shape = MShape<3, 4>;
  MIndex<Shape, LayoutLeft> idx;

  idx.SetMulti(1, 2);
  EXPECT_EQ(idx.GetLinear(), 7);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], 2);

  idx.SetMulti(2, 1);
  EXPECT_EQ(idx.GetLinear(), 5);
  EXPECT_EQ(idx[0], 2);
  EXPECT_EQ(idx[1], 1);
}

// =============================================================================
// MIndex Tests - LayoutLeft (Column-major)
// =============================================================================

TEST(MIndexTest, LayoutLeftConversion) {
  using Shape = MShape<3, 4>;
  MIndex<Shape, LayoutLeft> idx;

  // Column-major: (0,0), (1,0), (2,0), (0,1), (1,1), (2,1), ...
  idx.SetMulti(0, 0);
  EXPECT_EQ(idx.GetLinear(), 0);

  idx.SetMulti(1, 0);
  EXPECT_EQ(idx.GetLinear(), 1);

  idx.SetMulti(2, 0);
  EXPECT_EQ(idx.GetLinear(), 2);

  idx.SetMulti(0, 1);
  EXPECT_EQ(idx.GetLinear(), 3);

  idx.SetMulti(1, 1);
  EXPECT_EQ(idx.GetLinear(), 4);
}

TEST(MIndexTest, LayoutLeft3D) {
  using Shape = MShape<2, 3, 4>;
  MIndex<Shape, LayoutLeft> idx;

  // Column-major: first dimension varies fastest
  idx.SetMulti(0, 0, 0);
  EXPECT_EQ(idx.GetLinear(), 0);

  idx.SetMulti(1, 0, 0);
  EXPECT_EQ(idx.GetLinear(), 1);

  idx.SetMulti(0, 1, 0);
  EXPECT_EQ(idx.GetLinear(), 2);

  idx.SetMulti(1, 1, 0);
  EXPECT_EQ(idx.GetLinear(), 3);

  idx.SetMulti(0, 2, 0);
  EXPECT_EQ(idx.GetLinear(), 4);

  idx.SetMulti(0, 0, 1);
  EXPECT_EQ(idx.GetLinear(), 6);
}

TEST(MIndexTest, LayoutLeftRoundtrip) {
  using Shape = MShape<3, 4>;
  MIndex<Shape, LayoutLeft> idx;

  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      idx.SetMulti(i, j);
      int linear = idx.GetLinear();

      idx.SetLinear(linear);
      EXPECT_EQ(idx[0], i);
      EXPECT_EQ(idx[1], j);
    }
  }
}

// =============================================================================
// MIndex Tests - LayoutRight (Row-major)
// =============================================================================

TEST(MIndexTest, LayoutRightConversion) {
  using Shape = MShape<3, 4>;
  MIndex<Shape, LayoutRight> idx;

  // Row-major: (0,0), (0,1), (0,2), (0,3), (1,0), (1,1), ...
  idx.SetMulti(0, 0);
  EXPECT_EQ(idx.GetLinear(), 0);

  idx.SetMulti(0, 1);
  EXPECT_EQ(idx.GetLinear(), 1);

  idx.SetMulti(0, 2);
  EXPECT_EQ(idx.GetLinear(), 2);

  idx.SetMulti(0, 3);
  EXPECT_EQ(idx.GetLinear(), 3);

  idx.SetMulti(1, 0);
  EXPECT_EQ(idx.GetLinear(), 4);

  idx.SetMulti(1, 1);
  EXPECT_EQ(idx.GetLinear(), 5);
}

TEST(MIndexTest, LayoutRight3D) {
  using Shape = MShape<2, 3, 4>;
  MIndex<Shape, LayoutRight> idx;

  // Row-major: last dimension varies fastest
  idx.SetMulti(0, 0, 0);
  EXPECT_EQ(idx.GetLinear(), 0);

  idx.SetMulti(0, 0, 1);
  EXPECT_EQ(idx.GetLinear(), 1);

  idx.SetMulti(0, 0, 2);
  EXPECT_EQ(idx.GetLinear(), 2);

  idx.SetMulti(0, 0, 3);
  EXPECT_EQ(idx.GetLinear(), 3);

  idx.SetMulti(0, 1, 0);
  EXPECT_EQ(idx.GetLinear(), 4);

  idx.SetMulti(1, 0, 0);
  EXPECT_EQ(idx.GetLinear(), 12);
}

TEST(MIndexTest, LayoutRightRoundtrip) {
  using Shape = MShape<3, 4>;
  MIndex<Shape, LayoutRight> idx;

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      idx.SetMulti(i, j);
      int linear = idx.GetLinear();

      idx.SetLinear(linear);
      EXPECT_EQ(idx[0], i);
      EXPECT_EQ(idx[1], j);
    }
  }
}

// =============================================================================
// MIndex Tests - Dynamic Shape
// =============================================================================

TEST(MIndexTest, DynamicShape) {
  using Shape = MShape<kDynamicExtent, kDynamicExtent>;
  MIndex<Shape, LayoutLeft> idx(3, 4);

  EXPECT_EQ(idx.GetRank(), 2);
  EXPECT_EQ(idx.GetExtent(0), 3);
  EXPECT_EQ(idx.GetExtent(1), 4);
  EXPECT_EQ(idx.GetSize(), 12);

  idx.SetMulti(1, 2);
  EXPECT_EQ(idx.GetLinear(), 7);

  idx.SetLinear(5);
  EXPECT_EQ(idx[0], 2);
  EXPECT_EQ(idx[1], 1);
}

// =============================================================================
// MIterator Tests - LayoutLeft (Column-major)
// =============================================================================

TEST(MIteratorTest, LayoutLeftBasicIteration) {
  using Shape = MShape<2, 3>;
  MIterator<Shape, LayoutLeft> it;

  EXPECT_EQ(it.GetRank(), 2);
  EXPECT_EQ(it.GetLimit(), 6);
  EXPECT_FALSE(it.IsExhausted());

  // Column-major order: (0,0), (1,0), (0,1), (1,1), (0,2), (1,2)
  const auto& idx0 = it.GetIndex();
  EXPECT_EQ(idx0[0], 0);
  EXPECT_EQ(idx0[1], 0);
  EXPECT_EQ(idx0.GetLinear(), 0);

  ++it;
  const auto& idx1 = it.GetIndex();
  EXPECT_EQ(idx1[0], 1);
  EXPECT_EQ(idx1[1], 0);
  EXPECT_EQ(idx1.GetLinear(), 1);

  ++it;
  const auto& idx2 = it.GetIndex();
  EXPECT_EQ(idx2[0], 0);
  EXPECT_EQ(idx2[1], 1);
  EXPECT_EQ(idx2.GetLinear(), 2);

  ++it;
  const auto& idx3 = it.GetIndex();
  EXPECT_EQ(idx3[0], 1);
  EXPECT_EQ(idx3[1], 1);
  EXPECT_EQ(idx3.GetLinear(), 3);
}

TEST(MIteratorTest, LayoutLeftFullIteration) {
  using Shape = MShape<2, 3>;
  MIterator<Shape, LayoutLeft> it;

  int count = 0;
  while (!it.IsExhausted()) {
    EXPECT_EQ(it.GetLinear(), count);
    ++it;
    ++count;
  }
  EXPECT_EQ(count, 6);
  EXPECT_TRUE(it.IsExhausted());
}

TEST(MIteratorTest, LayoutLeftReset) {
  using Shape = MShape<2, 3>;
  MIterator<Shape, LayoutLeft> it;

  ++it;
  ++it;
  EXPECT_EQ(it.GetLinear(), 2);

  it.Reset();
  EXPECT_EQ(it.GetLinear(), 0);
  EXPECT_EQ(it[0], 0);
  EXPECT_EQ(it[1], 0);
}

TEST(MIteratorTest, LayoutLeft3DIteration) {
  using Shape = MShape<2, 2, 2>;
  MIterator<Shape, LayoutLeft> it;

  // Expected order (column-major):
  // (0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1)
  int expected_indices[8][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
                                {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};

  int count = 0;
  while (!it.IsExhausted()) {
    const auto& idx = it.GetIndex();
    EXPECT_EQ(idx[0], expected_indices[count][0]);
    EXPECT_EQ(idx[1], expected_indices[count][1]);
    EXPECT_EQ(idx[2], expected_indices[count][2]);
    ++it;
    ++count;
  }
  EXPECT_EQ(count, 8);
}

// =============================================================================
// MIterator Tests - LayoutRight (Row-major)
// =============================================================================

TEST(MIteratorTest, LayoutRightBasicIteration) {
  using Shape = MShape<2, 3>;
  MIterator<Shape, LayoutRight> it;

  EXPECT_EQ(it.GetRank(), 2);
  EXPECT_EQ(it.GetLimit(), 6);
  EXPECT_FALSE(it.IsExhausted());

  // Row-major order: (0,0), (0,1), (0,2), (1,0), (1,1), (1,2)
  const auto& idx0 = it.GetIndex();
  EXPECT_EQ(idx0[0], 0);
  EXPECT_EQ(idx0[1], 0);
  EXPECT_EQ(idx0.GetLinear(), 0);

  ++it;
  const auto& idx1 = it.GetIndex();
  EXPECT_EQ(idx1[0], 0);
  EXPECT_EQ(idx1[1], 1);
  EXPECT_EQ(idx1.GetLinear(), 1);

  ++it;
  const auto& idx2 = it.GetIndex();
  EXPECT_EQ(idx2[0], 0);
  EXPECT_EQ(idx2[1], 2);
  EXPECT_EQ(idx2.GetLinear(), 2);

  ++it;
  const auto& idx3 = it.GetIndex();
  EXPECT_EQ(idx3[0], 1);
  EXPECT_EQ(idx3[1], 0);
  EXPECT_EQ(idx3.GetLinear(), 3);
}

TEST(MIteratorTest, LayoutRightFullIteration) {
  using Shape = MShape<2, 3>;
  MIterator<Shape, LayoutRight> it;

  int count = 0;
  while (!it.IsExhausted()) {
    EXPECT_EQ(it.GetLinear(), count);
    ++it;
    ++count;
  }
  EXPECT_EQ(count, 6);
  EXPECT_TRUE(it.IsExhausted());
}

TEST(MIteratorTest, LayoutRight3DIteration) {
  using Shape = MShape<2, 2, 2>;
  MIterator<Shape, LayoutRight> it;

  // Expected order (row-major):
  // (0,0,0), (0,0,1), (0,1,0), (0,1,1), (1,0,0), (1,0,1), (1,1,0), (1,1,1)
  int expected_indices[8][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 1},
                                {1, 0, 0}, {1, 0, 1}, {1, 1, 0}, {1, 1, 1}};

  int count = 0;
  while (!it.IsExhausted()) {
    const auto& idx = it.GetIndex();
    EXPECT_EQ(idx[0], expected_indices[count][0]);
    EXPECT_EQ(idx[1], expected_indices[count][1]);
    EXPECT_EQ(idx[2], expected_indices[count][2]);
    ++it;
    ++count;
  }
  EXPECT_EQ(count, 8);
}

// =============================================================================
// MIterator Tests - Dynamic Shape
// =============================================================================

TEST(MIteratorTest, DynamicShape) {
  using Shape = MShape<kDynamicExtent, kDynamicExtent>;
  MIterator<Shape, LayoutLeft> it(3, 2);

  EXPECT_EQ(it.GetRank(), 2);
  EXPECT_EQ(it.GetExtent(0), 3);
  EXPECT_EQ(it.GetExtent(1), 2);
  EXPECT_EQ(it.GetLimit(), 6);

  int count = 0;
  while (!it.IsExhausted()) {
    ++it;
    ++count;
  }
  EXPECT_EQ(count, 6);
}

// =============================================================================
// MIterator Tests - Shorthand Accessors
// =============================================================================

TEST(MIteratorTest, ShorthandAccessors) {
  using Shape = MShape<2, 3>;
  MIterator<Shape, LayoutLeft> it;

  // Test that operator[] and GetLinear() work as shorthands
  EXPECT_EQ(it[0], 0);
  EXPECT_EQ(it[1], 0);
  EXPECT_EQ(it.GetLinear(), 0);

  ++it;
  EXPECT_EQ(it[0], 1);
  EXPECT_EQ(it[1], 0);
  EXPECT_EQ(it.GetLinear(), 1);
}

// =============================================================================
// Integration Tests - MIndex and MIterator
// =============================================================================

TEST(IntegrationTest, MIteratorUsesMIndex) {
  using Shape = MShape<3, 4>;
  MIterator<Shape, LayoutLeft> it;

  while (!it.IsExhausted()) {
    const auto& idx = it.GetIndex();

    // Verify the MIndex object is consistent
    MIndex<Shape, LayoutLeft> idx_copy;
    idx_copy.SetLinear(idx.GetLinear());

    EXPECT_EQ(idx_copy[0], idx[0]);
    EXPECT_EQ(idx_copy[1], idx[1]);
    EXPECT_EQ(idx_copy.GetLinear(), idx.GetLinear());

    ++it;
  }
}

TEST(IntegrationTest, MIndexRoundtrip3D) {
  using Shape = MShape<3, 4, 5>;
  MIndex<Shape, LayoutLeft> idx;

  // Test all possible indices
  for (int k = 0; k < 5; ++k) {
    for (int j = 0; j < 4; ++j) {
      for (int i = 0; i < 3; ++i) {
        idx.SetMulti(i, j, k);
        int linear = idx.GetLinear();

        idx.SetLinear(linear);
        EXPECT_EQ(idx[0], i);
        EXPECT_EQ(idx[1], j);
        EXPECT_EQ(idx[2], k);
      }
    }
  }
}

// ============================================================================
// Type Alias Usage Tests
// ============================================================================

/// @brief Test DIndex with various ranks
TEST(MIndexTest, DIndexAliases) {
  // 1D dynamic index
  mdecpp::DIndex<1> idx1(10);
  idx1.SetLinear(5);
  EXPECT_EQ(idx1.GetLinear(), 5);
  EXPECT_EQ(idx1[0], 5);

  // 2D dynamic index
  mdecpp::DIndex<2> idx2(3, 4);
  idx2.SetMulti(1, 2);
  EXPECT_EQ(idx2.GetLinear(), 7);  // Column-major: 1 + 2*3 = 7
  EXPECT_EQ(idx2[0], 1);
  EXPECT_EQ(idx2[1], 2);

  // 3D dynamic index
  mdecpp::DIndex<3> idx3(2, 3, 4);
  idx3.SetMulti(1, 2, 3);
  EXPECT_EQ(idx3[0], 1);
  EXPECT_EQ(idx3[1], 2);
  EXPECT_EQ(idx3[2], 3);
}

/// @brief Test SIndex with various extents
TEST(MIndexTest, SIndexAliases) {
  // 1D static index
  mdecpp::SIndex<10> idx1;
  idx1.SetLinear(5);
  EXPECT_EQ(idx1.GetLinear(), 5);
  EXPECT_EQ(idx1[0], 5);

  // 2D static index
  mdecpp::SIndex<3, 4> idx2;
  idx2.SetMulti(1, 2);
  EXPECT_EQ(idx2.GetLinear(), 7);  // Column-major: 1 + 2*3 = 7
  EXPECT_EQ(idx2[0], 1);
  EXPECT_EQ(idx2[1], 2);

  // 3D static index
  mdecpp::SIndex<2, 3, 4> idx3;
  idx3.SetMulti(1, 2, 3);
  EXPECT_EQ(idx3[0], 1);
  EXPECT_EQ(idx3[1], 2);
  EXPECT_EQ(idx3[2], 3);
}

/// @brief Test DIterator with various ranks
TEST(MIteratorTest, DIteratorAliases) {
  // 1D dynamic iterator
  mdecpp::DIterator<1> it1(6);
  int count = 0;
  while (!it1.IsExhausted()) {
    EXPECT_EQ(it1.GetLinear(), count);
    ++it1;
    ++count;
  }
  EXPECT_EQ(count, 6);

  // 2D dynamic iterator
  mdecpp::DIterator<2> it2(2, 3);
  count = 0;
  while (!it2.IsExhausted()) {
    ++count;
    ++it2;
  }
  EXPECT_EQ(count, 6);

  // 3D dynamic iterator
  mdecpp::DIterator<3> it3(2, 2, 2);
  count = 0;
  while (!it3.IsExhausted()) {
    ++count;
    ++it3;
  }
  EXPECT_EQ(count, 8);
}

/// @brief Test SIterator with various extents
TEST(MIteratorTest, SIteratorAliases) {
  // 1D static iterator
  SIterator<6> it1;
  int count = 0;
  while (!it1.IsExhausted()) {
    EXPECT_EQ(it1.GetLinear(), count);
    ++it1;
    ++count;
  }
  EXPECT_EQ(count, 6);

  // 2D static iterator
  SIterator<2, 3> it2;
  count = 0;
  while (!it2.IsExhausted()) {
    ++count;
    ++it2;
  }
  EXPECT_EQ(count, 6);

  // 3D static iterator
  SIterator<2, 2, 2> it3;
  count = 0;
  while (!it3.IsExhausted()) {
    ++count;
    ++it3;
  }
  EXPECT_EQ(count, 8);
}

}  // namespace mdecpp
