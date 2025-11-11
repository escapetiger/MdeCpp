// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/generic/unit_test_generic_aliases.cc
// Author: Yi Cai
// ============================================================================

#include "gtest/gtest.h"
#include "generic/marray.h"

using namespace mdecpp;

// ============================================================================
// Generic Vector Alias Tests
// ============================================================================

TEST(GenericAliasTest, VectorDouble) {
  DVector<double> v(10);
  v = 1.5;

  EXPECT_EQ(v.GetSize(), 10);
  EXPECT_EQ(v.GetRank(), 1);
  EXPECT_DOUBLE_EQ(v[0], 1.5);
  EXPECT_DOUBLE_EQ(v[9], 1.5);
}

TEST(GenericAliasTest, VectorInt) {
  DVector<int> v(5);
  for (int i = 0; i < 5; ++i) {
    v[i] = i * 2;
  }

  EXPECT_EQ(v[0], 0);
  EXPECT_EQ(v[1], 2);
  EXPECT_EQ(v[4], 8);
}

TEST(GenericAliasTest, VectorFloat) {
  DVector<float> v(3);
  v[0] = 1.0f;
  v[1] = 2.5f;
  v[2] = 3.7f;

  EXPECT_FLOAT_EQ(v[0], 1.0f);
  EXPECT_FLOAT_EQ(v[1], 2.5f);
  EXPECT_FLOAT_EQ(v[2], 3.7f);
}

// ============================================================================
// Generic Matrix Alias Tests
// ============================================================================

TEST(GenericAliasTest, MatrixDouble) {
  DMatrix<double> m(3, 4);
  m = 2.0;

  EXPECT_EQ(m.GetExtent(0), 3);
  EXPECT_EQ(m.GetExtent(1), 4);
  EXPECT_EQ(m.GetSize(), 12);
  EXPECT_DOUBLE_EQ(m(0, 0), 2.0);
  EXPECT_DOUBLE_EQ(m(2, 3), 2.0);
}

TEST(GenericAliasTest, MatrixInt) {
  DMatrix<int> m(2, 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      m(i, j) = i * 3 + j;
    }
  }

  EXPECT_EQ(m(0, 0), 0);
  EXPECT_EQ(m(0, 2), 2);
  EXPECT_EQ(m(1, 0), 3);
  EXPECT_EQ(m(1, 2), 5);
}

// ============================================================================
// Generic Tensor Alias Tests (arbitrary rank)
// ============================================================================

TEST(GenericAliasTest, Tensor3Double) {
  DTensor<double, 3> t(2, 3, 4);
  t = 1.5;

  EXPECT_EQ(t.GetRank(), 3);
  EXPECT_EQ(t.GetExtent(0), 2);
  EXPECT_EQ(t.GetExtent(1), 3);
  EXPECT_EQ(t.GetExtent(2), 4);
  EXPECT_EQ(t.GetSize(), 24);
  EXPECT_DOUBLE_EQ(t(0, 0, 0), 1.5);
  EXPECT_DOUBLE_EQ(t(1, 2, 3), 1.5);
}

TEST(GenericAliasTest, Tensor4Int) {
  DTensor<int, 4> t(2, 2, 2, 2);
  t = 42;

  EXPECT_EQ(t.GetRank(), 4);
  EXPECT_EQ(t.GetSize(), 16);
  EXPECT_EQ(t(0, 0, 0, 0), 42);
  EXPECT_EQ(t(1, 1, 1, 1), 42);
}

TEST(GenericAliasTest, Tensor5Float) {
  DTensor<float, 5> t(2, 2, 2, 2, 2);

  EXPECT_EQ(t.GetRank(), 5);
  EXPECT_EQ(t.GetSize(), 32);

  t(1, 1, 1, 1, 1) = 3.14f;
  EXPECT_FLOAT_EQ(t(1, 1, 1, 1, 1), 3.14f);
}

// ============================================================================
// Static Vector Alias Tests
// ============================================================================

TEST(GenericAliasTest, SVectorDouble) {
  SVector<double, 3> v;
  v[0] = 1.0;
  v[1] = 2.0;
  v[2] = 3.0;

  EXPECT_EQ(v.GetSize(), 3);
  EXPECT_EQ(v.GetRank(), 1);
  EXPECT_DOUBLE_EQ(v[0], 1.0);
  EXPECT_DOUBLE_EQ(v[2], 3.0);
}

TEST(GenericAliasTest, SVectorInt) {
  SVector<int, 5> v;
  for (int i = 0; i < 5; ++i) {
    v[i] = i;
  }

  EXPECT_EQ(v[0], 0);
  EXPECT_EQ(v[4], 4);
}

// ============================================================================
// Static Matrix Alias Tests
// ============================================================================

TEST(GenericAliasTest, SMatrixDouble) {
  SMatrix<double, 3, 3> m;
  m = 0.0;
  m(0, 0) = 1.0;
  m(1, 1) = 2.0;
  m(2, 2) = 3.0;

  EXPECT_EQ(m.GetSize(), 9);
  EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(m(1, 1), 2.0);
  EXPECT_DOUBLE_EQ(m(2, 2), 3.0);
  EXPECT_DOUBLE_EQ(m(0, 1), 0.0);
}

TEST(GenericAliasTest, SMatrixInt) {
  SMatrix<int, 2, 4> m;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) {
      m(i, j) = i * 4 + j;
    }
  }

  EXPECT_EQ(m.GetExtent(0), 2);
  EXPECT_EQ(m.GetExtent(1), 4);
  EXPECT_EQ(m(0, 0), 0);
  EXPECT_EQ(m(1, 3), 7);
}

// ============================================================================
// Type Compatibility Tests
// ============================================================================

TEST(GenericAliasTest, TypeCompatibility) {
  // Vector<double> should be compatible with VectorNd
  DVector<double> v1(5);
  VectorNd v2(5);

  v1 = 1.0;
  v2 = 2.0;

  // Both should be the same underlying type
  static_assert(std::is_same_v<DVector<double>, VectorNd>,
                "Vector<double> should be same as VectorNd");

  // Matrix<int> should be compatible with MatrixNi
  DMatrix<int> m1(2, 3);
  MatrixNi m2(2, 3);

  static_assert(std::is_same_v<DMatrix<int>, MatrixNi>,
                "Matrix<int> should be same as MatrixNi");
}
