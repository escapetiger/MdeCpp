// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/generic/unit_test_ops.cc
// Author: Yi Cai
// ============================================================================

#include <cmath>
#include "gtest/gtest.h"
#include "algebra/ops.h"

namespace mdecpp {

// ============================================================================
// Unary Operations Tests
// ============================================================================

TEST(OpsTest, Abs) {
  DVector<double> x(5);
  x[0] = -1.0;
  x[1] = 2.0;
  x[2] = -3.0;
  x[3] = 4.0;
  x[4] = -5.0;

  DVector<double> y = Abs(x);

  EXPECT_DOUBLE_EQ(y[0], 1.0);
  EXPECT_DOUBLE_EQ(y[1], 2.0);
  EXPECT_DOUBLE_EQ(y[2], 3.0);
  EXPECT_DOUBLE_EQ(y[3], 4.0);
  EXPECT_DOUBLE_EQ(y[4], 5.0);
}

TEST(OpsTest, Sqrt) {
  DVector<double> x(4);
  x[0] = 1.0;
  x[1] = 4.0;
  x[2] = 9.0;
  x[3] = 16.0;

  DVector<double> y = Sqrt(x);

  EXPECT_DOUBLE_EQ(y[0], 1.0);
  EXPECT_DOUBLE_EQ(y[1], 2.0);
  EXPECT_DOUBLE_EQ(y[2], 3.0);
  EXPECT_DOUBLE_EQ(y[3], 4.0);
}

TEST(OpsTest, Exp) {
  DVector<double> x(3);
  x[0] = 0.0;
  x[1] = 1.0;
  x[2] = 2.0;

  DVector<double> y = Exp(x);

  EXPECT_NEAR(y[0], 1.0, 1e-10);
  EXPECT_NEAR(y[1], std::exp(1.0), 1e-10);
  EXPECT_NEAR(y[2], std::exp(2.0), 1e-10);
}

TEST(OpsTest, Log) {
  DVector<double> x(3);
  x[0] = 1.0;
  x[1] = std::exp(1.0);
  x[2] = std::exp(2.0);

  DVector<double> y = Log(x);

  EXPECT_NEAR(y[0], 0.0, 1e-10);
  EXPECT_NEAR(y[1], 1.0, 1e-10);
  EXPECT_NEAR(y[2], 2.0, 1e-10);
}

TEST(OpsTest, TrigonometricFunctions) {
  DVector<double> x(3);
  x[0] = 0.0;
  x[1] = M_PI / 6.0;
  x[2] = M_PI / 4.0;

  DVector<double> s = Sin(x);
  DVector<double> c = Cos(x);
  DVector<double> t = Tan(x);

  EXPECT_NEAR(s[0], 0.0, 1e-10);
  EXPECT_NEAR(s[1], 0.5, 1e-10);
  EXPECT_NEAR(s[2], std::sqrt(2.0) / 2.0, 1e-10);

  EXPECT_NEAR(c[0], 1.0, 1e-10);
  EXPECT_NEAR(c[1], std::sqrt(3.0) / 2.0, 1e-10);
  EXPECT_NEAR(c[2], std::sqrt(2.0) / 2.0, 1e-10);
}

TEST(OpsTest, Square) {
  DVector<double> x(4);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 3.0;
  x[3] = 4.0;

  DVector<double> y = Square(x);

  EXPECT_DOUBLE_EQ(y[0], 1.0);
  EXPECT_DOUBLE_EQ(y[1], 4.0);
  EXPECT_DOUBLE_EQ(y[2], 9.0);
  EXPECT_DOUBLE_EQ(y[3], 16.0);
}

TEST(OpsTest, FloorAndCeil) {
  DVector<double> x(4);
  x[0] = 1.2;
  x[1] = 2.7;
  x[2] = -1.2;
  x[3] = -2.7;

  DVector<double> f = Floor(x);
  DVector<double> c = Ceil(x);

  EXPECT_DOUBLE_EQ(f[0], 1.0);
  EXPECT_DOUBLE_EQ(f[1], 2.0);
  EXPECT_DOUBLE_EQ(f[2], -2.0);
  EXPECT_DOUBLE_EQ(f[3], -3.0);

  EXPECT_DOUBLE_EQ(c[0], 2.0);
  EXPECT_DOUBLE_EQ(c[1], 3.0);
  EXPECT_DOUBLE_EQ(c[2], -1.0);
  EXPECT_DOUBLE_EQ(c[3], -2.0);
}

// ============================================================================
// Binary Operations Tests
// ============================================================================

TEST(OpsTest, MaxBinary) {
  DVector<double> a(4), b(4);
  a[0] = 1.0;
  a[1] = 4.0;
  a[2] = 2.0;
  a[3] = 5.0;
  b[0] = 3.0;
  b[1] = 2.0;
  b[2] = 6.0;
  b[3] = 1.0;

  DVector<double> c = Max(a, b);

  EXPECT_DOUBLE_EQ(c[0], 3.0);
  EXPECT_DOUBLE_EQ(c[1], 4.0);
  EXPECT_DOUBLE_EQ(c[2], 6.0);
  EXPECT_DOUBLE_EQ(c[3], 5.0);
}

TEST(OpsTest, MinBinary) {
  DVector<double> a(4), b(4);
  a[0] = 1.0;
  a[1] = 4.0;
  a[2] = 2.0;
  a[3] = 5.0;
  b[0] = 3.0;
  b[1] = 2.0;
  b[2] = 6.0;
  b[3] = 1.0;

  DVector<double> c = Min(a, b);

  EXPECT_DOUBLE_EQ(c[0], 1.0);
  EXPECT_DOUBLE_EQ(c[1], 2.0);
  EXPECT_DOUBLE_EQ(c[2], 2.0);
  EXPECT_DOUBLE_EQ(c[3], 1.0);
}

TEST(OpsTest, PowBinary) {
  DVector<double> base(3), exp(3);
  base[0] = 2.0;
  base[1] = 3.0;
  base[2] = 4.0;
  exp[0] = 2.0;
  exp[1] = 3.0;
  exp[2] = 0.5;

  DVector<double> result = Pow(base, exp);

  EXPECT_NEAR(result[0], 4.0, 1e-10);
  EXPECT_NEAR(result[1], 27.0, 1e-10);
  EXPECT_NEAR(result[2], 2.0, 1e-10);
}

TEST(OpsTest, PowScalar) {
  DVector<double> x(3);
  x[0] = 2.0;
  x[1] = 3.0;
  x[2] = 4.0;

  DVector<double> y = Pow(x, 2.0);

  EXPECT_NEAR(y[0], 4.0, 1e-10);
  EXPECT_NEAR(y[1], 9.0, 1e-10);
  EXPECT_NEAR(y[2], 16.0, 1e-10);
}

// ============================================================================
// Reduction Operations Tests
// ============================================================================

TEST(OpsTest, Sum) {
  DVector<double> x(5);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 3.0;
  x[3] = 4.0;
  x[4] = 5.0;

  double sum = Sum(x);

  EXPECT_DOUBLE_EQ(sum, 15.0);
}

TEST(OpsTest, Product) {
  DVector<double> x(4);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 3.0;
  x[3] = 4.0;

  double prod = Product(x);

  EXPECT_DOUBLE_EQ(prod, 24.0);
}

TEST(OpsTest, Mean) {
  DVector<double> x(5);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 3.0;
  x[3] = 4.0;
  x[4] = 5.0;

  double mean = Mean(x);

  EXPECT_DOUBLE_EQ(mean, 3.0);
}

TEST(OpsTest, MaxReduction) {
  DVector<double> x(5);
  x[0] = 1.0;
  x[1] = 5.0;
  x[2] = 3.0;
  x[3] = 2.0;
  x[4] = 4.0;

  double max_val = Max(x);

  EXPECT_DOUBLE_EQ(max_val, 5.0);
}

TEST(OpsTest, MinReduction) {
  DVector<double> x(5);
  x[0] = 5.0;
  x[1] = 2.0;
  x[2] = 3.0;
  x[3] = 1.0;
  x[4] = 4.0;

  double min_val = Min(x);

  EXPECT_DOUBLE_EQ(min_val, 1.0);
}

// ============================================================================
// Norm Operations Tests
// ============================================================================

TEST(OpsTest, NormL1) {
  DVector<double> x(4);
  x[0] = 1.0;
  x[1] = -2.0;
  x[2] = 3.0;
  x[3] = -4.0;

  double norm1 = Norm(x, 1);

  EXPECT_DOUBLE_EQ(norm1, 10.0);  // 1 + 2 + 3 + 4 = 10
}

TEST(OpsTest, NormL2) {
  DVector<double> x(3);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 2.0;

  double norm = Norm(x, 2);

  EXPECT_DOUBLE_EQ(norm, 3.0);  // sqrt(9) = 3
}

TEST(OpsTest, NormL2Default) {
  DVector<double> x(3);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 2.0;

  double norm = Norm(x);  // Default p=2

  EXPECT_DOUBLE_EQ(norm, 3.0);  // sqrt(9) = 3
}

TEST(OpsTest, NormLinf) {
  DVector<double> x(4);
  x[0] = 1.0;
  x[1] = -5.0;
  x[2] = 3.0;
  x[3] = -2.0;

  double norminf = Norm(x, -1);

  EXPECT_DOUBLE_EQ(norminf, 5.0);  // max(|x_i|) = 5
}

TEST(OpsTest, NormLp) {
  DVector<double> x(3);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 2.0;

  double norm4 = Norm(x, 4);

  // ||x||_4 = (1^4 + 2^4 + 2^4)^(1/4) = (1 + 16 + 16)^(1/4) = 33^(1/4)
  EXPECT_NEAR(norm4, std::pow(33.0, 0.25), 1e-10);
}

TEST(OpsTest, Normalize) {
  DVector<double> x(3);
  x[0] = 3.0;
  x[1] = 0.0;
  x[2] = 4.0;

  DVector<double> y = Normalize(x);

  EXPECT_NEAR(y[0], 0.6, 1e-10);  // 3/5
  EXPECT_NEAR(y[1], 0.0, 1e-10);  // 0/5
  EXPECT_NEAR(y[2], 0.8, 1e-10);  // 4/5

  // Verify unit norm
  double norm = Norm(y);
  EXPECT_NEAR(norm, 1.0, 1e-10);
}

TEST(OpsTest, Dot) {
  DVector<double> a(4), b(4);
  a[0] = 1.0;
  a[1] = 2.0;
  a[2] = 3.0;
  a[3] = 4.0;
  b[0] = 5.0;
  b[1] = 6.0;
  b[2] = 7.0;
  b[3] = 8.0;

  double dot = Dot(a, b);

  EXPECT_DOUBLE_EQ(dot, 70.0);  // 1*5 + 2*6 + 3*7 + 4*8 = 70
}

// ============================================================================
// Matrix Operations Tests
// ============================================================================

TEST(OpsTest, MatrixOperations) {
  DMatrix<double> A(2, 3);
  A(0, 0) = 1.0;
  A(0, 1) = 2.0;
  A(0, 2) = 3.0;
  A(1, 0) = 4.0;
  A(1, 1) = 5.0;
  A(1, 2) = 6.0;

  DMatrix<double> B = Square(A);

  EXPECT_DOUBLE_EQ(B(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(B(0, 1), 4.0);
  EXPECT_DOUBLE_EQ(B(0, 2), 9.0);
  EXPECT_DOUBLE_EQ(B(1, 0), 16.0);
  EXPECT_DOUBLE_EQ(B(1, 1), 25.0);
  EXPECT_DOUBLE_EQ(B(1, 2), 36.0);

  double sum = Sum(A);
  EXPECT_DOUBLE_EQ(sum, 21.0);

  double mean = Mean(A);
  EXPECT_DOUBLE_EQ(mean, 3.5);
}

// ============================================================================
// Tensor Operations Tests
// ============================================================================

TEST(OpsTest, Transpose) {
  DMatrix<double> A(2, 3);
  A(0, 0) = 1.0;
  A(0, 1) = 2.0;
  A(0, 2) = 3.0;
  A(1, 0) = 4.0;
  A(1, 1) = 5.0;
  A(1, 2) = 6.0;

  DMatrix<double> AT(3, 2);
  Transpose(A, AT);

  EXPECT_DOUBLE_EQ(AT(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(AT(0, 1), 4.0);
  EXPECT_DOUBLE_EQ(AT(1, 0), 2.0);
  EXPECT_DOUBLE_EQ(AT(1, 1), 5.0);
  EXPECT_DOUBLE_EQ(AT(2, 0), 3.0);
  EXPECT_DOUBLE_EQ(AT(2, 1), 6.0);
}

TEST(OpsTest, TransposeFunctional) {
  DMatrix<double> A(2, 3);
  A(0, 0) = 1.0;
  A(0, 1) = 2.0;
  A(0, 2) = 3.0;
  A(1, 0) = 4.0;
  A(1, 1) = 5.0;
  A(1, 2) = 6.0;

  DMatrix<double> AT = Transpose(A);

  EXPECT_EQ(AT.GetExtent(0), 3);
  EXPECT_EQ(AT.GetExtent(1), 2);
  EXPECT_DOUBLE_EQ(AT(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(AT(1, 1), 5.0);
}

TEST(OpsTest, FoldAxis0) {
  DMatrix<double> M(3, 4);
  // Fill with values 0, 1, 2, ..., 11
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      M(i, j) = static_cast<double>(i * 4 + j);
    }
  }

  DVector<double> col_sums(4);
  Fold(M, col_sums, 0);  // Sum along rows

  // Column 0: 0 + 4 + 8 = 12
  // Column 1: 1 + 5 + 9 = 15
  // Column 2: 2 + 6 + 10 = 18
  // Column 3: 3 + 7 + 11 = 21
  EXPECT_DOUBLE_EQ(col_sums[0], 12.0);
  EXPECT_DOUBLE_EQ(col_sums[1], 15.0);
  EXPECT_DOUBLE_EQ(col_sums[2], 18.0);
  EXPECT_DOUBLE_EQ(col_sums[3], 21.0);
}

TEST(OpsTest, FoldAxis1) {
  DMatrix<double> M(3, 4);
  // Fill with values 0, 1, 2, ..., 11
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      M(i, j) = static_cast<double>(i * 4 + j);
    }
  }

  DVector<double> row_sums(3);
  Fold(M, row_sums, 1);  // Sum along columns

  // Row 0: 0 + 1 + 2 + 3 = 6
  // Row 1: 4 + 5 + 6 + 7 = 22
  // Row 2: 8 + 9 + 10 + 11 = 38
  EXPECT_DOUBLE_EQ(row_sums[0], 6.0);
  EXPECT_DOUBLE_EQ(row_sums[1], 22.0);
  EXPECT_DOUBLE_EQ(row_sums[2], 38.0);
}

TEST(OpsTest, FoldFunctional) {
  DMatrix<double> M(2, 3);
  M(0, 0) = 1.0;
  M(0, 1) = 2.0;
  M(0, 2) = 3.0;
  M(1, 0) = 4.0;
  M(1, 1) = 5.0;
  M(1, 2) = 6.0;

  DVector<double> row_sums = Fold(M, 1);

  EXPECT_EQ(row_sums.GetSize(), 2);
  EXPECT_DOUBLE_EQ(row_sums[0], 6.0);   // 1 + 2 + 3
  EXPECT_DOUBLE_EQ(row_sums[1], 15.0);  // 4 + 5 + 6
}

TEST(OpsTest, Unfold) {
  DVector<double> x(6);
  for (int i = 0; i < 6; ++i) {
    x[i] = static_cast<double>(i);
  }

  DMatrix<double> M(2, 3);
  Unfold(x, M);

  EXPECT_DOUBLE_EQ(M(0, 0), 0.0);
  EXPECT_DOUBLE_EQ(M(0, 1), 1.0);
  EXPECT_DOUBLE_EQ(M(0, 2), 2.0);
  EXPECT_DOUBLE_EQ(M(1, 0), 3.0);
  EXPECT_DOUBLE_EQ(M(1, 1), 4.0);
  EXPECT_DOUBLE_EQ(M(1, 2), 5.0);
}

TEST(OpsTest, UnfoldFunctional) {
  DVector<double> x(12);
  for (int i = 0; i < 12; ++i) {
    x[i] = static_cast<double>(i);
  }

  DMatrix<double> M = Unfold(x, 3, 4);

  EXPECT_EQ(M.GetExtent(0), 3);
  EXPECT_EQ(M.GetExtent(1), 4);
  EXPECT_DOUBLE_EQ(M(0, 0), 0.0);
  EXPECT_DOUBLE_EQ(M(2, 3), 11.0);
}

// ============================================================================
// In-place vs Functional Style Tests
// ============================================================================

TEST(OpsTest, InPlaceVsFunctional) {
  DVector<double> x(100);
  x = 2.0;

  // In-place style
  DVector<double> y1(100);
  Sqrt(x, y1);

  // Functional style
  DVector<double> y2 = Sqrt(x);

  // Results should be identical
  for (int i = 0; i < 100; ++i) {
    EXPECT_DOUBLE_EQ(y1[i], y2[i]);
  }
}

}  // namespace mdecpp
