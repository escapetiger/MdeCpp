// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/algebra/unit_test_algops.cc
// Author: Yi Cai
// ============================================================================

#include <cmath>
#include "gtest/gtest.h"
#include "algebra/algops.h"

namespace mdecpp {

// ============================================================================
// Unary Operations Tests
// ============================================================================

TEST(AlgOpsTest, Abs) {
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

TEST(AlgOpsTest, Sqrt) {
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

TEST(AlgOpsTest, Exp) {
  DVector<double> x(3);
  x[0] = 0.0;
  x[1] = 1.0;
  x[2] = 2.0;

  DVector<double> y = Exp(x);

  EXPECT_NEAR(y[0], 1.0, 1e-10);
  EXPECT_NEAR(y[1], std::exp(1.0), 1e-10);
  EXPECT_NEAR(y[2], std::exp(2.0), 1e-10);
}

TEST(AlgOpsTest, Log) {
  DVector<double> x(3);
  x[0] = 1.0;
  x[1] = std::exp(1.0);
  x[2] = std::exp(2.0);

  DVector<double> y = Log(x);

  EXPECT_NEAR(y[0], 0.0, 1e-10);
  EXPECT_NEAR(y[1], 1.0, 1e-10);
  EXPECT_NEAR(y[2], 2.0, 1e-10);
}

TEST(AlgOpsTest, TrigonometricFunctions) {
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

TEST(AlgOpsTest, Square) {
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

TEST(AlgOpsTest, FloorAndCeil) {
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

TEST(AlgOpsTest, MaxBinary) {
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

TEST(AlgOpsTest, MinBinary) {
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

TEST(AlgOpsTest, PowBinary) {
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

TEST(AlgOpsTest, PowScalar) {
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

TEST(AlgOpsTest, Sum) {
  DVector<double> x(5);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 3.0;
  x[3] = 4.0;
  x[4] = 5.0;

  double sum = Sum(x);

  EXPECT_DOUBLE_EQ(sum, 15.0);
}

TEST(AlgOpsTest, Product) {
  DVector<double> x(4);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 3.0;
  x[3] = 4.0;

  double prod = Product(x);

  EXPECT_DOUBLE_EQ(prod, 24.0);
}

TEST(AlgOpsTest, Mean) {
  DVector<double> x(5);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 3.0;
  x[3] = 4.0;
  x[4] = 5.0;

  double mean = Mean(x);

  EXPECT_DOUBLE_EQ(mean, 3.0);
}

TEST(AlgOpsTest, MaxReduction) {
  DVector<double> x(5);
  x[0] = 1.0;
  x[1] = 5.0;
  x[2] = 3.0;
  x[3] = 2.0;
  x[4] = 4.0;

  double max_val = Max(x);

  EXPECT_DOUBLE_EQ(max_val, 5.0);
}

TEST(AlgOpsTest, MinReduction) {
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

TEST(AlgOpsTest, NormL1) {
  DVector<double> x(4);
  x[0] = 1.0;
  x[1] = -2.0;
  x[2] = 3.0;
  x[3] = -4.0;

  double norm1 = Norm(x, 1);

  EXPECT_DOUBLE_EQ(norm1, 10.0);  // 1 + 2 + 3 + 4 = 10
}

TEST(AlgOpsTest, NormL2) {
  DVector<double> x(3);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 2.0;

  double norm = Norm(x, 2);

  EXPECT_DOUBLE_EQ(norm, 3.0);  // sqrt(9) = 3
}

TEST(AlgOpsTest, NormL2Default) {
  DVector<double> x(3);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 2.0;

  double norm = Norm(x);  // Default p=2

  EXPECT_DOUBLE_EQ(norm, 3.0);  // sqrt(9) = 3
}

TEST(AlgOpsTest, NormLinf) {
  DVector<double> x(4);
  x[0] = 1.0;
  x[1] = -5.0;
  x[2] = 3.0;
  x[3] = -2.0;

  double norminf = Norm(x, -1);

  EXPECT_DOUBLE_EQ(norminf, 5.0);  // max(|x_i|) = 5
}

TEST(AlgOpsTest, NormLp) {
  DVector<double> x(3);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 2.0;

  double norm4 = Norm(x, 4);

  // ||x||_4 = (1^4 + 2^4 + 2^4)^(1/4) = (1 + 16 + 16)^(1/4) = 33^(1/4)
  EXPECT_NEAR(norm4, std::pow(33.0, 0.25), 1e-10);
}

TEST(AlgOpsTest, Normalize) {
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

TEST(AlgOpsTest, Dot) {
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

TEST(AlgOpsTest, MatrixOperations) {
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
// Arithmetic Operator Tests
// ============================================================================

// Test unary minus operator
TEST(AlgOpsTest, UnaryMinus) {
  VectorNi vec(5);
  for (int i = 0; i < 5; ++i) {
    vec[i] = i + 1;
  }

  VectorNi result = -vec;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], -(i + 1));
  }
}

// Test unary minus with double
TEST(AlgOpsTest, UnaryMinusDouble) {
  VectorNd vec(3);
  vec[0] = 1.5;
  vec[1] = -2.5;
  vec[2] = 3.0;

  VectorNd result = -vec;

  EXPECT_DOUBLE_EQ(result[0], -1.5);
  EXPECT_DOUBLE_EQ(result[1], 2.5);
  EXPECT_DOUBLE_EQ(result[2], -3.0);
}

// Test binary operator== operator
TEST(AlgOpsTest, EqualityOperator) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i;
    vec2[i] = i;
  }

  EXPECT_TRUE(vec1 == vec2);

  vec2[0] = 999;
  EXPECT_FALSE(vec1 == vec2);
}

// Test binary operator!= operator
TEST(AlgOpsTest, InequalityOperator) {
  VectorNi vec1(3);
  VectorNi vec2(3);

  vec1[0] = 1;
  vec1[1] = 2;
  vec1[2] = 3;
  vec2[0] = 1;
  vec2[1] = 2;
  vec2[2] = 4;

  EXPECT_TRUE(vec1 != vec2);

  vec2[2] = 3;
  EXPECT_FALSE(vec1 != vec2);
}

// Test binary operator+ with MArray
TEST(AlgOpsTest, OperatorPlusArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i;
    vec2[i] = i * 2;
  }

  VectorNi result = vec1 + vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], i + i * 2);
  }
}

// Test binary operator+ with scalar (array + scalar)
TEST(AlgOpsTest, OperatorPlusScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i;
  }

  VectorNi result = vec + 10;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], i + 10);
  }
}

// Test binary operator+ with scalar (scalar + array)
TEST(AlgOpsTest, OperatorScalarPlusArray) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i;
  }

  VectorNi result = 10 + vec;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], 10 + i);
  }
}

// Test binary operator- with MArray
TEST(AlgOpsTest, OperatorMinusArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i * 3;
    vec2[i] = i;
  }

  VectorNi result = vec1 - vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], i * 3 - i);
  }
}

// Test binary operator- with scalar (array - scalar)
TEST(AlgOpsTest, OperatorMinusScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i * 10;
  }

  VectorNi result = vec - 5;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], i * 10 - 5);
  }
}

// Test binary operator- with scalar (scalar - array)
TEST(AlgOpsTest, OperatorScalarMinusArray) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i;
  }

  VectorNi result = 20 - vec;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], 20 - i);
  }
}

// Test binary operator* with MArray
TEST(AlgOpsTest, OperatorTimesArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i + 1;
    vec2[i] = 2;
  }

  VectorNi result = vec1 * vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], (i + 1) * 2);
  }
}

// Test binary operator* with scalar (array * scalar)
TEST(AlgOpsTest, OperatorTimesScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i + 1;
  }

  VectorNi result = vec * 3;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], (i + 1) * 3);
  }
}

// Test binary operator* with scalar (scalar * array)
TEST(AlgOpsTest, OperatorScalarTimesArray) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i + 1;
  }

  VectorNi result = 3 * vec;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], 3 * (i + 1));
  }
}

// Test binary operator/ with MArray
TEST(AlgOpsTest, OperatorDivideArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = (i + 1) * 10;
    vec2[i] = 2;
  }

  VectorNi result = vec1 / vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], (i + 1) * 10 / 2);
  }
}

// Test binary operator/ with scalar (array / scalar)
TEST(AlgOpsTest, OperatorDivideScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = (i + 1) * 10;
  }

  VectorNi result = vec / 2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], (i + 1) * 10 / 2);
  }
}

// Test binary operator/ with scalar (scalar / array)
TEST(AlgOpsTest, OperatorScalarDivideArray) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i + 1;
  }

  VectorNi result = 100 / vec;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], 100 / (i + 1));
  }
}

// Test arithmetic operators with double
TEST(AlgOpsTest, ArithmeticOperatorsDouble) {
  VectorNd vec1(3);
  VectorNd vec2(3);

  vec1[0] = 1.5;
  vec1[1] = 2.5;
  vec1[2] = 3.5;
  vec2[0] = 0.5;
  vec2[1] = 1.0;
  vec2[2] = 1.5;

  VectorNd result_add = vec1 + vec2;
  EXPECT_DOUBLE_EQ(result_add[0], 2.0);
  EXPECT_DOUBLE_EQ(result_add[1], 3.5);
  EXPECT_DOUBLE_EQ(result_add[2], 5.0);

  VectorNd result_sub = vec1 - vec2;
  EXPECT_DOUBLE_EQ(result_sub[0], 1.0);
  EXPECT_DOUBLE_EQ(result_sub[1], 1.5);
  EXPECT_DOUBLE_EQ(result_sub[2], 2.0);

  VectorNd result_mul = vec1 * vec2;
  EXPECT_DOUBLE_EQ(result_mul[0], 0.75);
  EXPECT_DOUBLE_EQ(result_mul[1], 2.5);
  EXPECT_DOUBLE_EQ(result_mul[2], 5.25);

  VectorNd result_div = vec1 / vec2;
  EXPECT_DOUBLE_EQ(result_div[0], 3.0);
  EXPECT_DOUBLE_EQ(result_div[1], 2.5);
  EXPECT_DOUBLE_EQ(result_div[2], 7.0 / 3.0);
}

// Test chained arithmetic operations
TEST(AlgOpsTest, ChainedArithmeticOperations) {
  VectorNi vec1(3);
  VectorNi vec2(3);
  VectorNi vec3(3);

  vec1[0] = 10;
  vec1[1] = 20;
  vec1[2] = 30;
  vec2[0] = 2;
  vec2[1] = 3;
  vec2[2] = 4;
  vec3[0] = 1;
  vec3[1] = 1;
  vec3[2] = 1;

  VectorNi result = (vec1 + vec2) * vec3 - 5;

  EXPECT_EQ(result[0], (10 + 2) * 1 - 5);
  EXPECT_EQ(result[1], (20 + 3) * 1 - 5);
  EXPECT_EQ(result[2], (30 + 4) * 1 - 5);
}

}  // namespace mdecpp
