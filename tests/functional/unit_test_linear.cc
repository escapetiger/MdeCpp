// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/functional/unit_test_linear.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>
#include <cmath>
#include "functional/linear.h"
#include "common/common.h"

namespace mdecpp {

// ============================================================================
// Constant Function Tests
// ============================================================================

template <typename MemType>
using ConstantTest = BaseTest<MemType>;

TYPED_TEST_SUITE(ConstantTest, AllMemoryTypes);

TYPED_TEST(ConstantTest, ConstructorAndAccessors) {
  Constant<real_t> f(3, 2, 5.0_r);

  EXPECT_EQ(f.GetNDims(), 3);
  EXPECT_EQ(f.GetNCodims(), 2);
  EXPECT_EQ(f.Value(), 5.0_r);
}

TYPED_TEST(ConstantTest, SetValue) {
  Constant<real_t> f(2, 3, 1.0_r);
  EXPECT_EQ(f.Value(), 1.0_r);

  f.SetValue(7.5_r);
  EXPECT_EQ(f.Value(), 7.5_r);
}

TYPED_TEST(ConstantTest, Evaluation) {
  Constant<real_t> f(3, 2, 4.0_r);

  // Create input: 3 points in 3D space
  DMatrix<real_t> X(this->kMemType, 3, 3);
  X << 1.0_r, 2.0_r, 3.0_r, 4.0_r, 5.0_r, 6.0_r, 7.0_r, 8.0_r, 9.0_r;

  // Create output: should be (2, 3) with all values = 4.0
  DMatrix<real_t> Y(this->kMemType, 2, 3);

  f.Eval(X, Y);

  // Copy back to host for verification
  const real_t* Y_result = Y.HostRead();

  // All values should be 4.0
  for (int i = 0; i < 6; ++i) {
    EXPECT_NEAR(Y_result[i], 4.0_r, 1e-10);
  }
}

TYPED_TEST(ConstantTest, Derivative) {
  Constant<real_t> f(3, 2, 4.0_r);

  // Create input points
  DMatrix<real_t> X(this->kMemType, 3, 2);
  X << 1.0_r, 2.0_r, 3.0_r, 4.0_r, 5.0_r, 6.0_r;

  // Create output for derivative w.r.t. dimension 1
  DMatrix<real_t> dY(this->kMemType, 2, 2);

  f.Diff(X, dY, 1);

  // Copy back to host
  const real_t* dY_result = dY.HostRead();

  // All derivatives should be 0
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(dY_result[i], 0.0_r, 1e-10);
  }
}

// ============================================================================
// Linear Function Tests
// ============================================================================

template <typename MemType>
using LinearTest = BaseTest<MemType>;

TYPED_TEST_SUITE(LinearTest, AllMemoryTypes);

TYPED_TEST(LinearTest, ConstructorAndDimensions) {
  Linear<real_t> f(3, 2);

  EXPECT_EQ(f.GetNDims(), 3);
  EXPECT_EQ(f.GetNCodims(), 2);
}

TYPED_TEST(LinearTest, SetGetMatrix) {
  Linear<real_t> f(3, 2);

  // Set matrix A to:
  // [1.0  2.0  3.0]
  // [4.0  5.0  6.0]
  // Column-major initialization: col0, col1, col2
  DMatrix<real_t> A(this->kMemType, 2, 3);
  A << 1.0_r, 4.0_r, 2.0_r, 5.0_r, 3.0_r, 6.0_r;
  f.SetA(A);

  const real_t* A_result = f.GetA().HostRead();

  EXPECT_EQ(A_result[0], 1.0_r);
  EXPECT_EQ(A_result[1], 4.0_r);
  EXPECT_EQ(A_result[2], 2.0_r);
  EXPECT_EQ(A_result[3], 5.0_r);
  EXPECT_EQ(A_result[4], 3.0_r);
  EXPECT_EQ(A_result[5], 6.0_r);
}

TYPED_TEST(LinearTest, SetIdentity) {
  Linear<real_t> f(3, 3);
  f.SetIdentity(2.0_r);

  // Check diagonal elements
  const real_t* A_result = f.GetA().HostRead();
  EXPECT_EQ(A_result[0], 2.0_r);
  EXPECT_EQ(A_result[4], 2.0_r);
  EXPECT_EQ(A_result[8], 2.0_r);

  // Check off-diagonal elements
  EXPECT_EQ(A_result[1], 0.0_r);
  EXPECT_EQ(A_result[2], 0.0_r);
  EXPECT_EQ(A_result[3], 0.0_r);
}

TYPED_TEST(LinearTest, Evaluation) {
  Linear<real_t> f(2, 2);

  // Set A to:
  // [1.0  2.0]
  // [3.0  4.0]
  // Column-major initialization: col0=[1,3], col1=[2,4]
  DMatrix<real_t> A(this->kMemType, 2, 2);
  A << 1.0_r, 3.0_r, 2.0_r, 4.0_r;
  f.SetA(A);

  // Input X = [[1.0, 2.0],
  //            [3.0, 4.0]] (2 points in 2D)
  // Column-major initialization: col0=[1,3], col1=[2,4]
  DMatrix<real_t> X(this->kMemType, 2, 2);
  X << 1.0_r, 3.0_r, 2.0_r, 4.0_r;

  DMatrix<real_t> Y(this->kMemType, 2, 2);
  f.Eval(X, Y);

  // Y = A*X = [[1*1+2*3, 1*2+2*4], = [[7,  10],
  //            [3*1+4*3, 3*2+4*4]]    [15, 22]]
  // Column-major result: col0=[7,15], col1=[10,22]
  const real_t* Y_result = Y.HostRead();

  EXPECT_NEAR(Y_result[0], 7.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 15.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 10.0_r, 1e-10);
  EXPECT_NEAR(Y_result[3], 22.0_r, 1e-10);
}

TYPED_TEST(LinearTest, Derivative) {
  Linear<real_t> f(3, 2);

  // Set matrix A to:
  // [1.0  2.0  3.0]
  // [4.0  5.0  6.0]
  // Column-major initialization: col0=[1,4], col1=[2,5], col2=[3,6]
  DMatrix<real_t> A(this->kMemType, 2, 3);
  A << 1.0_r, 4.0_r, 2.0_r, 5.0_r, 3.0_r, 6.0_r;
  f.SetA(A);

  DMatrix<real_t> X(this->kMemType, 3, 2);
  X << 1.0_r, 2.0_r, 3.0_r, 4.0_r, 5.0_r, 6.0_r;

  // Derivative w.r.t. dimension 1 should be A[:,1] = [2.0, 5.0]
  DMatrix<real_t> dY(this->kMemType, 2, 2);
  f.Diff(X, dY, 1);

  const real_t* dY_result = dY.HostRead();

  // All points should have same derivative (constant Jacobian)
  // Column-major result: each column is [2.0, 5.0]
  EXPECT_NEAR(dY_result[0], 2.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 5.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 2.0_r, 1e-10);
  EXPECT_NEAR(dY_result[3], 5.0_r, 1e-10);
}

// ============================================================================
// Affine Function Tests
// ============================================================================

template <typename MemType>
using AffineTest = BaseTest<MemType>;

TYPED_TEST_SUITE(AffineTest, AllMemoryTypes);

TYPED_TEST(AffineTest, ConstructorAndDimensions) {
  Affine<real_t> f(3, 2);

  EXPECT_EQ(f.GetNDims(), 3);
  EXPECT_EQ(f.GetNCodims(), 2);
}

TYPED_TEST(AffineTest, SetGetMatrixAndBias) {
  Affine<real_t> f(2, 2);

  // Set matrix A to:
  // [1.0  3.0]
  // [2.0  4.0]
  // Column-major initialization: col0=[1,2], col1=[3,4]
  DMatrix<real_t> A(this->kMemType, 2, 2);
  A << 1.0_r, 2.0_r, 3.0_r, 4.0_r;
  f.SetA(A);

  // Set bias b
  DVector<real_t> b(this->kMemType, 2);
  b << 5.0_r, 6.0_r;
  f.SetB(b);

  const real_t* A_result = f.GetA().HostRead();
  const real_t* b_result = f.GetB().HostRead();
  EXPECT_EQ(A_result[0], 1.0_r);
  EXPECT_EQ(A_result[1], 2.0_r);
  EXPECT_EQ(A_result[2], 3.0_r);
  EXPECT_EQ(A_result[3], 4.0_r);
  EXPECT_EQ(b_result[0], 5.0_r);
  EXPECT_EQ(b_result[1], 6.0_r);
}

TYPED_TEST(AffineTest, SetIdentity) {
  Affine<real_t> f(3, 3);
  f.SetIdentity(2.0_r, 3.0_r);

  // Check diagonal elements of A
  const real_t* A_result = f.GetA().HostRead();
  EXPECT_EQ(A_result[0], 2.0_r);
  EXPECT_EQ(A_result[4], 2.0_r);
  EXPECT_EQ(A_result[8], 2.0_r);

  // Check off-diagonal elements of A
  EXPECT_EQ(A_result[1], 0.0_r);
  EXPECT_EQ(A_result[2], 0.0_r);
  // Check bias b
  const real_t* b_result = f.GetB().HostRead();
  EXPECT_EQ(b_result[0], 3.0_r);
  EXPECT_EQ(b_result[1], 3.0_r);
  EXPECT_EQ(b_result[2], 3.0_r);
}

TYPED_TEST(AffineTest, Evaluation) {
  Affine<real_t> f(2, 2);

  // Set A to:
  // [1.0  2.0]
  // [3.0  4.0]
  // Column-major initialization: col0=[1,3], col1=[2,4]
  DMatrix<real_t> A(this->kMemType, 2, 2);
  A << 1.0_r, 3.0_r, 2.0_r, 4.0_r;
  f.SetA(A);

  // Set b to [5.0, 6.0]
  DVector<real_t> b(this->kMemType, 2);
  b << 5.0_r, 6.0_r;
  f.SetB(b);

  // Input X = [[1.0, 2.0],
  //            [3.0, 4.0]] (2 points in 2D)
  // Column-major initialization: col0=[1,3], col1=[2,4]
  DMatrix<real_t> X(this->kMemType, 2, 2);
  X << 1.0_r, 3.0_r, 2.0_r, 4.0_r;

  DMatrix<real_t> Y(this->kMemType, 2, 2);
  f.Eval(X, Y);

  // Y = A*X + b = [[1*1+2*3+5, 1*2+2*4+5], = [[12,  15],
  //                [3*1+4*3+6, 3*2+4*4+6]]    [21,  28]]
  // Column-major result: col0=[12,21], col1=[15,28]
  const real_t* Y_result = Y.HostRead();

  EXPECT_NEAR(Y_result[0], 12.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 21.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 15.0_r, 1e-10);
  EXPECT_NEAR(Y_result[3], 28.0_r, 1e-10);
}

TYPED_TEST(AffineTest, Derivative) {
  Affine<real_t> f(3, 2);

  // Set matrix A to:
  // [1.0  2.0  3.0]
  // [4.0  5.0  6.0]
  // Column-major initialization: col0=[1,4], col1=[2,5], col2=[3,6]
  DMatrix<real_t> A(this->kMemType, 2, 3);
  A << 1.0_r, 4.0_r, 2.0_r, 5.0_r, 3.0_r, 6.0_r;
  f.SetA(A);

  // Set bias (should not affect derivative)
  DVector<real_t> b(this->kMemType, 2);
  b << 10.0_r, 20.0_r;
  f.SetB(b);

  DMatrix<real_t> X(this->kMemType, 3, 2);
  X << 1.0_r, 2.0_r, 3.0_r, 4.0_r, 5.0_r, 6.0_r;

  // Derivative w.r.t. dimension 2 should be A[:,2] = [3.0, 6.0]
  DMatrix<real_t> dY(this->kMemType, 2, 2);
  f.Diff(X, dY, 2);

  const real_t* dY_result = dY.HostRead();

  // All points should have same derivative (constant Jacobian)
  // Column-major result: each column is [3.0, 6.0]
  EXPECT_NEAR(dY_result[0], 3.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 6.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 3.0_r, 1e-10);
  EXPECT_NEAR(dY_result[3], 6.0_r, 1e-10);
}

TYPED_TEST(AffineTest, DerivativeIndependentOfBias) {
  Affine<real_t> f1(2, 2);
  Affine<real_t> f2(2, 2);

  // Same A matrix for both
  // [[1.0, 3.0],
  //  [2.0, 4.0]]
  // Column-major initialization: col0=[1,2], col1=[3,4]
  DMatrix<real_t> A(this->kMemType, 2, 2);
  A << 1.0_r, 2.0_r, 3.0_r, 4.0_r;
  f1.SetA(A);
  f2.SetA(A);

  // Different bias
  DVector<real_t> b1(this->kMemType, 2);
  b1 << 0.0_r, 0.0_r;
  f1.SetB(b1);

  DVector<real_t> b2(this->kMemType, 2);
  b2 << 100.0_r, 200.0_r;
  f2.SetB(b2);

  DMatrix<real_t> X(this->kMemType, 2, 1);
  X << 1.0_r, 2.0_r;

  DMatrix<real_t> dY1(this->kMemType, 2, 1);
  DMatrix<real_t> dY2(this->kMemType, 2, 1);

  f1.Diff(X, dY1, 0);
  f2.Diff(X, dY2, 0);

  const real_t* dY1_result = dY1.HostRead();
  const real_t* dY2_result = dY2.HostRead();

  // Derivatives should be identical regardless of bias
  EXPECT_NEAR(dY1_result[0], dY2_result[0], 1e-10);
  EXPECT_NEAR(dY1_result[1], dY2_result[1], 1e-10);
}

}  // namespace mdecpp
