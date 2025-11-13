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
using ConstantTest = BackendTest<MemType>;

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
  auto X = this->template CreateMatrix<real_t>(3, 3);
  real_t X_data[] = {1.0_r, 2.0_r, 3.0_r,
                     4.0_r, 5.0_r, 6.0_r,
                     7.0_r, 8.0_r, 9.0_r};
  this->InitMatrix(X, X_data);

  // Create output: should be (2, 3) with all values = 4.0
  auto Y = this->template CreateMatrix<real_t>(2, 3);

  f.Eval(X, Y);

  // Copy back to host for verification
  DMatrix<real_t> Y_host(MemoryType::kHost, 2, 3);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // All values should be 4.0
  for (int i = 0; i < 6; ++i) {
    EXPECT_NEAR(Y_result[i], 4.0_r, 1e-10);
  }
}

TYPED_TEST(ConstantTest, Derivative) {
  Constant<real_t> f(3, 2, 4.0_r);

  // Create input points
  auto X = this->template CreateMatrix<real_t>(3, 2);
  real_t X_data[] = {1.0_r, 2.0_r, 3.0_r,
                     4.0_r, 5.0_r, 6.0_r};
  this->InitMatrix(X, X_data);

  // Create output for derivative w.r.t. dimension 1
  auto dY = this->template CreateMatrix<real_t>(2, 2);

  f.Diff(X, dY, 1);

  // Copy back to host
  DMatrix<real_t> dY_host(MemoryType::kHost, 2, 2);
  dY_host.CopyFrom(dY);
  const real_t* dY_result = dY_host.Read();

  // All derivatives should be 0
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(dY_result[i], 0.0_r, 1e-10);
  }
}

// ============================================================================
// Linear Function Tests
// ============================================================================

template <typename MemType>
using LinearTest = BackendTest<MemType>;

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
  f.SetA(0, 0, 1.0_r);
  f.SetA(0, 1, 2.0_r);
  f.SetA(0, 2, 3.0_r);
  f.SetA(1, 0, 4.0_r);
  f.SetA(1, 1, 5.0_r);
  f.SetA(1, 2, 6.0_r);

  EXPECT_EQ(f.GetA(0, 0), 1.0_r);
  EXPECT_EQ(f.GetA(0, 1), 2.0_r);
  EXPECT_EQ(f.GetA(0, 2), 3.0_r);
  EXPECT_EQ(f.GetA(1, 0), 4.0_r);
  EXPECT_EQ(f.GetA(1, 1), 5.0_r);
  EXPECT_EQ(f.GetA(1, 2), 6.0_r);
}

TYPED_TEST(LinearTest, SetIdentity) {
  Linear<real_t> f(3, 3);
  f.SetIdentity(2.0_r);

  // Check diagonal elements
  EXPECT_EQ(f.GetA(0, 0), 2.0_r);
  EXPECT_EQ(f.GetA(1, 1), 2.0_r);
  EXPECT_EQ(f.GetA(2, 2), 2.0_r);

  // Check off-diagonal elements
  EXPECT_EQ(f.GetA(0, 1), 0.0_r);
  EXPECT_EQ(f.GetA(0, 2), 0.0_r);
  EXPECT_EQ(f.GetA(1, 0), 0.0_r);
}

TYPED_TEST(LinearTest, Evaluation) {
  Linear<real_t> f(2, 2);

  // Set A to:
  // [1.0  2.0]
  // [3.0  4.0]
  f.SetA(0, 0, 1.0_r);
  f.SetA(0, 1, 2.0_r);
  f.SetA(1, 0, 3.0_r);
  f.SetA(1, 1, 4.0_r);

  // Input X = [[1.0, 2.0],
  //            [3.0, 4.0]] (2 points in 2D)
  auto X = this->template CreateMatrix<real_t>(2, 2);
  real_t X_data[] = {1.0_r, 3.0_r,
                     2.0_r, 4.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(2, 2);
  f.Eval(X, Y);

  // Y = A*X = [[1*1+2*3, 1*2+2*4], = [[7,  10],
  //            [3*1+4*3, 3*2+4*4]]    [15, 22]]
  DMatrix<real_t> Y_host(MemoryType::kHost, 2, 2);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  EXPECT_NEAR(Y_result[0], 7.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 15.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 10.0_r, 1e-10);
  EXPECT_NEAR(Y_result[3], 22.0_r, 1e-10);
}

TYPED_TEST(LinearTest, Derivative) {
  Linear<real_t> f(3, 2);

  // Set matrix A
  f.SetA(0, 0, 1.0_r);
  f.SetA(0, 1, 2.0_r);
  f.SetA(0, 2, 3.0_r);
  f.SetA(1, 0, 4.0_r);
  f.SetA(1, 1, 5.0_r);
  f.SetA(1, 2, 6.0_r);

  auto X = this->template CreateMatrix<real_t>(3, 2);
  real_t X_data[] = {1.0_r, 2.0_r, 3.0_r,
                     4.0_r, 5.0_r, 6.0_r};
  this->InitMatrix(X, X_data);

  // Derivative w.r.t. dimension 1 should be A[:,1] = [2.0, 5.0]
  auto dY = this->template CreateMatrix<real_t>(2, 2);
  f.Diff(X, dY, 1);

  DMatrix<real_t> dY_host(MemoryType::kHost, 2, 2);
  dY_host.CopyFrom(dY);
  const real_t* dY_result = dY_host.Read();

  // All points should have same derivative (constant Jacobian)
  EXPECT_NEAR(dY_result[0], 2.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 5.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 2.0_r, 1e-10);
  EXPECT_NEAR(dY_result[3], 5.0_r, 1e-10);
}

// ============================================================================
// Affine Function Tests
// ============================================================================

template <typename MemType>
using AffineTest = BackendTest<MemType>;

TYPED_TEST_SUITE(AffineTest, AllMemoryTypes);

TYPED_TEST(AffineTest, ConstructorAndDimensions) {
  Affine<real_t> f(3, 2);

  EXPECT_EQ(f.GetNDims(), 3);
  EXPECT_EQ(f.GetNCodims(), 2);
}

TYPED_TEST(AffineTest, SetGetMatrixAndBias) {
  Affine<real_t> f(2, 2);

  // Set matrix A
  f.SetA(0, 0, 1.0_r);
  f.SetA(0, 1, 2.0_r);
  f.SetA(1, 0, 3.0_r);
  f.SetA(1, 1, 4.0_r);

  // Set bias b
  f.SetB(0, 5.0_r);
  f.SetB(1, 6.0_r);

  EXPECT_EQ(f.GetA(0, 0), 1.0_r);
  EXPECT_EQ(f.GetA(0, 1), 2.0_r);
  EXPECT_EQ(f.GetA(1, 0), 3.0_r);
  EXPECT_EQ(f.GetA(1, 1), 4.0_r);
  EXPECT_EQ(f.GetB(0), 5.0_r);
  EXPECT_EQ(f.GetB(1), 6.0_r);
}

TYPED_TEST(AffineTest, SetIdentity) {
  Affine<real_t> f(3, 3);
  f.SetIdentity(2.0_r, 3.0_r);

  // Check diagonal elements of A
  EXPECT_EQ(f.GetA(0, 0), 2.0_r);
  EXPECT_EQ(f.GetA(1, 1), 2.0_r);
  EXPECT_EQ(f.GetA(2, 2), 2.0_r);

  // Check off-diagonal elements of A
  EXPECT_EQ(f.GetA(0, 1), 0.0_r);
  EXPECT_EQ(f.GetA(1, 0), 0.0_r);

  // Check bias b
  EXPECT_EQ(f.GetB(0), 3.0_r);
  EXPECT_EQ(f.GetB(1), 3.0_r);
  EXPECT_EQ(f.GetB(2), 3.0_r);
}

TYPED_TEST(AffineTest, Evaluation) {
  Affine<real_t> f(2, 2);

  // Set A to:
  // [1.0  2.0]
  // [3.0  4.0]
  f.SetA(0, 0, 1.0_r);
  f.SetA(0, 1, 2.0_r);
  f.SetA(1, 0, 3.0_r);
  f.SetA(1, 1, 4.0_r);

  // Set b to [5.0, 6.0]
  f.SetB(0, 5.0_r);
  f.SetB(1, 6.0_r);

  // Input X = [[1.0, 2.0],
  //            [3.0, 4.0]] (2 points in 2D)
  auto X = this->template CreateMatrix<real_t>(2, 2);
  real_t X_data[] = {1.0_r, 3.0_r,
                     2.0_r, 4.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(2, 2);
  f.Eval(X, Y);

  // Y = A*X + b = [[1*1+2*3+5, 1*2+2*4+5], = [[12,  15],
  //                [3*1+4*3+6, 3*2+4*4+6]]    [21,  28]]
  DMatrix<real_t> Y_host(MemoryType::kHost, 2, 2);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  EXPECT_NEAR(Y_result[0], 12.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 21.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 15.0_r, 1e-10);
  EXPECT_NEAR(Y_result[3], 28.0_r, 1e-10);
}

TYPED_TEST(AffineTest, Derivative) {
  Affine<real_t> f(3, 2);

  // Set matrix A
  f.SetA(0, 0, 1.0_r);
  f.SetA(0, 1, 2.0_r);
  f.SetA(0, 2, 3.0_r);
  f.SetA(1, 0, 4.0_r);
  f.SetA(1, 1, 5.0_r);
  f.SetA(1, 2, 6.0_r);

  // Set bias (should not affect derivative)
  f.SetB(0, 10.0_r);
  f.SetB(1, 20.0_r);

  auto X = this->template CreateMatrix<real_t>(3, 2);
  real_t X_data[] = {1.0_r, 2.0_r, 3.0_r,
                     4.0_r, 5.0_r, 6.0_r};
  this->InitMatrix(X, X_data);

  // Derivative w.r.t. dimension 2 should be A[:,2] = [3.0, 6.0]
  auto dY = this->template CreateMatrix<real_t>(2, 2);
  f.Diff(X, dY, 2);

  DMatrix<real_t> dY_host(MemoryType::kHost, 2, 2);
  dY_host.CopyFrom(dY);
  const real_t* dY_result = dY_host.Read();

  // All points should have same derivative (constant Jacobian)
  EXPECT_NEAR(dY_result[0], 3.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 6.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 3.0_r, 1e-10);
  EXPECT_NEAR(dY_result[3], 6.0_r, 1e-10);
}

TYPED_TEST(AffineTest, DerivativeIndependentOfBias) {
  Affine<real_t> f1(2, 2);
  Affine<real_t> f2(2, 2);

  // Same A matrix for both
  f1.SetA(0, 0, 1.0_r);
  f1.SetA(0, 1, 2.0_r);
  f1.SetA(1, 0, 3.0_r);
  f1.SetA(1, 1, 4.0_r);

  f2.SetA(0, 0, 1.0_r);
  f2.SetA(0, 1, 2.0_r);
  f2.SetA(1, 0, 3.0_r);
  f2.SetA(1, 1, 4.0_r);

  // Different bias
  f1.SetB(0, 0.0_r);
  f1.SetB(1, 0.0_r);

  f2.SetB(0, 100.0_r);
  f2.SetB(1, 200.0_r);

  auto X = this->template CreateMatrix<real_t>(2, 1);
  real_t X_data[] = {1.0_r, 2.0_r};
  this->InitMatrix(X, X_data);

  auto dY1 = this->template CreateMatrix<real_t>(2, 1);
  auto dY2 = this->template CreateMatrix<real_t>(2, 1);

  f1.Diff(X, dY1, 0);
  f2.Diff(X, dY2, 0);

  DMatrix<real_t> dY1_host(MemoryType::kHost, 2, 1);
  DMatrix<real_t> dY2_host(MemoryType::kHost, 2, 1);
  dY1_host.CopyFrom(dY1);
  dY2_host.CopyFrom(dY2);

  const real_t* dY1_result = dY1_host.Read();
  const real_t* dY2_result = dY2_host.Read();

  // Derivatives should be identical regardless of bias
  EXPECT_NEAR(dY1_result[0], dY2_result[0], 1e-10);
  EXPECT_NEAR(dY1_result[1], dY2_result[1], 1e-10);
}

}  // namespace mdecpp
