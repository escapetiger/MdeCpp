// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: tests/functional/unit_test_nonlinear.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include <cmath>

#include "functional/nonlinear.h"
#include "common/common.h"

namespace mdecpp {

// ============================================================================
// Maxwellian Tests
// ============================================================================

template <typename MemType>
using MaxwellianTest = BaseTest<MemType>;

TYPED_TEST_SUITE(MaxwellianTest, AllMemoryTypes);

TYPED_TEST(MaxwellianTest, ConstructorAndDimensions) {
  Maxwellian<real_t> f(3);

  EXPECT_EQ(f.GetNDims(), 3);
  EXPECT_EQ(f.GetNCodims(), 1);
  EXPECT_EQ(f.GetTemperature(), 1.0_r);
}

TYPED_TEST(MaxwellianTest, ConstructorWithTemperature) {
  Maxwellian<real_t> f(2, 0.5_r);

  EXPECT_EQ(f.GetNDims(), 2);
  EXPECT_EQ(f.GetTemperature(), 0.5_r);
}

TYPED_TEST(MaxwellianTest, ConstructorWithCenter) {
  DVector<real_t> center(this->kMemType, 2);
  center << 1.0_r, 2.0_r;

  Maxwellian<real_t> f(2, 1.0_r, &center);

  const DVector<real_t>& c = f.GetCenter();
  const real_t* c_data = c.HostRead();

  EXPECT_EQ(c_data[0], 1.0_r);
  EXPECT_EQ(c_data[1], 2.0_r);
}

TYPED_TEST(MaxwellianTest, EvaluationAtCenter) {
  // 1D Maxwellian centered at origin with T=1
  Maxwellian<real_t> f(1, 1.0_r);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 1, 1);
  f.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center: f(0) = 1/sqrt(2πT) = 1/sqrt(2π)
  real_t expected = 1.0_r / std::sqrt(2.0_r * M_PI);
  EXPECT_NEAR(Y_result[0], expected, 1e-10);
}

TYPED_TEST(MaxwellianTest, EvaluationTwoDimensional) {
  // 2D Maxwellian centered at origin with T=1
  Maxwellian<real_t> f(2, 1.0_r);

  DMatrix<real_t> X(this->kMemType, 2, 1);
  X << 0.0_r, 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 1, 1);
  f.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center: f(0,0) = 1/(2πT) = 1/(2π)
  real_t expected = 1.0_r / (2.0_r * M_PI);
  EXPECT_NEAR(Y_result[0], expected, 1e-10);
}

TYPED_TEST(MaxwellianTest, EvaluationAwayFromCenter) {
  // 1D Maxwellian centered at origin with T=1
  Maxwellian<real_t> f(1, 1.0_r);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 1.0_r;

  DMatrix<real_t> Y(this->kMemType, 1, 1);
  f.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // f(1) = 1/sqrt(2π) * exp(-1/2)
  real_t expected = std::exp(-0.5_r) / std::sqrt(2.0_r * M_PI);
  EXPECT_NEAR(Y_result[0], expected, 1e-10);
}

TYPED_TEST(MaxwellianTest, EvaluationShiftedCenter) {
  // 1D Maxwellian centered at x=2 with T=1
  DVector<real_t> center(this->kMemType, 1);
  center << 2.0_r;

  Maxwellian<real_t> f(1, 1.0_r, &center);

  // Evaluate at x=2 (the center)
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 2.0_r;

  DMatrix<real_t> Y(this->kMemType, 1, 1);
  f.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center: f(2) = 1/sqrt(2π)
  real_t expected = 1.0_r / std::sqrt(2.0_r * M_PI);
  EXPECT_NEAR(Y_result[0], expected, 1e-10);
}

TYPED_TEST(MaxwellianTest, EvaluationMultiplePoints) {
  // 1D Maxwellian centered at origin with T=1
  Maxwellian<real_t> f(1, 1.0_r);

  DMatrix<real_t> X(this->kMemType, 1, 3);
  X << -1.0_r, 0.0_r, 1.0_r;

  DMatrix<real_t> Y(this->kMemType, 1, 3);
  f.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  real_t norm = 1.0_r / std::sqrt(2.0_r * M_PI);

  // f(-1) = exp(-0.5) / sqrt(2π)
  EXPECT_NEAR(Y_result[0], std::exp(-0.5_r) * norm, 1e-10);

  // f(0) = 1 / sqrt(2π)
  EXPECT_NEAR(Y_result[1], norm, 1e-10);

  // f(1) = exp(-0.5) / sqrt(2π)
  EXPECT_NEAR(Y_result[2], std::exp(-0.5_r) * norm, 1e-10);
}

TYPED_TEST(MaxwellianTest, Symmetry) {
  // Maxwellian should be symmetric around its center
  Maxwellian<real_t> f(1, 1.0_r);

  DMatrix<real_t> X(this->kMemType, 1, 2);
  X << -2.0_r, 2.0_r;

  DMatrix<real_t> Y(this->kMemType, 1, 2);
  f.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // f(-2) should equal f(2)
  EXPECT_NEAR(Y_result[0], Y_result[1], 1e-10);
}

TYPED_TEST(MaxwellianTest, TemperatureScaling) {
  // Compare T=1 vs T=2
  Maxwellian<real_t> f1(1, 1.0_r);
  Maxwellian<real_t> f2(1, 2.0_r);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 1.0_r;

  DMatrix<real_t> Y1(this->kMemType, 1, 1);
  DMatrix<real_t> Y2(this->kMemType, 1, 1);

  f1.Eval(X, Y1);
  f2.Eval(X, Y2);

  const real_t* Y1_result = Y1.HostRead();
  const real_t* Y2_result = Y2.HostRead();

  // At x=1 with T=1: exp(-0.5) / sqrt(2π)
  real_t expected1 = std::exp(-0.5_r) / std::sqrt(2.0_r * M_PI);
  EXPECT_NEAR(Y1_result[0], expected1, 1e-10);

  // At x=1 with T=2: exp(-0.25) / sqrt(4π)
  real_t expected2 = std::exp(-0.25_r) / std::sqrt(4.0_r * M_PI);
  EXPECT_NEAR(Y2_result[0], expected2, 1e-10);

  // Higher temperature -> broader distribution
  // At x=1, the decay is slower but normalization is also lower
  // The relationship depends on the distance from center
}

TYPED_TEST(MaxwellianTest, DerivativeAtCenter) {
  // 1D Maxwellian centered at origin with T=1
  Maxwellian<real_t> f(1, 1.0_r);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> dY(this->kMemType, 1, 1);
  f.Diff(X, dY, 0);

  const real_t* dY_result = dY.HostRead();

  // At center, derivative should be 0 (symmetric)
  EXPECT_NEAR(dY_result[0], 0.0_r, 1e-10);
}

TYPED_TEST(MaxwellianTest, DerivativeAwayFromCenter) {
  // 1D Maxwellian centered at origin with T=1
  Maxwellian<real_t> f(1, 1.0_r);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 1.0_r;

  DMatrix<real_t> dY(this->kMemType, 1, 1);
  f.Diff(X, dY, 0);

  const real_t* dY_result = dY.HostRead();

  // ∂f/∂x = -x/T * f(x) = -1 * f(1)
  real_t f_val = std::exp(-0.5_r) / std::sqrt(2.0_r * M_PI);
  real_t expected = -f_val;

  EXPECT_NEAR(dY_result[0], expected, 1e-10);
}

TYPED_TEST(MaxwellianTest, DerivativeShiftedCenter) {
  // 1D Maxwellian centered at x=2 with T=1
  DVector<real_t> center(this->kMemType, 1);
  center << 2.0_r;

  Maxwellian<real_t> f(1, 1.0_r, &center);

  // Evaluate derivative at x=2 (the center)
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 2.0_r;

  DMatrix<real_t> dY(this->kMemType, 1, 1);
  f.Diff(X, dY, 0);

  const real_t* dY_result = dY.HostRead();

  // At center, derivative should be 0
  EXPECT_NEAR(dY_result[0], 0.0_r, 1e-10);
}

TYPED_TEST(MaxwellianTest, DerivativeTwoDimensional) {
  // 2D Maxwellian centered at origin with T=1
  Maxwellian<real_t> f(2, 1.0_r);

  DMatrix<real_t> X(this->kMemType, 2, 1);
  X << 1.0_r, 0.0_r;

  // Derivative w.r.t. x (dim=0)
  DMatrix<real_t> dY0(this->kMemType, 1, 1);
  f.Diff(X, dY0, 0);

  // Derivative w.r.t. y (dim=1)
  DMatrix<real_t> dY1(this->kMemType, 1, 1);
  f.Diff(X, dY1, 1);

  const real_t* dY0_result = dY0.HostRead();
  const real_t* dY1_result = dY1.HostRead();

  // f(1,0) = exp(-0.5) / (2π)
  real_t f_val = std::exp(-0.5_r) / (2.0_r * M_PI);

  // ∂f/∂x at (1,0) = -1 * f(1,0)
  EXPECT_NEAR(dY0_result[0], -f_val, 1e-10);

  // ∂f/∂y at (1,0) = 0 * f(1,0) = 0
  EXPECT_NEAR(dY1_result[0], 0.0_r, 1e-10);
}

TYPED_TEST(MaxwellianTest, SetTemperature) {
  Maxwellian<real_t> f(1, 1.0_r);

  f.SetTemperature(2.0_r);

  EXPECT_EQ(f.GetTemperature(), 2.0_r);

  // Test evaluation with new temperature
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 1, 1);
  f.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center with T=2: 1/sqrt(4π)
  real_t expected = 1.0_r / std::sqrt(4.0_r * M_PI);
  EXPECT_NEAR(Y_result[0], expected, 1e-10);
}

TYPED_TEST(MaxwellianTest, SetCenter) {
  Maxwellian<real_t> f(1, 1.0_r);

  DVector<real_t> new_center(this->kMemType, 1);
  new_center << 3.0_r;

  f.SetCenter(new_center);

  const DVector<real_t>& c = f.GetCenter();
  const real_t* c_data = c.HostRead();

  EXPECT_EQ(c_data[0], 3.0_r);

  // Test evaluation at new center
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 3.0_r;

  DMatrix<real_t> Y(this->kMemType, 1, 1);
  f.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center: 1/sqrt(2π)
  real_t expected = 1.0_r / std::sqrt(2.0_r * M_PI);
  EXPECT_NEAR(Y_result[0], expected, 1e-10);
}

}  // namespace mdecpp
