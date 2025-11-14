// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/algebra/unit_test_algops.cc
// Author: Yi Cai
// ============================================================================

#include <gtest/gtest.h>
#include <cmath>
#include "common.h"

namespace mdecpp {

// ============================================================================
// Typed Test Suite Definition
// ============================================================================

template <typename MemType>
using AlgOpsTest = BaseTest<MemType>;

TYPED_TEST_SUITE(AlgOpsTest, AllMemoryTypes);

// ============================================================================
// Unary Operations Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, Abs) {
  DVector<double> x(this->kMemType, 5);
  x << -1.0, 2.0, -3.0, 4.0, -5.0;

  DVector<double> y(this->kMemType, 5);
  Abs(x, y);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 2.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], 3.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], 4.0);
  EXPECT_DOUBLE_EQ(y_ptr[4], 5.0);
}

TYPED_TEST(AlgOpsTest, Sqrt) {
  DVector<double> x(this->kMemType, 4);
  x << 1.0, 4.0, 9.0, 16.0;

  DVector<double> y(this->kMemType, 4);
  Sqrt(x, y);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 2.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], 3.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], 4.0);
}

TYPED_TEST(AlgOpsTest, Exp) {
  DVector<double> x(this->kMemType, 3);
  x << 0.0, 1.0, 2.0;

  DVector<double> y(this->kMemType, 3);
  Exp(x, y);

  const double* y_ptr = y.Read(false);
  EXPECT_NEAR(y_ptr[0], 1.0, 1e-10);
  EXPECT_NEAR(y_ptr[1], std::exp(1.0), 1e-10);
  EXPECT_NEAR(y_ptr[2], std::exp(2.0), 1e-10);
}

TYPED_TEST(AlgOpsTest, Log) {
  DVector<double> x(this->kMemType, 3);
  x << 1.0, std::exp(1.0), std::exp(2.0);

  DVector<double> y(this->kMemType, 3);
  Log(x, y);

  const double* y_ptr = y.Read(false);
  EXPECT_NEAR(y_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(y_ptr[1], 1.0, 1e-10);
  EXPECT_NEAR(y_ptr[2], 2.0, 1e-10);
}

TYPED_TEST(AlgOpsTest, Log10) {
  DVector<double> x(this->kMemType, 4);
  x << 1.0, 10.0, 100.0, 1000.0;

  DVector<double> y(this->kMemType, 4);
  Log10(x, y);

  const double* y_ptr = y.Read(false);
  EXPECT_NEAR(y_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(y_ptr[1], 1.0, 1e-10);
  EXPECT_NEAR(y_ptr[2], 2.0, 1e-10);
  EXPECT_NEAR(y_ptr[3], 3.0, 1e-10);
}

TYPED_TEST(AlgOpsTest, TrigonometricFunctions) {
  DVector<double> x(this->kMemType, 3);
  x << 0.0, M_PI / 6.0, M_PI / 4.0;

  DVector<double> y_sin(this->kMemType, 3);
  DVector<double> y_cos(this->kMemType, 3);
  DVector<double> y_tan(this->kMemType, 3);

  Sin(x, y_sin);
  Cos(x, y_cos);
  Tan(x, y_tan);

  const double* sin_ptr = y_sin.Read(false);
  const double* cos_ptr = y_cos.Read(false);
  const double* tan_ptr = y_tan.Read(false);

  EXPECT_NEAR(sin_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(sin_ptr[1], 0.5, 1e-10);
  EXPECT_NEAR(sin_ptr[2], std::sqrt(2.0) / 2.0, 1e-10);

  EXPECT_NEAR(cos_ptr[0], 1.0, 1e-10);
  EXPECT_NEAR(cos_ptr[1], std::sqrt(3.0) / 2.0, 1e-10);
  EXPECT_NEAR(cos_ptr[2], std::sqrt(2.0) / 2.0, 1e-10);

  EXPECT_NEAR(tan_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(tan_ptr[1], 1.0 / std::sqrt(3.0), 1e-10);
  EXPECT_NEAR(tan_ptr[2], 1.0, 1e-10);
}

TYPED_TEST(AlgOpsTest, InverseTrigonometricFunctions) {
  DVector<double> x(this->kMemType, 3);
  x << 0.0, 0.5, 1.0;

  DVector<double> y_asin(this->kMemType, 3);
  DVector<double> y_acos(this->kMemType, 3);

  Asin(x, y_asin);
  Acos(x, y_acos);

  const double* asin_ptr = y_asin.Read(false);
  const double* acos_ptr = y_acos.Read(false);

  EXPECT_NEAR(asin_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(asin_ptr[1], M_PI / 6.0, 1e-10);
  EXPECT_NEAR(asin_ptr[2], M_PI / 2.0, 1e-10);

  EXPECT_NEAR(acos_ptr[0], M_PI / 2.0, 1e-10);
  EXPECT_NEAR(acos_ptr[1], M_PI / 3.0, 1e-10);
  EXPECT_NEAR(acos_ptr[2], 0.0, 1e-10);
}

TYPED_TEST(AlgOpsTest, Atan) {
  DVector<double> x(this->kMemType, 3);
  x << 0.0, 1.0, std::sqrt(3.0);

  DVector<double> y(this->kMemType, 3);
  Atan(x, y);

  const double* y_ptr = y.Read(false);
  EXPECT_NEAR(y_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(y_ptr[1], M_PI / 4.0, 1e-10);
  EXPECT_NEAR(y_ptr[2], M_PI / 3.0, 1e-10);
}

TYPED_TEST(AlgOpsTest, HyperbolicFunctions) {
  DVector<double> x(this->kMemType, 3);
  x << 0.0, 1.0, 2.0;

  DVector<double> y_sinh(this->kMemType, 3);
  DVector<double> y_cosh(this->kMemType, 3);
  DVector<double> y_tanh(this->kMemType, 3);

  Sinh(x, y_sinh);
  Cosh(x, y_cosh);
  Tanh(x, y_tanh);

  const double* sinh_ptr = y_sinh.Read(false);
  const double* cosh_ptr = y_cosh.Read(false);
  const double* tanh_ptr = y_tanh.Read(false);

  EXPECT_NEAR(sinh_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(sinh_ptr[1], std::sinh(1.0), 1e-10);
  EXPECT_NEAR(sinh_ptr[2], std::sinh(2.0), 1e-10);

  EXPECT_NEAR(cosh_ptr[0], 1.0, 1e-10);
  EXPECT_NEAR(cosh_ptr[1], std::cosh(1.0), 1e-10);
  EXPECT_NEAR(cosh_ptr[2], std::cosh(2.0), 1e-10);

  EXPECT_NEAR(tanh_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(tanh_ptr[1], std::tanh(1.0), 1e-10);
  EXPECT_NEAR(tanh_ptr[2], std::tanh(2.0), 1e-10);
}

TYPED_TEST(AlgOpsTest, Floor) {
  DVector<double> x(this->kMemType, 5);
  x << 1.5, 2.8, -1.3, -2.7, 3.0;

  DVector<double> y(this->kMemType, 5);
  Floor(x, y);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 2.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], -2.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], -3.0);
  EXPECT_DOUBLE_EQ(y_ptr[4], 3.0);
}

TYPED_TEST(AlgOpsTest, Ceil) {
  DVector<double> x(this->kMemType, 5);
  x << 1.5, 2.8, -1.3, -2.7, 3.0;

  DVector<double> y(this->kMemType, 5);
  Ceil(x, y);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 2.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 3.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], -1.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], -2.0);
  EXPECT_DOUBLE_EQ(y_ptr[4], 3.0);
}

TYPED_TEST(AlgOpsTest, Square) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, 2.0, 3.0, -4.0, 5.0;

  DVector<double> y(this->kMemType, 5);
  Square(x, y);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 4.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], 9.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], 16.0);
  EXPECT_DOUBLE_EQ(y_ptr[4], 25.0);
}

// ============================================================================
// Unary Operator Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, UnaryMinus) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, -2.0, 3.0, -4.0, 5.0;

  DVector<double> y = -x;

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], -1.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 2.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], -3.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], 4.0);
  EXPECT_DOUBLE_EQ(y_ptr[4], -5.0);
}

// ============================================================================
// Binary Arithmetic Operator Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, Addition_TensorTensor) {
  DVector<double> a(this->kMemType, 4);
  DVector<double> b(this->kMemType, 4);
  a << 1.0, 2.0, 3.0, 4.0;
  b << 5.0, 6.0, 7.0, 8.0;

  DVector<double> c = a + b;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 8.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 10.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 12.0);
}

TYPED_TEST(AlgOpsTest, Addition_TensorScalar) {
  DVector<double> a(this->kMemType, 4);
  a << 1.0, 2.0, 3.0, 4.0;

  DVector<double> c = a + 10.0;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 11.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 13.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 14.0);
}

TYPED_TEST(AlgOpsTest, Addition_ScalarTensor) {
  DVector<double> a(this->kMemType, 4);
  a << 1.0, 2.0, 3.0, 4.0;

  DVector<double> c = 10.0 + a;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 11.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 13.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 14.0);
}

TYPED_TEST(AlgOpsTest, Subtraction_TensorTensor) {
  DVector<double> a(this->kMemType, 4);
  DVector<double> b(this->kMemType, 4);
  a << 10.0, 20.0, 30.0, 40.0;
  b << 5.0, 6.0, 7.0, 8.0;

  DVector<double> c = a - b;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 5.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 14.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 23.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 32.0);
}

TYPED_TEST(AlgOpsTest, Subtraction_TensorScalar) {
  DVector<double> a(this->kMemType, 4);
  a << 10.0, 20.0, 30.0, 40.0;

  DVector<double> c = a - 5.0;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 5.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 15.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 25.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 35.0);
}

TYPED_TEST(AlgOpsTest, Subtraction_ScalarTensor) {
  DVector<double> a(this->kMemType, 4);
  a << 1.0, 2.0, 3.0, 4.0;

  DVector<double> c = 10.0 - a;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 9.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 8.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 7.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 6.0);
}

TYPED_TEST(AlgOpsTest, Multiplication_TensorTensor) {
  DVector<double> a(this->kMemType, 4);
  DVector<double> b(this->kMemType, 4);
  a << 2.0, 3.0, 4.0, 5.0;
  b << 3.0, 4.0, 5.0, 6.0;

  DVector<double> c = a * b;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 20.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 30.0);
}

TYPED_TEST(AlgOpsTest, Multiplication_TensorScalar) {
  DVector<double> a(this->kMemType, 4);
  a << 2.0, 3.0, 4.0, 5.0;

  DVector<double> c = a * 3.0;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 9.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 15.0);
}

TYPED_TEST(AlgOpsTest, Multiplication_ScalarTensor) {
  DVector<double> a(this->kMemType, 4);
  a << 2.0, 3.0, 4.0, 5.0;

  DVector<double> c = 3.0 * a;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 9.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 15.0);
}

TYPED_TEST(AlgOpsTest, Division_TensorTensor) {
  DVector<double> a(this->kMemType, 4);
  DVector<double> b(this->kMemType, 4);
  a << 12.0, 15.0, 20.0, 30.0;
  b << 3.0, 5.0, 4.0, 6.0;

  DVector<double> c = a / b;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 4.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 3.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 5.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 5.0);
}

TYPED_TEST(AlgOpsTest, Division_TensorScalar) {
  DVector<double> a(this->kMemType, 4);
  a << 12.0, 15.0, 20.0, 30.0;

  DVector<double> c = a / 5.0;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 2.4);
  EXPECT_DOUBLE_EQ(c_ptr[1], 3.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 4.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 6.0);
}

TYPED_TEST(AlgOpsTest, Division_ScalarTensor) {
  DVector<double> a(this->kMemType, 4);
  a << 2.0, 4.0, 5.0, 10.0;

  DVector<double> c = 20.0 / a;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 10.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 5.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 4.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 2.0);
}

// ============================================================================
// Comparison Operator Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, Equality) {
  DVector<double> a(this->kMemType, 4);
  DVector<double> b(this->kMemType, 4);
  DVector<double> c(this->kMemType, 4);
  a << 1.0, 2.0, 3.0, 4.0;
  b << 1.0, 2.0, 3.0, 4.0;
  c << 1.0, 2.0, 3.0, 5.0;

  EXPECT_TRUE(a == b);
  EXPECT_FALSE(a == c);
}

TYPED_TEST(AlgOpsTest, Inequality) {
  DVector<double> a(this->kMemType, 4);
  DVector<double> b(this->kMemType, 4);
  DVector<double> c(this->kMemType, 4);
  a << 1.0, 2.0, 3.0, 4.0;
  b << 1.0, 2.0, 3.0, 4.0;
  c << 1.0, 2.0, 3.0, 5.0;

  EXPECT_FALSE(a != b);
  EXPECT_TRUE(a != c);
}

// ============================================================================
// Binary Operation Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, MaxBinary) {
  DVector<double> a(this->kMemType, 5);
  DVector<double> b(this->kMemType, 5);
  a << 1.0, 5.0, 3.0, 8.0, 2.0;
  b << 3.0, 2.0, 6.0, 4.0, 7.0;

  DVector<double> c(this->kMemType, 5);
  Max(a, b, c);

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 3.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 5.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 8.0);
  EXPECT_DOUBLE_EQ(c_ptr[4], 7.0);
}

TYPED_TEST(AlgOpsTest, MinBinary) {
  DVector<double> a(this->kMemType, 5);
  DVector<double> b(this->kMemType, 5);
  a << 1.0, 5.0, 3.0, 8.0, 2.0;
  b << 3.0, 2.0, 6.0, 4.0, 7.0;

  DVector<double> c(this->kMemType, 5);
  Min(a, b, c);

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 2.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 3.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 4.0);
  EXPECT_DOUBLE_EQ(c_ptr[4], 2.0);
}

TYPED_TEST(AlgOpsTest, PowArrayArray) {
  DVector<double> base(this->kMemType, 4);
  DVector<double> exp(this->kMemType, 4);
  base << 2.0, 3.0, 4.0, 5.0;
  exp << 2.0, 3.0, 2.0, 1.0;

  DVector<double> result(this->kMemType, 4);
  Pow(base, exp, result);

  const double* result_ptr = result.Read(false);
  EXPECT_DOUBLE_EQ(result_ptr[0], 4.0);
  EXPECT_DOUBLE_EQ(result_ptr[1], 27.0);
  EXPECT_DOUBLE_EQ(result_ptr[2], 16.0);
  EXPECT_DOUBLE_EQ(result_ptr[3], 5.0);
}

TYPED_TEST(AlgOpsTest, PowArrayScalar) {
  DVector<double> base(this->kMemType, 4);
  base << 2.0, 3.0, 4.0, 5.0;

  DVector<double> result(this->kMemType, 4);
  Pow(base, 3.0, result);

  const double* result_ptr = result.Read(false);
  EXPECT_DOUBLE_EQ(result_ptr[0], 8.0);
  EXPECT_DOUBLE_EQ(result_ptr[1], 27.0);
  EXPECT_DOUBLE_EQ(result_ptr[2], 64.0);
  EXPECT_DOUBLE_EQ(result_ptr[3], 125.0);
}

// ============================================================================
// Reduction Operation Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, Sum) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, 2.0, 3.0, 4.0, 5.0;

  double sum = Sum(x);
  EXPECT_DOUBLE_EQ(sum, 15.0);
}

TYPED_TEST(AlgOpsTest, Product) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, 2.0, 3.0, 4.0, 5.0;

  double prod = Product(x);
  EXPECT_DOUBLE_EQ(prod, 120.0);
}

TYPED_TEST(AlgOpsTest, Mean) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, 2.0, 3.0, 4.0, 5.0;

  double mean = Mean(x);
  EXPECT_DOUBLE_EQ(mean, 3.0);
}

TYPED_TEST(AlgOpsTest, MaxReduction) {
  DVector<double> x(this->kMemType, 5);
  x << 3.0, 7.0, 2.0, 9.0, 4.0;

  double max_val = Max(x);
  EXPECT_DOUBLE_EQ(max_val, 9.0);
}

TYPED_TEST(AlgOpsTest, MinReduction) {
  DVector<double> x(this->kMemType, 5);
  x << 3.0, 7.0, 2.0, 9.0, 4.0;

  double min_val = Min(x);
  EXPECT_DOUBLE_EQ(min_val, 2.0);
}

// ============================================================================
// Norm Operation Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, NormL1) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, -2.0, 3.0, -4.0, 5.0;

  double l1 = Norm(x, 1);
  EXPECT_DOUBLE_EQ(l1, 15.0);
}

TYPED_TEST(AlgOpsTest, NormL2) {
  DVector<double> x(this->kMemType, 3);
  x << 3.0, 4.0, 0.0;

  double l2 = Norm(x, 2);
  EXPECT_DOUBLE_EQ(l2, 5.0);

  double l2_default = Norm(x);
  EXPECT_DOUBLE_EQ(l2_default, 5.0);
}

TYPED_TEST(AlgOpsTest, NormLinf) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, -7.0, 3.0, -4.0, 5.0;

  double linf = Norm(x, -1);
  EXPECT_DOUBLE_EQ(linf, 7.0);
}

TYPED_TEST(AlgOpsTest, NormLp) {
  DVector<double> x(this->kMemType, 3);
  x << 1.0, 2.0, 2.0;

  double l3 = Norm(x, 3);
  EXPECT_NEAR(l3, std::pow(1.0 + 8.0 + 8.0, 1.0 / 3.0), 1e-10);
}

TYPED_TEST(AlgOpsTest, Normalize) {
  DVector<double> x(this->kMemType, 3);
  x << 3.0, 4.0, 0.0;

  DVector<double> y(this->kMemType, 3);
  Normalize(x, y, 2);

  const double* y_ptr = y.Read(false);
  EXPECT_NEAR(y_ptr[0], 0.6, 1e-10);
  EXPECT_NEAR(y_ptr[1], 0.8, 1e-10);
  EXPECT_NEAR(y_ptr[2], 0.0, 1e-10);

  double norm = Norm(y, 2);
  EXPECT_NEAR(norm, 1.0, 1e-10);
}

// ============================================================================
// Dot Product Test
// ============================================================================

TYPED_TEST(AlgOpsTest, Dot) {
  DVector<double> a(this->kMemType, 5);
  DVector<double> b(this->kMemType, 5);
  a << 1.0, 2.0, 3.0, 4.0, 5.0;
  b << 2.0, 3.0, 4.0, 5.0, 6.0;

  double dot = Dot(a, b);
  EXPECT_DOUBLE_EQ(dot, 2.0 + 6.0 + 12.0 + 20.0 + 30.0);
}

// ============================================================================
// Matrix Operation Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, MatMul_MatrixMatrix) {
  // A: 3x4, B: 4x2, C: 3x2
  DMatrix<double> A(this->kMemType, 3, 4);
  DMatrix<double> B(this->kMemType, 4, 2);

  // Initialize A (column-major)
  A << 1.0, 2.0, 3.0,      // Column 0
       4.0, 5.0, 6.0,      // Column 1
       7.0, 8.0, 9.0,      // Column 2
       10.0, 11.0, 12.0;   // Column 3

  // Initialize B (column-major)
  B << 1.0, 2.0, 3.0, 4.0,  // Column 0
       5.0, 6.0, 7.0, 8.0;  // Column 1

  DMatrix<double> C(this->kMemType, 3, 2);
  MatMul(A, B, C);

  const double* C_ptr = C.Read(false);
  // C(0,0) = A(0,:) • B(:,0) = 1*1 + 4*2 + 7*3 + 10*4 = 1+8+21+40 = 70
  // C(1,0) = A(1,:) • B(:,0) = 2*1 + 5*2 + 8*3 + 11*4 = 2+10+24+44 = 80
  // C(2,0) = A(2,:) • B(:,0) = 3*1 + 6*2 + 9*3 + 12*4 = 3+12+27+48 = 90
  // C(0,1) = A(0,:) • B(:,1) = 1*5 + 4*6 + 7*7 + 10*8 = 5+24+49+80 = 158
  // C(1,1) = A(1,:) • B(:,1) = 2*5 + 5*6 + 8*7 + 11*8 = 10+30+56+88 = 184
  // C(2,1) = A(2,:) • B(:,1) = 3*5 + 6*6 + 9*7 + 12*8 = 15+36+63+96 = 210

  EXPECT_DOUBLE_EQ(C_ptr[0], 70.0);   // C(0,0)
  EXPECT_DOUBLE_EQ(C_ptr[1], 80.0);   // C(1,0)
  EXPECT_DOUBLE_EQ(C_ptr[2], 90.0);   // C(2,0)
  EXPECT_DOUBLE_EQ(C_ptr[3], 158.0);  // C(0,1)
  EXPECT_DOUBLE_EQ(C_ptr[4], 184.0);  // C(1,1)
  EXPECT_DOUBLE_EQ(C_ptr[5], 210.0);  // C(2,1)
}

TYPED_TEST(AlgOpsTest, MatMul_MatrixVector) {
  // A: 3x4, x: 4, y: 3
  DMatrix<double> A(this->kMemType, 3, 4);
  DVector<double> x(this->kMemType, 4);

  // Initialize A (column-major)
  A << 1.0, 2.0, 3.0,      // Column 0
       4.0, 5.0, 6.0,      // Column 1
       7.0, 8.0, 9.0,      // Column 2
       10.0, 11.0, 12.0;   // Column 3

  x << 1.0, 2.0, 3.0, 4.0;

  DVector<double> y(this->kMemType, 3);
  MatMul(A, x, y);

  const double* y_ptr = y.Read(false);
  // y(0) = A(0,:) • x = 1*1 + 4*2 + 7*3 + 10*4 = 1+8+21+40 = 70
  // y(1) = A(1,:) • x = 2*1 + 5*2 + 8*3 + 11*4 = 2+10+24+44 = 80
  // y(2) = A(2,:) • x = 3*1 + 6*2 + 9*3 + 12*4 = 3+12+27+48 = 90

  EXPECT_DOUBLE_EQ(y_ptr[0], 70.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 80.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], 90.0);
}

}  // namespace mdecpp
