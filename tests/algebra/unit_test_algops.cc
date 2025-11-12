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
#include "common.h"

namespace mdecpp {

// ============================================================================
// Typed Test Suite Definition
// ============================================================================

template <typename MemType>
using AlgOpsTest = BackendTest<MemType>;

TYPED_TEST_SUITE(AlgOpsTest, AllMemoryTypes);

// ============================================================================
// Unary Operations Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, Abs) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {-1.0, 2.0, -3.0, 4.0, -5.0};
  this->InitVector(x, x_data);

  auto y = Abs(x);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 2.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], 3.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], 4.0);
  EXPECT_DOUBLE_EQ(y_ptr[4], 5.0);
}

TYPED_TEST(AlgOpsTest, Sqrt) {
  auto x = this->template CreateVector<double>(4);
  double x_data[4] = {1.0, 4.0, 9.0, 16.0};
  this->InitVector(x, x_data);

  auto y = Sqrt(x);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 2.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], 3.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], 4.0);
}

TYPED_TEST(AlgOpsTest, Exp) {
  auto x = this->template CreateVector<double>(3);
  double x_data[3] = {0.0, 1.0, 2.0};
  this->InitVector(x, x_data);

  auto y = Exp(x);

  const double* y_ptr = y.Read(false);
  EXPECT_NEAR(y_ptr[0], 1.0, 1e-10);
  EXPECT_NEAR(y_ptr[1], std::exp(1.0), 1e-10);
  EXPECT_NEAR(y_ptr[2], std::exp(2.0), 1e-10);
}

TYPED_TEST(AlgOpsTest, Log) {
  auto x = this->template CreateVector<double>(3);
  double x_data[3] = {1.0, std::exp(1.0), std::exp(2.0)};
  this->InitVector(x, x_data);

  auto y = Log(x);

  const double* y_ptr = y.Read(false);
  EXPECT_NEAR(y_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(y_ptr[1], 1.0, 1e-10);
  EXPECT_NEAR(y_ptr[2], 2.0, 1e-10);
}

TYPED_TEST(AlgOpsTest, Log10) {
  auto x = this->template CreateVector<double>(4);
  double x_data[4] = {1.0, 10.0, 100.0, 1000.0};
  this->InitVector(x, x_data);

  auto y = Log10(x);

  const double* y_ptr = y.Read(false);
  EXPECT_NEAR(y_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(y_ptr[1], 1.0, 1e-10);
  EXPECT_NEAR(y_ptr[2], 2.0, 1e-10);
  EXPECT_NEAR(y_ptr[3], 3.0, 1e-10);
}

TYPED_TEST(AlgOpsTest, TrigonometricFunctions) {
  auto x = this->template CreateVector<double>(3);
  double x_data[3] = {0.0, M_PI / 6.0, M_PI / 4.0};
  this->InitVector(x, x_data);

  auto y_sin = Sin(x);
  auto y_cos = Cos(x);
  auto y_tan = Tan(x);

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
  auto x = this->template CreateVector<double>(3);
  double x_data[3] = {0.0, 0.5, 1.0};
  this->InitVector(x, x_data);

  auto y_asin = Asin(x);
  auto y_acos = Acos(x);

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
  auto x = this->template CreateVector<double>(3);
  double x_data[3] = {0.0, 1.0, std::sqrt(3.0)};
  this->InitVector(x, x_data);

  auto y = Atan(x);

  const double* y_ptr = y.Read(false);
  EXPECT_NEAR(y_ptr[0], 0.0, 1e-10);
  EXPECT_NEAR(y_ptr[1], M_PI / 4.0, 1e-10);
  EXPECT_NEAR(y_ptr[2], M_PI / 3.0, 1e-10);
}

TYPED_TEST(AlgOpsTest, HyperbolicFunctions) {
  auto x = this->template CreateVector<double>(3);
  double x_data[3] = {0.0, 1.0, 2.0};
  this->InitVector(x, x_data);

  auto y_sinh = Sinh(x);
  auto y_cosh = Cosh(x);
  auto y_tanh = Tanh(x);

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
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {1.5, 2.8, -1.3, -2.7, 3.0};
  this->InitVector(x, x_data);

  auto y = Floor(x);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 2.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], -2.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], -3.0);
  EXPECT_DOUBLE_EQ(y_ptr[4], 3.0);
}

TYPED_TEST(AlgOpsTest, Ceil) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {1.5, 2.8, -1.3, -2.7, 3.0};
  this->InitVector(x, x_data);

  auto y = Ceil(x);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 2.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 3.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], -1.0);
  EXPECT_DOUBLE_EQ(y_ptr[3], -2.0);
  EXPECT_DOUBLE_EQ(y_ptr[4], 3.0);
}

TYPED_TEST(AlgOpsTest, Square) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {1.0, 2.0, 3.0, -4.0, 5.0};
  this->InitVector(x, x_data);

  auto y = Square(x);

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
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {1.0, -2.0, 3.0, -4.0, 5.0};
  this->InitVector(x, x_data);

  auto y = -x;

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
  auto a = this->template CreateVector<double>(4);
  auto b = this->template CreateVector<double>(4);
  double a_data[4] = {1.0, 2.0, 3.0, 4.0};
  double b_data[4] = {5.0, 6.0, 7.0, 8.0};
  this->InitVector(a, a_data);
  this->InitVector(b, b_data);

  auto c = a + b;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 8.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 10.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 12.0);
}

TYPED_TEST(AlgOpsTest, Addition_TensorScalar) {
  auto a = this->template CreateVector<double>(4);
  double a_data[4] = {1.0, 2.0, 3.0, 4.0};
  this->InitVector(a, a_data);

  auto c = a + 10.0;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 11.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 13.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 14.0);
}

TYPED_TEST(AlgOpsTest, Addition_ScalarTensor) {
  auto a = this->template CreateVector<double>(4);
  double a_data[4] = {1.0, 2.0, 3.0, 4.0};
  this->InitVector(a, a_data);

  auto c = 10.0 + a;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 11.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 13.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 14.0);
}

TYPED_TEST(AlgOpsTest, Subtraction_TensorTensor) {
  auto a = this->template CreateVector<double>(4);
  auto b = this->template CreateVector<double>(4);
  double a_data[4] = {10.0, 20.0, 30.0, 40.0};
  double b_data[4] = {5.0, 6.0, 7.0, 8.0};
  this->InitVector(a, a_data);
  this->InitVector(b, b_data);

  auto c = a - b;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 5.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 14.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 23.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 32.0);
}

TYPED_TEST(AlgOpsTest, Subtraction_TensorScalar) {
  auto a = this->template CreateVector<double>(4);
  double a_data[4] = {10.0, 20.0, 30.0, 40.0};
  this->InitVector(a, a_data);

  auto c = a - 5.0;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 5.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 15.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 25.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 35.0);
}

TYPED_TEST(AlgOpsTest, Subtraction_ScalarTensor) {
  auto a = this->template CreateVector<double>(4);
  double a_data[4] = {1.0, 2.0, 3.0, 4.0};
  this->InitVector(a, a_data);

  auto c = 10.0 - a;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 9.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 8.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 7.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 6.0);
}

TYPED_TEST(AlgOpsTest, Multiplication_TensorTensor) {
  auto a = this->template CreateVector<double>(4);
  auto b = this->template CreateVector<double>(4);
  double a_data[4] = {2.0, 3.0, 4.0, 5.0};
  double b_data[4] = {3.0, 4.0, 5.0, 6.0};
  this->InitVector(a, a_data);
  this->InitVector(b, b_data);

  auto c = a * b;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 20.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 30.0);
}

TYPED_TEST(AlgOpsTest, Multiplication_TensorScalar) {
  auto a = this->template CreateVector<double>(4);
  double a_data[4] = {2.0, 3.0, 4.0, 5.0};
  this->InitVector(a, a_data);

  auto c = a * 3.0;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 9.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 15.0);
}

TYPED_TEST(AlgOpsTest, Multiplication_ScalarTensor) {
  auto a = this->template CreateVector<double>(4);
  double a_data[4] = {2.0, 3.0, 4.0, 5.0};
  this->InitVector(a, a_data);

  auto c = 3.0 * a;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 9.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 12.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 15.0);
}

TYPED_TEST(AlgOpsTest, Division_TensorTensor) {
  auto a = this->template CreateVector<double>(4);
  auto b = this->template CreateVector<double>(4);
  double a_data[4] = {12.0, 15.0, 20.0, 30.0};
  double b_data[4] = {3.0, 5.0, 4.0, 6.0};
  this->InitVector(a, a_data);
  this->InitVector(b, b_data);

  auto c = a / b;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 4.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 3.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 5.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 5.0);
}

TYPED_TEST(AlgOpsTest, Division_TensorScalar) {
  auto a = this->template CreateVector<double>(4);
  double a_data[4] = {12.0, 15.0, 20.0, 30.0};
  this->InitVector(a, a_data);

  auto c = a / 5.0;

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 2.4);
  EXPECT_DOUBLE_EQ(c_ptr[1], 3.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 4.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 6.0);
}

TYPED_TEST(AlgOpsTest, Division_ScalarTensor) {
  auto a = this->template CreateVector<double>(4);
  double a_data[4] = {2.0, 4.0, 5.0, 10.0};
  this->InitVector(a, a_data);

  auto c = 20.0 / a;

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
  auto a = this->template CreateVector<double>(4);
  auto b = this->template CreateVector<double>(4);
  auto c = this->template CreateVector<double>(4);
  double a_data[4] = {1.0, 2.0, 3.0, 4.0};
  double b_data[4] = {1.0, 2.0, 3.0, 4.0};
  double c_data[4] = {1.0, 2.0, 3.0, 5.0};
  this->InitVector(a, a_data);
  this->InitVector(b, b_data);
  this->InitVector(c, c_data);

  EXPECT_TRUE(a == b);
  EXPECT_FALSE(a == c);
}

TYPED_TEST(AlgOpsTest, Inequality) {
  auto a = this->template CreateVector<double>(4);
  auto b = this->template CreateVector<double>(4);
  auto c = this->template CreateVector<double>(4);
  double a_data[4] = {1.0, 2.0, 3.0, 4.0};
  double b_data[4] = {1.0, 2.0, 3.0, 4.0};
  double c_data[4] = {1.0, 2.0, 3.0, 5.0};
  this->InitVector(a, a_data);
  this->InitVector(b, b_data);
  this->InitVector(c, c_data);

  EXPECT_FALSE(a != b);
  EXPECT_TRUE(a != c);
}

// ============================================================================
// Binary Operation Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, MaxBinary) {
  auto a = this->template CreateVector<double>(5);
  auto b = this->template CreateVector<double>(5);
  double a_data[5] = {1.0, 5.0, 3.0, 8.0, 2.0};
  double b_data[5] = {3.0, 2.0, 6.0, 4.0, 7.0};
  this->InitVector(a, a_data);
  this->InitVector(b, b_data);

  auto c = Max(a, b);

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 3.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 5.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 6.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 8.0);
  EXPECT_DOUBLE_EQ(c_ptr[4], 7.0);
}

TYPED_TEST(AlgOpsTest, MinBinary) {
  auto a = this->template CreateVector<double>(5);
  auto b = this->template CreateVector<double>(5);
  double a_data[5] = {1.0, 5.0, 3.0, 8.0, 2.0};
  double b_data[5] = {3.0, 2.0, 6.0, 4.0, 7.0};
  this->InitVector(a, a_data);
  this->InitVector(b, b_data);

  auto c = Min(a, b);

  const double* c_ptr = c.Read(false);
  EXPECT_DOUBLE_EQ(c_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(c_ptr[1], 2.0);
  EXPECT_DOUBLE_EQ(c_ptr[2], 3.0);
  EXPECT_DOUBLE_EQ(c_ptr[3], 4.0);
  EXPECT_DOUBLE_EQ(c_ptr[4], 2.0);
}

TYPED_TEST(AlgOpsTest, PowArrayArray) {
  auto base = this->template CreateVector<double>(4);
  auto exp = this->template CreateVector<double>(4);
  double base_data[4] = {2.0, 3.0, 4.0, 5.0};
  double exp_data[4] = {2.0, 3.0, 2.0, 1.0};
  this->InitVector(base, base_data);
  this->InitVector(exp, exp_data);

  auto result = Pow(base, exp);

  const double* result_ptr = result.Read(false);
  EXPECT_DOUBLE_EQ(result_ptr[0], 4.0);
  EXPECT_DOUBLE_EQ(result_ptr[1], 27.0);
  EXPECT_DOUBLE_EQ(result_ptr[2], 16.0);
  EXPECT_DOUBLE_EQ(result_ptr[3], 5.0);
}

TYPED_TEST(AlgOpsTest, PowArrayScalar) {
  auto base = this->template CreateVector<double>(4);
  double base_data[4] = {2.0, 3.0, 4.0, 5.0};
  this->InitVector(base, base_data);

  auto result = Pow(base, 3.0);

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
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
  this->InitVector(x, x_data);

  double sum = Sum(x);
  EXPECT_DOUBLE_EQ(sum, 15.0);
}

TYPED_TEST(AlgOpsTest, Product) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
  this->InitVector(x, x_data);

  double prod = Product(x);
  EXPECT_DOUBLE_EQ(prod, 120.0);
}

TYPED_TEST(AlgOpsTest, Mean) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
  this->InitVector(x, x_data);

  double mean = Mean(x);
  EXPECT_DOUBLE_EQ(mean, 3.0);
}

TYPED_TEST(AlgOpsTest, MaxReduction) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {3.0, 7.0, 2.0, 9.0, 4.0};
  this->InitVector(x, x_data);

  double max_val = Max(x);
  EXPECT_DOUBLE_EQ(max_val, 9.0);
}

TYPED_TEST(AlgOpsTest, MinReduction) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {3.0, 7.0, 2.0, 9.0, 4.0};
  this->InitVector(x, x_data);

  double min_val = Min(x);
  EXPECT_DOUBLE_EQ(min_val, 2.0);
}

// ============================================================================
// Norm Operation Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, NormL1) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {1.0, -2.0, 3.0, -4.0, 5.0};
  this->InitVector(x, x_data);

  double l1 = Norm(x, 1);
  EXPECT_DOUBLE_EQ(l1, 15.0);
}

TYPED_TEST(AlgOpsTest, NormL2) {
  auto x = this->template CreateVector<double>(3);
  double x_data[3] = {3.0, 4.0, 0.0};
  this->InitVector(x, x_data);

  double l2 = Norm(x, 2);
  EXPECT_DOUBLE_EQ(l2, 5.0);

  double l2_default = Norm(x);
  EXPECT_DOUBLE_EQ(l2_default, 5.0);
}

TYPED_TEST(AlgOpsTest, NormLinf) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {1.0, -7.0, 3.0, -4.0, 5.0};
  this->InitVector(x, x_data);

  double linf = Norm(x, -1);
  EXPECT_DOUBLE_EQ(linf, 7.0);
}

TYPED_TEST(AlgOpsTest, NormLp) {
  auto x = this->template CreateVector<double>(3);
  double x_data[3] = {1.0, 2.0, 2.0};
  this->InitVector(x, x_data);

  double l3 = Norm(x, 3);
  EXPECT_NEAR(l3, std::pow(1.0 + 8.0 + 8.0, 1.0 / 3.0), 1e-10);
}

TYPED_TEST(AlgOpsTest, Normalize) {
  auto x = this->template CreateVector<double>(3);
  double x_data[3] = {3.0, 4.0, 0.0};
  this->InitVector(x, x_data);

  auto y = Normalize(x, 2);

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
  auto a = this->template CreateVector<double>(5);
  auto b = this->template CreateVector<double>(5);
  double a_data[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
  double b_data[5] = {2.0, 3.0, 4.0, 5.0, 6.0};
  this->InitVector(a, a_data);
  this->InitVector(b, b_data);

  double dot = Dot(a, b);
  EXPECT_DOUBLE_EQ(dot, 2.0 + 6.0 + 12.0 + 20.0 + 30.0);
}

// ============================================================================
// Matrix Operation Tests
// ============================================================================

TYPED_TEST(AlgOpsTest, MatMul_MatrixMatrix) {
  // A: 3x4, B: 4x2, C: 3x2
  auto A = this->template CreateMatrix<double>(3, 4);
  auto B = this->template CreateMatrix<double>(4, 2);

  // Initialize A (column-major)
  double A_data[12] = {
      1.0, 2.0, 3.0,      // Column 0
      4.0, 5.0, 6.0,      // Column 1
      7.0, 8.0, 9.0,      // Column 2
      10.0, 11.0, 12.0    // Column 3
  };
  this->InitMatrix(A, A_data);

  // Initialize B (column-major)
  double B_data[8] = {
      1.0, 2.0, 3.0, 4.0,  // Column 0
      5.0, 6.0, 7.0, 8.0   // Column 1
  };
  this->InitMatrix(B, B_data);

  auto C = MatMul(A, B);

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
  auto A = this->template CreateMatrix<double>(3, 4);
  auto x = this->template CreateVector<double>(4);

  // Initialize A (column-major)
  double A_data[12] = {
      1.0, 2.0, 3.0,      // Column 0
      4.0, 5.0, 6.0,      // Column 1
      7.0, 8.0, 9.0,      // Column 2
      10.0, 11.0, 12.0    // Column 3
  };
  this->InitMatrix(A, A_data);

  double x_data[4] = {1.0, 2.0, 3.0, 4.0};
  this->InitVector(x, x_data);

  auto y = MatMul(A, x);

  const double* y_ptr = y.Read(false);
  // y(0) = A(0,:) • x = 1*1 + 4*2 + 7*3 + 10*4 = 1+8+21+40 = 70
  // y(1) = A(1,:) • x = 2*1 + 5*2 + 8*3 + 11*4 = 2+10+24+44 = 80
  // y(2) = A(2,:) • x = 3*1 + 6*2 + 9*3 + 12*4 = 3+12+27+48 = 90

  EXPECT_DOUBLE_EQ(y_ptr[0], 70.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 80.0);
  EXPECT_DOUBLE_EQ(y_ptr[2], 90.0);
}

}  // namespace mdecpp
