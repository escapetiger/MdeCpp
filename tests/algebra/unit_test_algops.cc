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

}  // namespace mdecpp
