// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/functional/unit_test_basis.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>
#include <cmath>
#include "functional/basis.h"
#include "common/common.h"

namespace mdecpp {

// ============================================================================
// LegendreBasis Tests
// ============================================================================

template <typename MemType>
using LegendreBasisTest = BackendTest<MemType>;

TYPED_TEST_SUITE(LegendreBasisTest, AllMemoryTypes);

TYPED_TEST(LegendreBasisTest, ConstructorAndDimensions) {
  LegendreBasis<real_t> basis(3);

  EXPECT_EQ(basis.GetNDims(), 1);
  EXPECT_EQ(basis.GetNCodims(), 4);  // max_degree + 1
  EXPECT_EQ(basis.GetMaxDegree(), 3);
}

TYPED_TEST(LegendreBasisTest, EvaluationAtZero) {
  LegendreBasis<real_t> basis(2);

  // Test at x = 0
  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(3, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 3, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // P_0(0) = 1, P_1(0) = 0, P_2(0) = -0.5
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -0.5_r, 1e-10);
}

TYPED_TEST(LegendreBasisTest, EvaluationAtOne) {
  LegendreBasis<real_t> basis(3);

  // Test at x = 1
  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {1.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(4, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 4, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // All Legendre polynomials equal 1 at x = 1
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(Y_result[i], 1.0_r, 1e-10);
  }
}

TYPED_TEST(LegendreBasisTest, DerivativeAtZero) {
  LegendreBasis<real_t> basis(2);

  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto dY = this->template CreateMatrix<real_t>(3, 1);
  basis.Diff(X, dY, 0);

  DMatrix<real_t> dY_host(MemoryType::kHost, 3, 1);
  dY_host.CopyFrom(dY);
  const real_t* dY_result = dY_host.Read();

  // P'_0(0) = 0, P'_1(0) = 1, P'_2(0) = 0
  EXPECT_NEAR(dY_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 1.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 0.0_r, 1e-10);
}

TYPED_TEST(LegendreBasisTest, IntervalScaling) {
  // Test with custom interval [-2, 2]
  LegendreBasis<real_t, -2.0_r, 2.0_r, false> basis(2);

  // Test at x = 0 (center of [-2, 2])
  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(3, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 3, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // At center of interval, should match standard Legendre at 0
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -0.5_r, 1e-10);
}

TYPED_TEST(LegendreBasisTest, NormalizedBasis) {
  LegendreBasis<real_t, -1.0_r, 1.0_r, true> basis(2);

  // Check mass matrix
  const DVector<real_t>& mass = basis.GetMass();
  DVector<real_t> mass_host(MemoryType::kHost, 3);
  mass_host.CopyFrom(mass);
  const real_t* mass_data = mass_host.Read();

  // Normalized basis should have identity mass matrix
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(mass_data[i], 1.0_r, 1e-10);
  }
}

// ============================================================================
// ChebyshevBasis Tests
// ============================================================================

template <typename MemType>
using ChebyshevBasisTest = BackendTest<MemType>;

TYPED_TEST_SUITE(ChebyshevBasisTest, AllMemoryTypes);

TYPED_TEST(ChebyshevBasisTest, ConstructorAndDimensions) {
  ChebyshevBasis<real_t> basis(3);

  EXPECT_EQ(basis.GetNDims(), 1);
  EXPECT_EQ(basis.GetNCodims(), 4);
  EXPECT_EQ(basis.GetMaxDegree(), 3);
}

TYPED_TEST(ChebyshevBasisTest, EvaluationAtZero) {
  ChebyshevBasis<real_t> basis(2);

  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(3, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 3, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // T_0(0) = 1, T_1(0) = 0, T_2(0) = -1
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -1.0_r, 1e-10);
}

TYPED_TEST(ChebyshevBasisTest, EvaluationAtOne) {
  ChebyshevBasis<real_t> basis(3);

  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {1.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(4, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 4, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // All Chebyshev polynomials equal 1 at x = 1
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(Y_result[i], 1.0_r, 1e-10);
  }
}

TYPED_TEST(ChebyshevBasisTest, IntervalScaling) {
  // Test with custom interval [0, 1]
  ChebyshevBasis<real_t, 0.0_r, 1.0_r, false> basis(2);

  // Test at x = 0.5 (center of [0, 1], maps to 0 in [-1, 1])
  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.5_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(3, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 3, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // At center of interval, should match standard Chebyshev at 0
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -1.0_r, 1e-10);
}

// ============================================================================
// HermiteBasis Tests
// ============================================================================

template <typename MemType>
using HermiteBasisTest = BackendTest<MemType>;

TYPED_TEST_SUITE(HermiteBasisTest, AllMemoryTypes);

TYPED_TEST(HermiteBasisTest, ConstructorAndDimensions) {
  HermiteBasis<real_t> basis(3);

  EXPECT_EQ(basis.GetNDims(), 1);
  EXPECT_EQ(basis.GetNCodims(), 4);
  EXPECT_EQ(basis.GetMaxDegree(), 3);
}

TYPED_TEST(HermiteBasisTest, EvaluationAtZero) {
  HermiteBasis<real_t> basis(3);

  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(4, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 4, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // H_0(0) = 1, H_1(0) = 0, H_2(0) = -1, H_3(0) = 0
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[3], 0.0_r, 1e-10);
}

TYPED_TEST(HermiteBasisTest, DerivativeAtZero) {
  HermiteBasis<real_t> basis(2);

  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto dY = this->template CreateMatrix<real_t>(3, 1);
  basis.Diff(X, dY, 0);

  DMatrix<real_t> dY_host(MemoryType::kHost, 3, 1);
  dY_host.CopyFrom(dY);
  const real_t* dY_result = dY_host.Read();

  // H'_0(0) = 0, H'_1(0) = 1, H'_2(0) = 0
  EXPECT_NEAR(dY_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 1.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 0.0_r, 1e-10);
}

TYPED_TEST(HermiteBasisTest, NormalizedBasis) {
  HermiteBasis<real_t, true> basis(2);

  // Check mass matrix for normalized basis
  const DVector<real_t>& mass = basis.GetMass();
  DVector<real_t> mass_host(MemoryType::kHost, 3);
  mass_host.CopyFrom(mass);
  const real_t* mass_data = mass_host.Read();

  // Normalized basis should have identity mass matrix
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(mass_data[i], 1.0_r, 1e-10);
  }
}

// ============================================================================
// FourierBasis Tests
// ============================================================================

template <typename MemType>
using FourierBasisTest = BackendTest<MemType>;

TYPED_TEST_SUITE(FourierBasisTest, AllMemoryTypes);

TYPED_TEST(FourierBasisTest, ConstructorAndDimensions) {
  FourierBasis<real_t> basis(3);

  EXPECT_EQ(basis.GetNDims(), 1);
  EXPECT_EQ(basis.GetNCodims(), 7);  // 1 + 2*max_freq
  // Check that it constructs without errors
}

TYPED_TEST(FourierBasisTest, EvaluationAtZero) {
  FourierBasis<real_t> basis(2);

  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(5, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 5, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // At x = 0: [1, cos(0), sin(0), cos(0), sin(0)] = [1, 1, 0, 1, 0]
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[3], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[4], 0.0_r, 1e-10);
}

TYPED_TEST(FourierBasisTest, EvaluationAtPi) {
  FourierBasis<real_t> basis(1);

  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {static_cast<real_t>(M_PI)};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(3, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 3, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // At x = π: [1, cos(π), sin(π)] = [1, -1, 0]
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], -1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 0.0_r, 1e-10);
}

TYPED_TEST(FourierBasisTest, IntervalScaling) {
  // Test with custom interval [0, 1] (instead of [0, 2π])
  FourierBasis<real_t, 0.0_r, 1.0_r, false> basis(1);

  // Test at x = 0.5 (which should map to π in [0, 2π])
  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.5_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(3, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 3, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // ω = 2π/(1-0) = 2π, so at x=0.5: cos(2π*0.5) = cos(π) = -1
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], -1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 0.0_r, 1e-10);
}

TYPED_TEST(FourierBasisTest, Derivative) {
  FourierBasis<real_t> basis(1);

  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto dY = this->template CreateMatrix<real_t>(3, 1);
  basis.Diff(X, dY, 0);

  DMatrix<real_t> dY_host(MemoryType::kHost, 3, 1);
  dY_host.CopyFrom(dY);
  const real_t* dY_result = dY_host.Read();

  // At x = 0: [0, -sin(0), cos(0)] = [0, 0, 1]
  EXPECT_NEAR(dY_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 1.0_r, 1e-10);
}

// ============================================================================
// SphericalHarmonicBasis Tests
// ============================================================================

template <typename MemType>
using SphericalHarmonicBasisTest = BackendTest<MemType>;

TYPED_TEST_SUITE(SphericalHarmonicBasisTest, AllMemoryTypes);

TYPED_TEST(SphericalHarmonicBasisTest, ConstructorAndDimensions) {
  SphericalHarmonicBasis<real_t> basis(2);

  EXPECT_EQ(basis.GetNDims(), 2);    // (theta, phi)
  EXPECT_EQ(basis.GetNCodims(), 9);  // (max_l + 1)^2
  // Check that it constructs without errors
}

TYPED_TEST(SphericalHarmonicBasisTest, EvaluationAtNorthPole) {
  SphericalHarmonicBasis<real_t> basis(1);

  // North pole: theta = 0, phi = 0
  auto X = this->template CreateMatrix<real_t>(2, 1);
  real_t X_data[] = {0.0_r, 0.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(4, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 4, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // Y_0^0 = sqrt(1/(4π)), others depend on associated Legendre at cos(0)=1
  // Y_0^0 is constant
  real_t y00 = std::sqrt(1.0_r / (4.0_r * static_cast<real_t>(M_PI)));
  EXPECT_NEAR(Y_result[0], y00, 1e-6);
}

TYPED_TEST(SphericalHarmonicBasisTest, DimensionCheck) {
  SphericalHarmonicBasis<real_t> basis(3);

  // For max_l = 3, we should have (3+1)^2 = 16 basis functions
  EXPECT_EQ(basis.GetNCodims(), 16);
}

// ============================================================================
// RadialBasis Tests
// ============================================================================

template <typename MemType>
using RadialBasisTest = BackendTest<MemType>;

TYPED_TEST_SUITE(RadialBasisTest, AllMemoryTypes);

TYPED_TEST(RadialBasisTest, GaussianConstructorAndDimensions) {
  // Create dummy centers
  DMatrix<real_t> centers(MemoryType::kHost, 5, 3);
  real_t centers_data[15] = {0};
  centers.CopyFromHost(centers_data);

  RadialBasis<real_t> basis(3, 5, centers, 1.0_r,
                            RadialBasis<real_t>::KernelType::Gaussian);

  EXPECT_EQ(basis.GetNDims(), 3);
  EXPECT_EQ(basis.GetNCodims(), 5);
  EXPECT_EQ(basis.NCenters(), 5);
}

TYPED_TEST(RadialBasisTest, GaussianEvaluationAtCenter) {
  // Set centers
  DMatrix<real_t> centers(MemoryType::kHost, 3, 2);
  real_t centers_data[] = {0.0_r, 0.0_r, 1.0_r, 0.0_r, 0.0_r, 1.0_r};
  centers.CopyFromHost(centers_data);

  RadialBasis<real_t> basis(2, 3, centers, 1.0_r,
                            RadialBasis<real_t>::KernelType::Gaussian);

  // Evaluate at first center
  auto X = this->template CreateMatrix<real_t>(2, 1);
  real_t X_data[] = {0.0_r, 0.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(3, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 3, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // At center 0: exp(-ε²*0²) = exp(0) = 1
  // At center 1: exp(-ε²*1²) = exp(-1²*1²) = exp(-1)
  // At center 2: exp(-ε²*1²) = exp(-1²*1²) = exp(-1)
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-6);
  EXPECT_NEAR(Y_result[1], std::exp(-1.0_r), 1e-6);
  EXPECT_NEAR(Y_result[2], std::exp(-1.0_r), 1e-6);
}

TYPED_TEST(RadialBasisTest, MultiquadricEvaluation) {
  // Set centers
  DMatrix<real_t> centers(MemoryType::kHost, 2, 1);
  real_t centers_data[] = {0.0_r, 2.0_r};
  centers.CopyFromHost(centers_data);

  RadialBasis<real_t> basis(1, 2, centers, 1.0_r,
                            RadialBasis<real_t>::KernelType::Multiquadric);

  // Evaluate at x = 0
  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(2, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 2, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // At center 0: sqrt(0 + 1) = 1
  // At center 1 (distance 2): sqrt(4 + 1) = sqrt(5)
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-6);
  EXPECT_NEAR(Y_result[1], std::sqrt(5.0_r), 1e-6);
}

TYPED_TEST(RadialBasisTest, InverseMultiquadricEvaluation) {
  // Set centers
  DMatrix<real_t> centers(MemoryType::kHost, 2, 1);
  real_t centers_data[] = {0.0_r, 2.0_r};
  centers.CopyFromHost(centers_data);

  RadialBasis<real_t> basis(
      1, 2, centers, 1.0_r,
      RadialBasis<real_t>::KernelType::InverseMultiquadric);

  // Evaluate at x = 0
  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {0.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(2, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 2, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // At center 0: 1/sqrt(0 + 1) = 1
  // At center 1 (distance 2): 1/sqrt(4 + 1) = 1/sqrt(5)
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-6);
  EXPECT_NEAR(Y_result[1], 1.0_r / std::sqrt(5.0_r), 1e-6);
}

TYPED_TEST(RadialBasisTest, ThinPlateSplineEvaluation) {
  // Set centers
  DMatrix<real_t> centers(MemoryType::kHost, 2, 1);
  real_t centers_data[] = {0.0_r, 1.0_r};
  centers.CopyFromHost(centers_data);

  RadialBasis<real_t> basis(1, 2, centers, 1.0_r,
                            RadialBasis<real_t>::KernelType::ThinPlateSpline);

  // Evaluate at x = 2
  auto X = this->template CreateMatrix<real_t>(1, 1);
  real_t X_data[] = {2.0_r};
  this->InitMatrix(X, X_data);

  auto Y = this->template CreateMatrix<real_t>(2, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 2, 1);
  Y_host.CopyFrom(Y);
  const real_t* Y_result = Y_host.Read();

  // At center 0 (distance 2): r² log(r) = 4 log(2)
  // At center 1 (distance 1): r² log(r) = 1 log(1) = 0
  EXPECT_NEAR(Y_result[0], 4.0_r * std::log(2.0_r), 1e-6);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-6);
}

TYPED_TEST(RadialBasisTest, GetEpsilon) {
  // Create dummy centers
  DMatrix<real_t> centers(MemoryType::kHost, 3, 2);
  real_t centers_data[6] = {0};
  centers.CopyFromHost(centers_data);

  RadialBasis<real_t> basis(2, 3, centers, 2.5_r,
                            RadialBasis<real_t>::KernelType::Gaussian);

  EXPECT_EQ(basis.Epsilon(), 2.5_r);
}

}  // namespace mdecpp
