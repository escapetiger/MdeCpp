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
#include "common/common.h"
#include "functional/basis.h"

namespace mdecpp {

// ============================================================================
// LegendreBasis Tests
// ============================================================================

template <typename MemType>
using LegendreBasisTest = BaseTest<MemType>;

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
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 3, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // P_0(0) = 1, P_1(0) = 0, P_2(0) = -0.5
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -0.5_r, 1e-10);
}

TYPED_TEST(LegendreBasisTest, EvaluationAtOne) {
  LegendreBasis<real_t> basis(3);

  // Test at x = 1
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 1.0_r;

  DMatrix<real_t> Y(this->kMemType, 4, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // All Legendre polynomials equal 1 at x = 1
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(Y_result[i], 1.0_r, 1e-10);
  }
}

TYPED_TEST(LegendreBasisTest, DerivativeAtZero) {
  LegendreBasis<real_t> basis(2);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> dY(this->kMemType, 3, 1);
  basis.Diff(X, dY, 0);

  const real_t* dY_result = dY.HostRead();

  // P'_0(0) = 0, P'_1(0) = 1, P'_2(0) = 0
  EXPECT_NEAR(dY_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 1.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 0.0_r, 1e-10);
}

TYPED_TEST(LegendreBasisTest, IntervalScaling) {
  // Test with custom interval [-0.5, 0.5]
  LegendreBasis<real_t> basis(2, -0.5_r, 0.5_r, false);

  // Test at x = 0 (center of [-0.5, 0.5])
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 3, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center of interval, should match standard Legendre at 0
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -0.5_r, 1e-10);
}

TYPED_TEST(LegendreBasisTest, IntervalScalingDerivatives) {
  // Test derivatives on custom interval [-0.5, 0.5]
  // scale = 2/(high-low) = 2/1 = 2
  // So derivatives are scaled by powers of 2
  LegendreBasis<real_t> basis(3, -0.5_r, 0.5_r, false);

  // Test at x = 0 (center of interval)
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  // Test 1st derivative (scaled by 2^1 = 2)
  DMatrix<real_t> Y1(this->kMemType, 4, 1);
  basis.DiffK(X, Y1, 1);
  const real_t* Y1_result = Y1.HostRead();

  // P'_0(0) = 0, P'_1(0) = 1*2 = 2, P'_2(0) = 0, P'_3(0) = -1.5*2 = -3
  EXPECT_NEAR(Y1_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(Y1_result[1], 2.0_r, 1e-10);
  EXPECT_NEAR(Y1_result[2], 0.0_r, 1e-10);
  EXPECT_NEAR(Y1_result[3], -3.0_r, 1e-10);

  // Test 2nd derivative (scaled by 2^2 = 4)
  DMatrix<real_t> Y2(this->kMemType, 4, 1);
  basis.DiffK(X, Y2, 2);
  const real_t* Y2_result = Y2.HostRead();

  // P''_0(0) = 0, P''_1(0) = 0, P''_2(0) = 3*4 = 12, P''_3(0) = 0
  EXPECT_NEAR(Y2_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(Y2_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y2_result[2], 12.0_r, 1e-10);
  EXPECT_NEAR(Y2_result[3], 0.0_r, 1e-10);

  // Test 3rd derivative (scaled by 2^3 = 8)
  DMatrix<real_t> Y3(this->kMemType, 4, 1);
  basis.DiffK(X, Y3, 3);
  const real_t* Y3_result = Y3.HostRead();

  // P'''_0(0) = 0, P'''_1(0) = 0, P'''_2(0) = 0, P'''_3(0) = 15*8 = 120
  EXPECT_NEAR(Y3_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(Y3_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y3_result[2], 0.0_r, 1e-10);
  EXPECT_NEAR(Y3_result[3], 120.0_r, 1e-10);
}

TYPED_TEST(LegendreBasisTest, NormalizedBasis) {
  LegendreBasis<real_t> basis(2, -1, 1, true);

  // Check mass matrix
  const DVector<real_t>& mass = basis.GetMass();
  const real_t* mass_data = mass.HostRead();

  // Normalized basis should have identity mass matrix
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(mass_data[i], 1.0_r, 1e-10);
  }
}

TYPED_TEST(LegendreBasisTest, ArbitraryOrderDerivative) {
  LegendreBasis<real_t> basis(4);  // max_degree = 4

  // Test at x = 0
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  // Test 0-th derivative (should equal evaluation)
  DMatrix<real_t> Y0(this->kMemType, 5, 1);
  basis.DiffK(X, Y0, 0);
  const real_t* Y0_result = Y0.HostRead();

  // P_0(0) = 1, P_1(0) = 0, P_2(0) = -0.5, P_3(0) = 0, P_4(0) = 3/8
  EXPECT_NEAR(Y0_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y0_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y0_result[2], -0.5_r, 1e-10);
  EXPECT_NEAR(Y0_result[3], 0.0_r, 1e-10);
  EXPECT_NEAR(Y0_result[4], 3.0_r/8.0_r, 1e-10);

  // Test 1st derivative
  DMatrix<real_t> Y1(this->kMemType, 5, 1);
  basis.DiffK(X, Y1, 1);
  const real_t* Y1_result = Y1.HostRead();

  // P'_0(0) = 0, P'_1(0) = 1, P'_2(0) = 0, P'_3(0) = -3/2, P'_4(0) = 0
  EXPECT_NEAR(Y1_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(Y1_result[1], 1.0_r, 1e-10);
  EXPECT_NEAR(Y1_result[2], 0.0_r, 1e-10);
  EXPECT_NEAR(Y1_result[3], -1.5_r, 1e-10);
  EXPECT_NEAR(Y1_result[4], 0.0_r, 1e-10);

  // Test 2nd derivative
  DMatrix<real_t> Y2(this->kMemType, 5, 1);
  basis.DiffK(X, Y2, 2);
  const real_t* Y2_result = Y2.HostRead();

  // P''_0(0) = 0, P''_1(0) = 0, P''_2(0) = 3, P''_3(0) = 0, P''_4(0) = -15/2
  EXPECT_NEAR(Y2_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(Y2_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y2_result[2], 3.0_r, 1e-10);
  EXPECT_NEAR(Y2_result[3], 0.0_r, 1e-10);
  EXPECT_NEAR(Y2_result[4], -7.5_r, 1e-10);

  // Test 3rd derivative
  DMatrix<real_t> Y3(this->kMemType, 5, 1);
  basis.DiffK(X, Y3, 3);
  const real_t* Y3_result = Y3.HostRead();

  // P'''_0(0) = 0, P'''_1(0) = 0, P'''_2(0) = 0, P'''_3(0) = 15, P'''_4(0) = 0
  EXPECT_NEAR(Y3_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(Y3_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y3_result[2], 0.0_r, 1e-10);
  EXPECT_NEAR(Y3_result[3], 15.0_r, 1e-10);
  EXPECT_NEAR(Y3_result[4], 0.0_r, 1e-10);

  // Test 4th derivative
  DMatrix<real_t> Y4(this->kMemType, 5, 1);
  basis.DiffK(X, Y4, 4);
  const real_t* Y4_result = Y4.HostRead();

  // P^{(4)}_0 through P^{(4)}_3 = 0, P^{(4)}_4 = 105 (constant)
  EXPECT_NEAR(Y4_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(Y4_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y4_result[2], 0.0_r, 1e-10);
  EXPECT_NEAR(Y4_result[3], 0.0_r, 1e-10);
  EXPECT_NEAR(Y4_result[4], 105.0_r, 1e-10);

  // Test derivative order > max_degree (should all be zero)
  DMatrix<real_t> Y5(this->kMemType, 5, 1);
  basis.DiffK(X, Y5, 5);
  const real_t* Y5_result = Y5.HostRead();

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(Y5_result[i], 0.0_r, 1e-10);
  }
}

// ============================================================================
// ChebyshevBasis Tests
// ============================================================================

template <typename MemType>
using ChebyshevBasisTest = BaseTest<MemType>;

TYPED_TEST_SUITE(ChebyshevBasisTest, AllMemoryTypes);

TYPED_TEST(ChebyshevBasisTest, ConstructorAndDimensions) {
  ChebyshevBasis<real_t> basis(3);

  EXPECT_EQ(basis.GetNDims(), 1);
  EXPECT_EQ(basis.GetNCodims(), 4);
  EXPECT_EQ(basis.GetMaxDegree(), 3);
}

TYPED_TEST(ChebyshevBasisTest, EvaluationAtZero) {
  ChebyshevBasis<real_t> basis(2);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 3, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // T_0(0) = 1, T_1(0) = 0, T_2(0) = -1
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -1.0_r, 1e-10);
}

TYPED_TEST(ChebyshevBasisTest, EvaluationAtOne) {
  ChebyshevBasis<real_t> basis(3);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 1.0_r;

  DMatrix<real_t> Y(this->kMemType, 4, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // All Chebyshev polynomials equal 1 at x = 1
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(Y_result[i], 1.0_r, 1e-10);
  }
}

TYPED_TEST(ChebyshevBasisTest, IntervalScaling) {
  // Test with custom interval [0, 1]
  ChebyshevBasis<real_t> basis(2, 0.0_r, 1.0_r, false);

  // Test at x = 0.5 (center of [0, 1], maps to 0 in [-1, 1])
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.5_r;

  DMatrix<real_t> Y(this->kMemType, 3, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center of interval, should match standard Chebyshev at 0
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -1.0_r, 1e-10);
}

// ============================================================================
// HermiteBasis Tests
// ============================================================================

template <typename MemType>
using HermiteBasisTest = BaseTest<MemType>;

TYPED_TEST_SUITE(HermiteBasisTest, AllMemoryTypes);

TYPED_TEST(HermiteBasisTest, ConstructorAndDimensions) {
  HermiteBasis<real_t> basis(3);

  EXPECT_EQ(basis.GetNDims(), 1);
  EXPECT_EQ(basis.GetNCodims(), 4);
  EXPECT_EQ(basis.GetMaxDegree(), 3);
}

TYPED_TEST(HermiteBasisTest, EvaluationAtZero) {
  HermiteBasis<real_t> basis(3);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 4, 1);
  basis.Eval(X, Y);

  DMatrix<real_t> Y_host(MemoryType::kHost, 4, 1);
  const real_t* Y_result = Y.HostRead();

  // H_0(0) = 1, H_1(0) = 0, H_2(0) = -1, H_3(0) = 0
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], -1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[3], 0.0_r, 1e-10);
}

TYPED_TEST(HermiteBasisTest, DerivativeAtZero) {
  HermiteBasis<real_t> basis(2);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> dY(this->kMemType, 3, 1);
  basis.Diff(X, dY, 0);

  const real_t* dY_result = dY.HostRead();

  // H'_0(0) = 0, H'_1(0) = 1, H'_2(0) = 0
  EXPECT_NEAR(dY_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 1.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 0.0_r, 1e-10);
}

TYPED_TEST(HermiteBasisTest, NormalizedBasis) {
  HermiteBasis<real_t> basis(2, true);

  // Check mass matrix for normalized basis
  const DVector<real_t>& mass = basis.GetMass();
  const real_t* mass_data = mass.HostRead();

  // Normalized basis should have identity mass matrix
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(mass_data[i], 1.0_r, 1e-10);
  }
}

// ============================================================================
// FourierBasis Tests
// ============================================================================

template <typename MemType>
using FourierBasisTest = BaseTest<MemType>;

TYPED_TEST_SUITE(FourierBasisTest, AllMemoryTypes);

TYPED_TEST(FourierBasisTest, ConstructorAndDimensions) {
  FourierBasis<real_t> basis(3);

  EXPECT_EQ(basis.GetNDims(), 1);
  EXPECT_EQ(basis.GetNCodims(), 7);  // 1 + 2*max_freq
  // Check that it constructs without errors
}

TYPED_TEST(FourierBasisTest, EvaluationAtZero) {
  FourierBasis<real_t> basis(2);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 5, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At x = 0: [1, cos(0), sin(0), cos(0), sin(0)] = [1, 1, 0, 1, 0]
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[3], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[4], 0.0_r, 1e-10);
}

TYPED_TEST(FourierBasisTest, EvaluationAtPi) {
  FourierBasis<real_t> basis(1);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << static_cast<real_t>(M_PI);

  DMatrix<real_t> Y(this->kMemType, 3, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At x = π: [1, cos(π), sin(π)] = [1, -1, 0]
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], -1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 0.0_r, 1e-10);
}

TYPED_TEST(FourierBasisTest, IntervalScaling) {
  // Test with custom interval [0, 1] (instead of [0, 2π])
  FourierBasis<real_t> basis(1, 0.0_r, 1.0_r, false);

  // Test at x = 0.5 (which should map to π in [0, 2π])
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.5_r;

  DMatrix<real_t> Y(this->kMemType, 3, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // ω = 2π/(1-0) = 2π, so at x=0.5: cos(2π*0.5) = cos(π) = -1
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], -1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 0.0_r, 1e-10);
}

TYPED_TEST(FourierBasisTest, Derivative) {
  FourierBasis<real_t> basis(1);

  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> dY(this->kMemType, 3, 1);
  basis.Diff(X, dY, 0);

  const real_t* dY_result = dY.HostRead();

  // At x = 0: [0, -sin(0), cos(0)] = [0, 0, 1]
  EXPECT_NEAR(dY_result[0], 0.0_r, 1e-10);
  EXPECT_NEAR(dY_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(dY_result[2], 1.0_r, 1e-10);
}

// ============================================================================
// SphericalHarmonicBasis Tests
// ============================================================================

template <typename MemType>
using SphericalHarmonicBasisTest = BaseTest<MemType>;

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
  DMatrix<real_t> X(this->kMemType, 2, 1);
  X << 0.0_r, 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 4, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // Y_0^0 = sqrt(1/(4π)), others depend on associated Legendre at cos(0)=1
  // Y_0^0 is constant
  real_t y00 = std::sqrt(1.0_r / (4.0_r * M_PI));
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
using RadialBasisTest = BaseTest<MemType>;

TYPED_TEST_SUITE(RadialBasisTest, AllMemoryTypes);

TYPED_TEST(RadialBasisTest, GaussianConstructorAndDimensions) {
  // Create nodes matrix (n_dims × n_nodes = 3 × 5)
  DMatrix<real_t> nodes(this->kMemType, 3, 5);
  real_t nodes_data[15] = {0};
  nodes.CopyFromHost(nodes_data);

  RadialBasis<real_t> basis(nodes, 1.0_r,
                            RadialBasis<real_t>::Kernel::kGaussian);

  EXPECT_EQ(basis.GetNDims(), 3);
  EXPECT_EQ(basis.GetNCodims(), 5);
}

TYPED_TEST(RadialBasisTest, GaussianEvaluationAtCenter) {
  // Set nodes matrix (n_dims × n_nodes = 2 × 3)
  DMatrix<real_t> nodes(this->kMemType, 2, 3);
  real_t nodes_data[] = {0.0_r, 0.0_r, 1.0_r, 0.0_r, 0.0_r, 1.0_r};
  nodes.CopyFromHost(nodes_data);

  RadialBasis<real_t> basis(nodes, 1.0_r,
                            RadialBasis<real_t>::Kernel::kGaussian);

  // Evaluate at first center
  DMatrix<real_t> X(this->kMemType, 2, 1);
  X << 0.0_r, 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 3, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center 0: exp(-ε²*0²) = exp(0) = 1
  // At center 1: exp(-ε²*1²) = exp(-1²*1²) = exp(-1)
  // At center 2: exp(-ε²*1²) = exp(-1²*1²) = exp(-1)
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-6);
  EXPECT_NEAR(Y_result[1], std::exp(-1.0_r), 1e-6);
  EXPECT_NEAR(Y_result[2], std::exp(-1.0_r), 1e-6);
}

TYPED_TEST(RadialBasisTest, MultiquadricEvaluation) {
  // Set nodes matrix (n_dims × n_nodes = 1 × 2)
  DMatrix<real_t> nodes(this->kMemType, 1, 2);
  real_t nodes_data[] = {0.0_r, 2.0_r};
  nodes.CopyFromHost(nodes_data);

  RadialBasis<real_t> basis(nodes, 1.0_r,
                            RadialBasis<real_t>::Kernel::kMultiquadric);

  // Evaluate at x = 0
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 2, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center 0: sqrt(0 + 1) = 1
  // At center 1 (distance 2): sqrt(4 + 1) = sqrt(5)
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-6);
  EXPECT_NEAR(Y_result[1], std::sqrt(5.0_r), 1e-6);
}

TYPED_TEST(RadialBasisTest, InverseMultiquadricEvaluation) {
  // Set nodes matrix (n_dims × n_nodes = 1 × 2)
  DMatrix<real_t> nodes(MemoryType::kHost, 1, 2);
  real_t nodes_data[] = {0.0_r, 2.0_r};
  nodes.CopyFromHost(nodes_data);

  RadialBasis<real_t> basis(
      nodes, 1.0_r,
      RadialBasis<real_t>::Kernel::kInverseMultiquadric);

  // Evaluate at x = 0
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 2, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center 0: 1/sqrt(0 + 1) = 1
  // At center 1 (distance 2): 1/sqrt(4 + 1) = 1/sqrt(5)
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-6);
  EXPECT_NEAR(Y_result[1], 1.0_r / std::sqrt(5.0_r), 1e-6);
}

TYPED_TEST(RadialBasisTest, ThinPlateSplineEvaluation) {
  // Set nodes matrix (n_dims × n_nodes = 1 × 2)
  DMatrix<real_t> nodes(this->kMemType, 1, 2);
  real_t nodes_data[] = {0.0_r, 1.0_r};
  nodes.CopyFromHost(nodes_data);

  RadialBasis<real_t> basis(nodes, 1.0_r,
                            RadialBasis<real_t>::Kernel::kThinPlateSpline);

  // Evaluate at x = 2
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 2.0_r;

  DMatrix<real_t> Y(this->kMemType, 2, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At center 0 (distance 2): r² log(r) = 4 log(2)
  // At center 1 (distance 1): r² log(r) = 1 log(1) = 0
  EXPECT_NEAR(Y_result[0], 4.0_r * std::log(2.0_r), 1e-6);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-6);
}

TYPED_TEST(RadialBasisTest, GetEpsilon) {
  // Create nodes matrix (n_dims × n_nodes = 2 × 3)
  DMatrix<real_t> nodes(this->kMemType, 2, 3);
  real_t nodes_data[6] = {0};
  nodes.CopyFromHost(nodes_data);

  RadialBasis<real_t> basis(nodes, 2.5_r,
                            RadialBasis<real_t>::Kernel::kGaussian);

  EXPECT_EQ(basis.Epsilon(), 2.5_r);
}

// ============================================================================
// Cardinal Kernel Basis Tests
// ============================================================================

template <typename MemType>
using CardinalBasisTest = BaseTest<MemType>;

TYPED_TEST_SUITE(CardinalBasisTest, AllMemoryTypes);

TYPED_TEST(CardinalBasisTest, ConstructorAndDimensions) {
  // Create 3 nodes in 2D: (0,0), (1,0), (0,1)
  // Column-major layout: each column is one node
  DMatrix<real_t> nodes(this->kMemType, 2, 3);
  nodes << 0.0_r, 0.0_r,  // node 0: (0,0)
           1.0_r, 0.0_r,  // node 1: (1,0)
           0.0_r, 1.0_r;  // node 2: (0,1)

  CardinalBasis<real_t> basis(nodes);

  EXPECT_EQ(basis.GetNDims(), 2);
  EXPECT_EQ(basis.GetNCodims(), 3);
}

TYPED_TEST(CardinalBasisTest, CardinalProperty) {
  // Create 3 nodes in 1D: x = 0, 1, 2
  DMatrix<real_t> nodes(this->kMemType, 1, 3);
  nodes << 0.0_r, 1.0_r, 2.0_r;

  CardinalBasis<real_t> basis(nodes);

  // Evaluate at the nodes - should get identity matrix
  DMatrix<real_t> X(this->kMemType, 1, 3);
  X << 0.0_r, 1.0_r, 2.0_r;

  DMatrix<real_t> Y(this->kMemType, 3, 3);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // Column-major layout: each column is evaluation at one point
  // At x=0: basis_0=1, basis_1=0, basis_2=0
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);  // basis_0(x=0)
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);  // basis_1(x=0)
  EXPECT_NEAR(Y_result[2], 0.0_r, 1e-10);  // basis_2(x=0)

  // At x=1: basis_0=0, basis_1=1, basis_2=0
  EXPECT_NEAR(Y_result[3], 0.0_r, 1e-10);  // basis_0(x=1)
  EXPECT_NEAR(Y_result[4], 1.0_r, 1e-10);  // basis_1(x=1)
  EXPECT_NEAR(Y_result[5], 0.0_r, 1e-10);  // basis_2(x=1)

  // At x=2: basis_0=0, basis_1=0, basis_2=1
  EXPECT_NEAR(Y_result[6], 0.0_r, 1e-10);  // basis_0(x=2)
  EXPECT_NEAR(Y_result[7], 0.0_r, 1e-10);  // basis_1(x=2)
  EXPECT_NEAR(Y_result[8], 1.0_r, 1e-10);  // basis_2(x=2)
}

TYPED_TEST(CardinalBasisTest, PartitionOfUnity) {
  // Create 4 nodes in 1D: x = -1, 0, 1, 2
  DMatrix<real_t> nodes(this->kMemType, 1, 4);
  nodes << -1.0_r, 0.0_r, 1.0_r, 2.0_r;

  CardinalBasis<real_t> basis(nodes);

  // Evaluate at a non-node point x = 0.5
  DMatrix<real_t> X(this->kMemType, 1, 1);
  X << 0.5_r;

  DMatrix<real_t> Y(this->kMemType, 4, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // All basis functions should be non-negative
  for (int i = 0; i < 4; ++i) {
    EXPECT_GE(Y_result[i], 0.0_r);
  }

  // Sum should equal 1 (partition of unity)
  real_t sum = 0.0_r;
  for (int i = 0; i < 4; ++i) {
    sum += Y_result[i];
  }
  EXPECT_NEAR(sum, 1.0_r, 1e-10);
}

TYPED_TEST(CardinalBasisTest, TwoDimensionalNodes) {
  // Create 4 nodes forming a unit square: (0,0), (1,0), (0,1), (1,1)
  // Column-major layout: each column is one node
  DMatrix<real_t> nodes(this->kMemType, 2, 4);
  nodes << 0.0_r, 0.0_r,  // node 0: (0,0)
           1.0_r, 0.0_r,  // node 1: (1,0)
           0.0_r, 1.0_r,  // node 2: (0,1)
           1.0_r, 1.0_r;  // node 3: (1,1)

  CardinalBasis<real_t> basis(nodes);

  // Evaluate at the first node (0, 0)
  DMatrix<real_t> X(this->kMemType, 2, 1);
  X << 0.0_r, 0.0_r;

  DMatrix<real_t> Y(this->kMemType, 4, 1);
  basis.Eval(X, Y);

  const real_t* Y_result = Y.HostRead();

  // At node 0: basis_0=1, all others=0
  EXPECT_NEAR(Y_result[0], 1.0_r, 1e-10);
  EXPECT_NEAR(Y_result[1], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[2], 0.0_r, 1e-10);
  EXPECT_NEAR(Y_result[3], 0.0_r, 1e-10);
}

TYPED_TEST(CardinalBasisTest, GetWeights) {
  // Create 3 equally spaced nodes in 1D: x = 0, 1, 2
  DMatrix<real_t> nodes(this->kMemType, 1, 3);
  nodes << 0.0_r, 1.0_r, 2.0_r;

  CardinalBasis<real_t> basis(nodes);

  const DVector<real_t>& weights = basis.GetWeights();
  const real_t* w = weights.HostRead();

  // For equally spaced nodes, outer weights should have larger magnitude
  // w_0 = 1 / (|0-1| * |0-2|) = 1 / 2
  // w_1 = 1 / (|1-0| * |1-2|) = 1 / 1 = 1
  // w_2 = 1 / (|2-0| * |2-1|) = 1 / 2
  EXPECT_NEAR(w[0], 0.5_r, 1e-10);
  EXPECT_NEAR(w[1], 1.0_r, 1e-10);
  EXPECT_NEAR(w[2], 0.5_r, 1e-10);
}

}  // namespace mdecpp
