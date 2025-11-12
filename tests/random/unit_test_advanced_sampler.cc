// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/random/unit_test_advanced_sampler.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include <cmath>

#include "generic/marray.h"
#include "random/sampler.h"

namespace mdecpp {

// ============================================================================
// SobolSampler Tests
// ============================================================================

TEST(SobolSamplerTest, Sample1D) {
  SobolSampler<double> sampler;
  VectorXd samples(10);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should be in [0, 1)
  for (int i = 0; i < 10; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }

  // First Sobol value should be 0
  EXPECT_DOUBLE_EQ(data[0], 0.0);
}

TEST(SobolSamplerTest, Sample2D) {
  SobolSampler<double> sampler;
  MatrixXd samples(10, 2);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should be in [0, 1)
  for (int i = 0; i < 20; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }

  // First point should be (0, 0)
  EXPECT_DOUBLE_EQ(data[0], 0.0);    // First sample, dimension 0
  EXPECT_DOUBLE_EQ(data[10], 0.0);   // First sample, dimension 1
}

TEST(SobolSamplerTest, Deterministic) {
  SobolSampler<double> sampler1;
  SobolSampler<double> sampler2;

  VectorXd samples1(10);
  VectorXd samples2(10);

  sampler1.Sample(samples1);
  sampler2.Sample(samples2);

  const double* data1 = samples1.HostRead();
  const double* data2 = samples2.HostRead();

  // Sobol sequences are deterministic
  for (int i = 0; i < 10; ++i) {
    EXPECT_DOUBLE_EQ(data1[i], data2[i]);
  }
}

TEST(SobolSamplerTest, Reset) {
  SobolSampler<double> sampler;

  VectorXd samples1(5);
  sampler.Sample(samples1);

  sampler.Reset();

  VectorXd samples2(5);
  sampler.Sample(samples2);

  const double* data1 = samples1.HostRead();
  const double* data2 = samples2.HostRead();

  // After reset, should produce same sequence
  for (int i = 0; i < 5; ++i) {
    EXPECT_DOUBLE_EQ(data1[i], data2[i]);
  }
}

// ============================================================================
// NormalSampler Tests
// ============================================================================

TEST(NormalSamplerTest, Sample1D_ScalarNormal) {
  // Standard normal: mean=0, variance=1
  VectorXd mean(1);
  MatrixXd covariance(1, 1);

  mean.HostWrite()[0] = 0.0;
  covariance.HostWrite()[0] = 1.0;

  NormalSampler<double> sampler(mean, covariance);
  VectorXd samples(1000);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // Compute sample mean and variance
  double sample_mean = 0.0;
  for (int i = 0; i < 1000; ++i) {
    sample_mean += data[i];
  }
  sample_mean /= 1000;

  double sample_var = 0.0;
  for (int i = 0; i < 1000; ++i) {
    double diff = data[i] - sample_mean;
    sample_var += diff * diff;
  }
  sample_var /= 999;

  // Mean should be close to 0
  EXPECT_NEAR(sample_mean, 0.0, 0.1);
  // Variance should be close to 1
  EXPECT_NEAR(sample_var, 1.0, 0.2);
}

TEST(NormalSamplerTest, Sample2D_BivariateNormal) {
  // 2D normal with mean [1, 2] and identity covariance
  VectorXd mean(2);
  MatrixXd covariance(2, 2);

  double* mean_data = mean.HostWrite();
  mean_data[0] = 1.0;
  mean_data[1] = 2.0;

  double* cov_data = covariance.HostWrite();
  // Column-major identity matrix
  cov_data[0] = 1.0;  cov_data[2] = 0.0;  // Column 0
  cov_data[1] = 0.0;  cov_data[3] = 1.0;  // Column 1

  NormalSampler<double> sampler(mean, covariance);
  MatrixXd samples(100, 2);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // Compute sample means (column-major: data[i + j*m])
  double mean0 = 0.0, mean1 = 0.0;
  for (int i = 0; i < 100; ++i) {
    mean0 += data[i];          // Column 0
    mean1 += data[i + 100];    // Column 1
  }
  mean0 /= 100;
  mean1 /= 100;

  // Means should be close to [1, 2]
  EXPECT_NEAR(mean0, 1.0, 0.3);
  EXPECT_NEAR(mean1, 2.0, 0.3);
}

TEST(NormalSamplerTest, CholeskyDecomposition) {
  // Test with a known covariance matrix
  // Σ = [[4, 2], [2, 3]]
  VectorXd mean(2);
  MatrixXd covariance(2, 2);

  double* mean_data = mean.HostWrite();
  mean_data[0] = 0.0;
  mean_data[1] = 0.0;

  double* cov_data = covariance.HostWrite();
  // Column-major
  cov_data[0] = 4.0;  cov_data[2] = 2.0;  // Column 0
  cov_data[1] = 2.0;  cov_data[3] = 3.0;  // Column 1

  // This should not throw
  EXPECT_NO_THROW({
    NormalSampler<double> sampler(mean, covariance);
    MatrixXd samples(10, 2);
    sampler.Sample(samples);
  });
}

// ============================================================================
// SphericalSampler Tests
// ============================================================================

TEST(SphericalSamplerTest, Sample1D) {
  SphericalSampler<double> sampler(1);
  VectorXd samples(100);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should be ±1
  for (int i = 0; i < 100; ++i) {
    double val = std::abs(data[i]);
    EXPECT_DOUBLE_EQ(val, 1.0);
  }
}

TEST(SphericalSamplerTest, Sample2D_UnitCircle) {
  SphericalSampler<double> sampler(2);
  MatrixXd samples(100, 2);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // Check that all points are on unit circle
  for (int i = 0; i < 100; ++i) {
    double x = data[i];          // Column 0
    double y = data[i + 100];    // Column 1
    double radius = std::sqrt(x * x + y * y);
    EXPECT_NEAR(radius, 1.0, 1e-10);
  }
}

TEST(SphericalSamplerTest, Sample3D_UnitSphere) {
  SphericalSampler<double> sampler(3);
  MatrixXd samples(100, 3);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // Check that all points are on unit sphere
  for (int i = 0; i < 100; ++i) {
    double x = data[i];          // Column 0
    double y = data[i + 100];    // Column 1
    double z = data[i + 200];    // Column 2
    double radius = std::sqrt(x * x + y * y + z * z);
    EXPECT_NEAR(radius, 1.0, 1e-10);
  }
}

TEST(SphericalSamplerTest, CoverageTest) {
  // Test that samples cover different octants (for 3D)
  SphericalSampler<double> sampler(3);
  MatrixXd samples(100, 3);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // Count samples in each octant
  int octant_counts[8] = {0};
  for (int i = 0; i < 100; ++i) {
    double x = data[i];
    double y = data[i + 100];
    double z = data[i + 200];

    int octant = 0;
    if (x >= 0) octant |= 1;
    if (y >= 0) octant |= 2;
    if (z >= 0) octant |= 4;

    octant_counts[octant]++;
  }

  // At least some samples in multiple octants
  int non_empty_octants = 0;
  for (int i = 0; i < 8; ++i) {
    if (octant_counts[i] > 0) {
      non_empty_octants++;
    }
  }
  EXPECT_GT(non_empty_octants, 4);  // Expect coverage of at least half
}

}  // namespace mdecpp
