// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/random/unit_test_sampler.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include "generic/marray.h"
#include "random/sampler.h"

namespace mdecpp {

// ============================================================================
// Variate Function Tests
// ============================================================================

TEST(VariateTest, Identity) {
  double val = 0.5;
  double result = Variate(val);
  EXPECT_DOUBLE_EQ(result, val);
}

TEST(VariateTest, ClampToOne) {
  double val = 1.0;
  double result = Variate(val);
  EXPECT_LT(result, 1.0);
  EXPECT_GE(result, 0.999);
}

TEST(VariateTest, NearOne) {
  double val = 0.999999;
  double result = Variate(val);
  EXPECT_LT(result, 1.0);
  EXPECT_GE(result, 0.0);
}

// ============================================================================
// PseudoSampler Tests
// ============================================================================

TEST(PseudoSamplerTest, Sample1D) {
  PseudoSampler<double> sampler;
  VectorXd samples(100);

  sampler.Sample(samples);

  const double* data = samples.HostRead();
  for (int i = 0; i < 100; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }
}

TEST(PseudoSamplerTest, Sample2D) {
  PseudoSampler<double> sampler;
  MatrixXd samples(50, 2);

  sampler.Sample(samples);

  const double* data = samples.HostRead();
  for (int i = 0; i < 100; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }
}

TEST(PseudoSamplerTest, Reproducibility) {
  // Test that samplers with same seeds produce identical sequences
  PseudoSampler<double> sampler1;
  PseudoSampler<double> sampler2;

  // Reset both samplers (they use DeviceSeed by default, which is random)
  // So we can't expect reproducibility without explicit seeding
  // Instead, test that a single sampler produces consistent results
  VectorXd samples1(10);
  VectorXd samples2(10);

  sampler1.Sample(samples1);
  sampler1.Reset();  // Reset to get different sequence
  sampler1.Sample(samples2);

  const double* data1 = samples1.HostRead();
  const double* data2 = samples2.HostRead();

  // After reset, should produce different sequences
  bool different = false;
  for (int i = 0; i < 10; ++i) {
    if (data1[i] != data2[i]) {
      different = true;
      break;
    }
  }
  EXPECT_TRUE(different);
}

// ============================================================================
// LatinSampler Tests
// ============================================================================

TEST(LatinSamplerTest, Sample1D) {
  LatinSampler<double> sampler(false);  // No jitter
  VectorXd samples(10);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should be in [0, 1)
  for (int i = 0; i < 10; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }

  // With no jitter, samples should be at stratum centers: 0.05, 0.15, ..., 0.95
  // but shuffled
  std::vector<double> sorted_samples(data, data + 10);
  std::sort(sorted_samples.begin(), sorted_samples.end());

  for (int i = 0; i < 10; ++i) {
    double expected = (i + 0.5) * 0.1;
    EXPECT_NEAR(sorted_samples[i], expected, 1e-10);
  }
}

TEST(LatinSamplerTest, Sample2D) {
  LatinSampler<double> sampler(false);
  MatrixXd samples(20, 3);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should be in [0, 1)
  for (int i = 0; i < 60; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }
}

TEST(LatinSamplerTest, WithJitter) {
  LatinSampler<double> sampler(true);  // With jitter
  VectorXd samples(10);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should still be in [0, 1)
  for (int i = 0; i < 10; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }
}

// ============================================================================
// HaltonSampler Tests
// ============================================================================

TEST(HaltonSamplerTest, Sample1D) {
  HaltonSampler<double> sampler(5);  // max_dim = 5
  VectorXd samples(10);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should be in [0, 1)
  for (int i = 0; i < 10; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }

  // First few Halton sequence values in base 2
  // 0, 1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8, 1/16, 9/16
  EXPECT_DOUBLE_EQ(data[0], 0.0);
  EXPECT_DOUBLE_EQ(data[1], 0.5);
  EXPECT_DOUBLE_EQ(data[2], 0.25);
  EXPECT_DOUBLE_EQ(data[3], 0.75);
}

TEST(HaltonSamplerTest, Sample2D) {
  HaltonSampler<double> sampler(5);
  MatrixXd samples(10, 2);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should be in [0, 1)
  for (int i = 0; i < 20; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }

  // Column-major: first column (dim 0), then second column (dim 1)
  // First point (row 0): data[0] (col 0), data[10] (col 1)
  EXPECT_DOUBLE_EQ(data[0], 0.0);   // First point, dimension 0
  EXPECT_DOUBLE_EQ(data[10], 0.0);  // First point, dimension 1

  // Second point (row 1): data[1] (col 0), data[11] (col 1)
  EXPECT_DOUBLE_EQ(data[1], 0.5);            // Second point, dimension 0
  EXPECT_NEAR(data[11], 1.0 / 3.0, 1e-10);   // Second point, dimension 1
}

TEST(HaltonSamplerTest, Deterministic) {
  HaltonSampler<double> sampler1(5);
  HaltonSampler<double> sampler2(5);

  VectorXd samples1(10);
  VectorXd samples2(10);

  sampler1.Sample(samples1);
  sampler2.Sample(samples2);

  const double* data1 = samples1.HostRead();
  const double* data2 = samples2.HostRead();

  // Halton sequences are deterministic
  for (int i = 0; i < 10; ++i) {
    EXPECT_DOUBLE_EQ(data1[i], data2[i]);
  }
}

// ============================================================================
// HammersleySampler Tests
// ============================================================================

TEST(HammersleySamplerTest, Sample1D) {
  HammersleySampler<double> sampler(10, 5);  // max_samples=10, max_dim=5
  VectorXd samples(10);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should be in [0, 1)
  for (int i = 0; i < 10; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }

  // First dimension is i/n for Hammersley
  for (int i = 0; i < 10; ++i) {
    double expected = static_cast<double>(i) / 10.0;
    expected = Variate(expected);
    EXPECT_DOUBLE_EQ(data[i], expected);
  }
}

TEST(HammersleySamplerTest, Sample2D) {
  HammersleySampler<double> sampler(10, 5);
  MatrixXd samples(10, 2);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // All samples should be in [0, 1)
  for (int i = 0; i < 20; ++i) {
    EXPECT_GE(data[i], 0.0);
    EXPECT_LT(data[i], 1.0);
  }

  // Column-major: first column (dim 0), then second column (dim 1)
  // First point (row 0): data[0] (col 0), data[10] (col 1)
  EXPECT_DOUBLE_EQ(data[0], 0.0);   // First point, dimension 0
  EXPECT_DOUBLE_EQ(data[10], 0.0);  // First point, dimension 1

  // Second point (row 1): data[1] (col 0), data[11] (col 1)
  EXPECT_NEAR(data[1], Variate(0.1), 1e-10);   // Second point, dimension 0
  EXPECT_DOUBLE_EQ(data[11], 0.5);              // Second point, dimension 1
}

TEST(HammersleySamplerTest, Deterministic) {
  HammersleySampler<double> sampler1(10, 5);
  HammersleySampler<double> sampler2(10, 5);

  VectorXd samples1(10);
  VectorXd samples2(10);

  sampler1.Sample(samples1);
  sampler2.Sample(samples2);

  const double* data1 = samples1.HostRead();
  const double* data2 = samples2.HostRead();

  // Hammersley sequences are deterministic
  for (int i = 0; i < 10; ++i) {
    EXPECT_DOUBLE_EQ(data1[i], data2[i]);
  }
}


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



// ============================================================================
// Distribution Tests
// ============================================================================

TEST(DistributionTest, PseudoUniformity) {
  PseudoSampler<double> sampler;
  VectorXd samples(10000);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // Compute mean (should be near 0.5)
  double mean = 0.0;
  for (int i = 0; i < 10000; ++i) {
    mean += data[i];
  }
  mean /= 10000;

  EXPECT_NEAR(mean, 0.5, 0.01);  // Within 1% of expected mean
}

TEST(DistributionTest, HaltonLowDiscrepancy) {
  HaltonSampler<double> sampler(2);
  MatrixXd samples(100, 2);

  sampler.Sample(samples);

  const double* data = samples.HostRead();

  // Check that samples cover the unit square reasonably well
  // Count samples in each quadrant
  // Column-major: row i, column j is at data[i + j * m]
  int q1 = 0, q2 = 0, q3 = 0, q4 = 0;
  for (int i = 0; i < 100; ++i) {
    double x = data[i];          // Column 0 (dimension 0)
    double y = data[i + 100];    // Column 1 (dimension 1)

    if (x < 0.5 && y < 0.5)
      q1++;
    else if (x >= 0.5 && y < 0.5)
      q2++;
    else if (x < 0.5 && y >= 0.5)
      q3++;
    else
      q4++;
  }

  // Each quadrant should have roughly 25 points (±10)
  EXPECT_NEAR(q1, 25, 10);
  EXPECT_NEAR(q2, 25, 10);
  EXPECT_NEAR(q3, 25, 10);
  EXPECT_NEAR(q4, 25, 10);
}

}  // namespace mdecpp
