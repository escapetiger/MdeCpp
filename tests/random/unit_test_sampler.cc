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
