#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include "mde/random/sampler.h"

namespace mde {

namespace random {

using Buffer = std::vector<double>;
using Buffer2D = std::vector<std::vector<double>>;

TEST(TestPseudoSampler, Sample1D) {
  PseudoSampler<double> sampler;
  Buffer buffer(10);
  sampler.Sample(10, &buffer);
  for (const auto& value : buffer) {
    EXPECT_GE(value, 0.0);
    EXPECT_LT(value, 1.0);
  }
}

TEST(TestLatinSampler, Sample1D) {
  LatinSampler<double> sampler(true);
  Buffer buffer(10);
  sampler.Sample(10, &buffer);
  for (const auto& value : buffer) {
    EXPECT_GE(value, 0.0);
    EXPECT_LT(value, 1.0);
  }
}

TEST(TestHaltonSampler, Sample1D) {
  HaltonSampler<double> sampler;
  Buffer buffer(5);
  sampler.Sample(5, &buffer);
  for (const auto& value : buffer) {
    EXPECT_GE(value, 0.0);
    EXPECT_LT(value, 1.0);
  }
}

TEST(TestHammersleySampler, Sample1D) {
  HammersleySampler<double> sampler(10);
  Buffer buffer(10);
  sampler.Sample(10, &buffer);
  for (const auto& value : buffer) {
    EXPECT_GE(value, 0.0);
    EXPECT_LT(value, 1.0);
  }
}

TEST(TestStratifiedSampler, Sample1D) {
  StratifiedSampler<double> sampler(10, 2, true);
  Buffer buffer(10);
  sampler.Sample(10, &buffer);
  for (const auto& value : buffer) {
    EXPECT_GE(value, 0.0);
    EXPECT_LT(value, 1.0);
  }
}

TEST(TestSobolSampler, Sample1D) {
  SobolSampler<double> sampler;
  Buffer buffer(10);
  sampler.Sample(10, &buffer);
  for (const auto& value : buffer) {
    EXPECT_GE(value, 0.0);
    EXPECT_LT(value, 1.0);
  }
}

TEST(TestNormalSampler, Sample1D) {
  std::vector<double> mean = {0.0};
  std::vector<std::vector<double>> covariance = {{1.0}};
  NormalSampler<double> sampler(mean, covariance);
  Buffer buffer(10);
  sampler.Sample(10, &buffer);
  // Test does not perform range checks because normal distribution can have any
  // value
}

TEST(TestSphericalSampler, Sample1D) {
  SphericalSampler<double> sampler;
  Buffer buffer(5);
  sampler.Sample(5, 1, &buffer);
  for (const auto& value : buffer) {
    EXPECT_NEAR(value * value, 1.0, 1e-6);  // Check if norm is 1
  }
}

TEST(TestPseudoSampler, Sample2D) {
  PseudoSampler<double> sampler;
  Buffer2D buffer(5, std::vector<double>(10));
  sampler.Sample(5, 10, &buffer);
  for (const auto& row : buffer) {
    for (const auto& value : row) {
      EXPECT_GE(value, 0.0);
      EXPECT_LT(value, 1.0);
    }
  }
}

TEST(TestLatinSampler, Sample2D) {
  LatinSampler<double> sampler(true);
  Buffer2D buffer(5, std::vector<double>(10));
  sampler.Sample(5, 10, &buffer);
  for (const auto& row : buffer) {
    for (const auto& value : row) {
      EXPECT_GE(value, 0.0);
      EXPECT_LT(value, 1.0);
    }
  }
}

TEST(TestHaltonSampler, Sample2D) {
  HaltonSampler<double> sampler;
  Buffer2D buffer(5, std::vector<double>(10));
  sampler.Sample(5, 10, &buffer);
  for (const auto& row : buffer) {
    for (const auto& value : row) {
      EXPECT_GE(value, 0.0);
      EXPECT_LT(value, 1.0);
    }
  }
}

TEST(TestHammersleySampler, Sample2D) {
  HammersleySampler<double> sampler(100);
  Buffer2D buffer(10, std::vector<double>(2));
  sampler.Sample(10, 2, &buffer);
  for (const auto& row : buffer) {
    for (const auto& value : row) {
      EXPECT_GE(value, 0.0);
      EXPECT_LT(value, 1.0);
    }
  }
}

TEST(TestStratifiedSampler, Sample2D) {
  StratifiedSampler<double> sampler(4);
  Buffer2D buffer(16, std::vector<double>(2));
  sampler.Sample(16, 2, &buffer);
  for (const auto& row : buffer) {
    for (const auto& value : row) {
      EXPECT_GE(value, 0.0);
      EXPECT_LT(value, 1.0);
    }
  }
}

TEST(TestSobolSampler, Sample2D) {
  SobolSampler<double> sampler;
  Buffer2D buffer(5, std::vector<double>(10));
  sampler.Sample(5, 10, &buffer);
  for (const auto& row : buffer) {
    for (const auto& value : row) {
      EXPECT_GE(value, 0.0);
      EXPECT_LT(value, 1.0);
    }
  }
}

TEST(TestNormalSampler, Sample2D) {
  std::vector<double> mean = {0.0, 0.0};
  std::vector<std::vector<double>> covariance = {{1.0, 0.0}, {0.0, 1.0}};
  NormalSampler<double> sampler(mean, covariance);
  Buffer2D buffer(5, std::vector<double>(2));
  sampler.Sample(5, 2, &buffer);
}

TEST(TestSphericalSampler, Sample2D) {
  SphericalSampler<double> sampler(2);
  Buffer2D buffer(5, std::vector<double>(2));
  sampler.Sample(5, 2, &buffer);
  for (const auto& row : buffer) {
    double norm = 0.0;
    for (const auto& value : row) {
      norm += value * value;
    }
    EXPECT_NEAR(norm, 1.0, 1e-6);
  }
}

}  // namespace random

}  // namespace mde
