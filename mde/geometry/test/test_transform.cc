#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include <array>
#include <cmath>

#include "mde/geometry/transform.h"

namespace mde {

namespace geometry {

// Test case for PolarTransform
TEST(TestPolarTransform, Forward) {
  PolarTransform<double> transform;
  PolarTransform<double>::Coordinate input = {3.0, 4.0};
  PolarTransform<double>::Coordinate expected_output = {5.0,
                                                        std::atan2(4.0, 3.0)};
  auto result = transform.Forward(input);
  EXPECT_NEAR(result[0], expected_output[0], 1e-9);
  EXPECT_NEAR(result[1], expected_output[1], 1e-9);
}

TEST(TestPolarTransform, Backward) {
  PolarTransform<double> transform;
  PolarTransform<double>::Coordinate input = {5.0, std::atan2(4.0, 3.0)};
  PolarTransform<double>::Coordinate expected_output = {3.0, 4.0};
  auto result = transform.Backward(input);
  EXPECT_NEAR(result[0], expected_output[0], 1e-9);
  EXPECT_NEAR(result[1], expected_output[1], 1e-9);
}

// Test case for SphericalTransform
TEST(SphericalTransformTest, Forward) {
  SphericalTransform<double> transform;
  SphericalTransform<double>::Coordinate input = {1.0, 1.0, 1.0};
  SphericalTransform<double>::Coordinate expected_output = {
      std::sqrt(3.0), std::atan2(1.0, 1.0), std::acos(1.0 / std::sqrt(3.0))};
  auto result = transform.Forward(input);
  EXPECT_NEAR(result[0], expected_output[0], 1e-9);
  EXPECT_NEAR(result[1], expected_output[1], 1e-9);
  EXPECT_NEAR(result[2], expected_output[2], 1e-9);
}

TEST(SphericalTransformTest, Backward) {
  SphericalTransform<double> transform;
  SphericalTransform<double>::Coordinate input = {
      std::sqrt(3.0), std::atan2(1.0, 1.0), std::acos(1.0 / std::sqrt(3.0))};
  SphericalTransform<double>::Coordinate expected_output = {1.0, 1.0, 1.0};
  auto result = transform.Backward(input);
  EXPECT_NEAR(result[0], expected_output[0], 1e-9);
  EXPECT_NEAR(result[1], expected_output[1], 1e-9);
  EXPECT_NEAR(result[2], expected_output[2], 1e-9);
}

// Test case for CylindricalTransform
TEST(CylindricalTransformTest, Forward) {
  CylindricalTransform<double> transform;
  CylindricalTransform<double>::Coordinate input = {1.0, 1.0, 1.0};
  CylindricalTransform<double>::Coordinate expected_output = {
      std::sqrt(2.0), std::atan2(1.0, 1.0), 1.0};
  auto result = transform.Forward(input);
  EXPECT_NEAR(result[0], expected_output[0], 1e-9);
  EXPECT_NEAR(result[1], expected_output[1], 1e-9);
  EXPECT_NEAR(result[2], expected_output[2], 1e-9);
}

TEST(CylindricalTransformTest, Backward) {
  CylindricalTransform<double> transform;
  CylindricalTransform<double>::Coordinate input = {std::sqrt(2.0),
                                                    std::atan2(1.0, 1.0), 1.0};
  CylindricalTransform<double>::Coordinate expected_output = {1.0, 1.0, 1.0};
  auto result = transform.Backward(input);
  EXPECT_NEAR(result[0], expected_output[0], 1e-9);
  EXPECT_NEAR(result[1], expected_output[1], 1e-9);
  EXPECT_NEAR(result[2], expected_output[2], 1e-9);
}

}  // namespace geometry

}  // namespace mde
