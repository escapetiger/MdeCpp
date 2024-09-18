#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include <array>
#include <stdexcept>

#include "mde/mesh/grid.h"

namespace mde {

namespace mesh {

TEST(GridTest, ConstructorInitialization) {
  std::array<double, 3> min = {0.0, 0.0, 0.0};
  std::array<double, 3> max = {1.0, 1.0, 1.0};
  std::array<int, 3> shape = {10, 10, 10};

  Grid<double, 3> grid(min, max, shape);

  EXPECT_EQ(grid.Partition(0), 10);
  EXPECT_EQ(grid.Partition(1), 10);
  EXPECT_EQ(grid.Partition(2), 10);

  EXPECT_NEAR(grid.Spacing(0), 0.1, 1e-9);
  EXPECT_NEAR(grid.Spacing(1), 0.1, 1e-9);
  EXPECT_NEAR(grid.Spacing(2), 0.1, 1e-9);
}

TEST(GridTest, GetGridPoint) {
  std::array<double, 3> min = {0.0, 0.0, 0.0};
  std::array<double, 3> max = {1.0, 1.0, 1.0};
  std::array<int, 3> shape = {10, 10, 10};

  Grid<double, 3> grid(min, max, shape);

  const auto &[x, y, z] = grid.Coordinate();
  EXPECT_NEAR(x.front(), 0.0, 1e-9);
  EXPECT_NEAR(y.front(), 0.0, 1e-9);
  EXPECT_NEAR(z.front(), 0.0, 1e-9);
  EXPECT_NEAR(x.back(), 1.0, 1e-9);
  EXPECT_NEAR(y.back(), 1.0, 1e-9);
  EXPECT_NEAR(z.back(), 1.0, 1e-9);
  EXPECT_NEAR(x[5], 0.5, 1e-9);
  EXPECT_NEAR(y[5], 0.5, 1e-9);
  EXPECT_NEAR(z[5], 0.5, 1e-9);
}

}  // namespace mesh

}  // namespace mde
