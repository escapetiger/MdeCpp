#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include <algorithm>
#include <array>

#include "mde/geometry/sphere.h"

namespace mde {

namespace geometry {

template <typename _T, int _D>
void EXPECT_EQ_ARRAY(const std::array<_T, _D> &a,
                     const std::array<_T, _D> &a_true) {
  EXPECT_EQ(a.size(), a_true.size());
  for (size_t i = 0; i < a.size(); i++) {
    EXPECT_EQ(a[i], a_true[i]);
  }
}

TEST(Hyphersphere, Base) {
  Hypersphere<double, 1> sphere1d({0.}, 1.);
  EXPECT_EQ(sphere1d.Radius(), 1.);
  EXPECT_NEAR(sphere1d.Area(), 2., 1e-15);
  EXPECT_EQ_ARRAY<double, 1>(sphere1d.Center(), {0.});

  Hypersphere<double, 2> sphere2d({0., 0.}, 1.);
  EXPECT_EQ(sphere2d.Radius(), 1.);
  EXPECT_EQ(sphere2d.Area(), 2. * M_PI);
  EXPECT_EQ_ARRAY<double, 2>(sphere2d.Center(), {0., 0.});

  Hypersphere<double, 3> sphere3d({0., 0., 0.}, 1.);
  EXPECT_EQ(sphere3d.Radius(), 1.);
  EXPECT_EQ(sphere3d.Area(), 4. * M_PI);
  EXPECT_EQ_ARRAY<double, 3>(sphere3d.Center(), {0., 0., 0.});
}

}  // namespace geometry

}  // namespace mde
