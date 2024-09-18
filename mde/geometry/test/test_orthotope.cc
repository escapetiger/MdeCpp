#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include <array>

#include "mde/geometry/orthotope.h"

namespace mde {

namespace geometry {

template <typename _T, int _D> void PRINT(const std::array<_T, _D> &a) {
  for (auto const &v : a) {
    std::cout << v << ' ';
  }
  std::cout << '\n';
}

template <typename _T, int _D>
void EXPECT_EQ_ARRAY(const std::array<_T, _D> &a,
                     const std::array<_T, _D> &a_true) {
  EXPECT_EQ(a.size(), a_true.size());
  for (size_t i = 0; i < a.size(); i++) {
    EXPECT_EQ(a[i], a_true[i]);
  }
}

TEST(Orthotope, Base) {
  Orthotope<double, 1> orth1d({0.}, {1.});
  EXPECT_EQ_ARRAY<double, 1>(orth1d.Min(), {0.});
  EXPECT_EQ_ARRAY<double, 1>(orth1d.Max(), {1.});
  EXPECT_EQ_ARRAY<double, 1>(orth1d.Length(), {1.});
  EXPECT_EQ_ARRAY<double, 1>(orth1d.Center(), {.5});
  EXPECT_EQ(orth1d.Diameter(), 1.);
  EXPECT_EQ(orth1d.Volume(), 1.);
  EXPECT_EQ(orth1d.BoundingBox().first, (std::array<double, 1>({0.})));
  EXPECT_EQ(orth1d.BoundingBox().second, (std::array<double, 1>({1.})));

  Orthotope<double, 2> orth2d({0., 0.}, {1., 1.});
  EXPECT_EQ_ARRAY<double, 2>(orth2d.Min(), {0., 0.});
  EXPECT_EQ_ARRAY<double, 2>(orth2d.Max(), {1., 1.});
  EXPECT_EQ_ARRAY<double, 2>(orth2d.Length(), {1., 1.});
  EXPECT_EQ_ARRAY<double, 2>(orth2d.Center(), {.5, .5});
  EXPECT_EQ(orth2d.Diameter(), std::sqrt(2));
  EXPECT_EQ(orth2d.Volume(), 1.);
  EXPECT_EQ(orth2d.BoundingBox().first, (std::array<double, 2>({0., 0.})));
  EXPECT_EQ(orth2d.BoundingBox().second, (std::array<double, 2>({1., 1.})));

  Orthotope<double, 3> orth3d({0., 0., 0.}, {1., 1., 1.});
  EXPECT_EQ_ARRAY<double, 3>(orth3d.Min(), {0., 0., 0.});
  EXPECT_EQ_ARRAY<double, 3>(orth3d.Max(), {1., 1., 1.});
  EXPECT_EQ_ARRAY<double, 3>(orth3d.Length(), {1., 1., 1.});
  EXPECT_EQ_ARRAY<double, 3>(orth3d.Center(), {.5, .5, .5});
  EXPECT_EQ(orth3d.Diameter(), std::sqrt(3));
  EXPECT_EQ(orth3d.Volume(), 1.);
  EXPECT_EQ(orth3d.BoundingBox().first, (std::array<double, 3>({0., 0., 0.})));
  EXPECT_EQ(orth3d.BoundingBox().second, (std::array<double, 3>({1., 1., 1.})));

  Square<double> cube2d(0.);
  EXPECT_EQ_ARRAY<double, 2>(cube2d.Min(), {-.5, -.5});
  EXPECT_EQ_ARRAY<double, 2>(cube2d.Max(), {.5, .5});
  EXPECT_EQ_ARRAY<double, 2>(cube2d.Length(), {1., 1.});
  EXPECT_EQ_ARRAY<double, 2>(cube2d.Center(), {0., 0.});
  EXPECT_EQ(cube2d.Diameter(), std::sqrt(2));
  EXPECT_EQ(cube2d.Volume(), 1.);
  EXPECT_EQ(cube2d.BoundingBox().first, (std::array<double, 2>({-.5, -.5})));
  EXPECT_EQ(cube2d.BoundingBox().second, (std::array<double, 2>({.5, .5})));
}

}  // namespace geometry

}  // namespace mde
