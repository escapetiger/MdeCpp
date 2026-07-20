// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/geometry/unit_test_geometry.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <initializer_list>
#include <limits>

#include "common/common.h"
#include "geometry/ball.h"
#include "geometry/orthotope.h"
#include "geometry/polytope.h"
#include "geometry/intersector.h"
#include "geometry/simplex.h"
#include "geometry/sphere.h"

namespace mdecpp {

namespace {

real_t Pi() { return std::acos(-1.0_r); }

real_t GeometryTol() {
#ifdef MDECPP_USE_DOUBLE
  return 1e-10_r;
#else
  return 1e-5_r;
#endif
}

real_t AngleDistance(real_t lhs, real_t rhs, real_t period = 2.0_r * Pi()) {
  real_t diff = std::fmod(std::abs(lhs - rhs), period);
  return (diff > period / 2.0_r) ? period - diff : diff;
}

void ExpectVectorNear(const DVector<real_t>& x,
                      std::initializer_list<real_t> expected,
                      real_t tol = GeometryTol()) {
  ASSERT_EQ(x.GetSize(), static_cast<int>(expected.size()));
  const real_t* data = x.HostRead();
  int i = 0;
  for (const real_t value : expected) {
    EXPECT_NEAR(data[i++], value, tol);
  }
}

template <typename Matrix>
void ExpectMatrixColumnNear(const Matrix& x, int column,
                            std::initializer_list<real_t> expected,
                            real_t tol = GeometryTol()) {
  ASSERT_EQ(x.GetExtent(0), static_cast<int>(expected.size()));
  const real_t* data = x.HostRead();
  const auto& map = x.GetMap();
  int row = 0;
  for (const real_t value : expected) {
    EXPECT_NEAR(data[map(row++, column)], value, tol);
  }
}

void ExpectIntVector(const DVector<int>& x, std::initializer_list<int> expected) {
  ASSERT_EQ(x.GetSize(), static_cast<int>(expected.size()));
  const int* data = x.HostRead();
  int i = 0;
  for (const int value : expected) {
    EXPECT_EQ(data[i], value) << "at index " << i;
    ++i;
  }
}

#ifdef MDECPP_USE_EXCEPTION
#define EXPECT_MDECPP_FAILURE(statement) EXPECT_THROW(statement, ErrorException)
#else
#define EXPECT_MDECPP_FAILURE(statement) EXPECT_DEATH(statement, "MDECPP")
#endif

template <typename Object>
concept HasMagnitude = requires(const Object& object) {
  object.Magnitude();
};

template <typename Object>
concept HasPointQueries =
    requires(const Object& object, DMatrix<real_t>& points,
             DVector<int>& flags) {
      object.IsInside(points, flags);
      object.IsOnBoundary(points, flags);
    };

static_assert(HasMagnitude<Ball<real_t>>);
static_assert(HasPointQueries<Ball<real_t>>);
static_assert(HasMagnitude<Sphere<real_t>>);
static_assert(HasPointQueries<Sphere<real_t>>);
static_assert(HasMagnitude<Orthotope<real_t>>);
static_assert(HasPointQueries<Orthotope<real_t>>);
static_assert(HasMagnitude<Simplex<real_t>>);
static_assert(HasPointQueries<Simplex<real_t>>);
static_assert(HasPointQueries<Polytope<real_t>>);
static_assert(!HasMagnitude<SegmentByPlaneIntersector<real_t>>);
static_assert(!HasPointQueries<SegmentByPlaneIntersector<real_t>>);
static_assert(!HasMagnitude<SegmentBySegmentIntersector<real_t>>);
static_assert(!HasPointQueries<SegmentBySegmentIntersector<real_t>>);
static_assert(GObject<real_t>::Tolerance() > real_t(0));

}  // namespace

template <typename MemType>
using GeometryTest = BaseTest<MemType>;

TYPED_TEST_SUITE(GeometryTest, AllMemoryTypes);

TEST(GeometryValidationTest, ConstructorsRejectInvalidInput) {
  DVector<real_t> center(2);
  center.SetZeros();
  EXPECT_MDECPP_FAILURE((void)Ball<real_t>(center, -1.0_r));
  EXPECT_MDECPP_FAILURE((void)Sphere<real_t>(center, -1.0_r));
  EXPECT_MDECPP_FAILURE((void)SegmentByPlaneIntersector<real_t>(1));
  EXPECT_MDECPP_FAILURE((void)SegmentBySegmentIntersector<real_t>(1));

  DVector<real_t> odd_bbox(3);
  odd_bbox << 0.0_r, 1.0_r, 2.0_r;
  EXPECT_MDECPP_FAILURE((void)Orthotope<real_t>(odd_bbox));

  DMatrix<real_t> dependent_vertices(2, 3);
  dependent_vertices << 0.0_r, 0.0_r,
                        1.0_r, 1.0_r,
                        2.0_r, 2.0_r;
  EXPECT_MDECPP_FAILURE((void)Simplex<real_t>(dependent_vertices));

  DMatrix<real_t> vertices(2, 3);
  vertices << 0.0_r, 0.0_r,
              1.0_r, 0.0_r,
              0.0_r, 1.0_r;
  DVector<int> offsets(2);
  DVector<int> indices(2);
  offsets << 0, 2;
  indices << 0, 3;
  EXPECT_MDECPP_FAILURE((void)Polytope<real_t>(vertices, offsets, indices));
}

TEST(GeometryValidationTest, PointQueryShapeValidation) {
  DVector<real_t> center(2);
  center.SetZeros();
  Ball<real_t> ball(center, 1.0_r);

  DMatrix<real_t> bad_points(3, 1);
  DVector<int> flags(1);
  EXPECT_MDECPP_FAILURE(ball.IsInside(bad_points, flags));

  DMatrix<real_t> points(2, 2);
  DVector<int> bad_flags(1);
  EXPECT_MDECPP_FAILURE(ball.IsOnBoundary(points, bad_flags));
}

TEST(GeometryValidationTest, CoordinateTransformValidation) {
  auto ball = Ball<real_t>::Unit(2);
  DMatrix<real_t> outside_point(2, 1);
  DMatrix<real_t> spherical(2, 1);
  outside_point << 2.0_r, 0.0_r;
  EXPECT_MDECPP_FAILURE(ball.CartesianToSpherical(outside_point, spherical));

  auto sphere = Sphere<real_t>::Unit(3);
  DMatrix<real_t> off_sphere(3, 1);
  DMatrix<real_t> angles(2, 1);
  off_sphere << 0.5_r, 0.0_r, 0.0_r;
  EXPECT_MDECPP_FAILURE(sphere.CartesianToSpherical(off_sphere, angles));

  DMatrix<real_t> vertices(2, 3);
  vertices << 0.0_r, 0.0_r,
              1.0_r, 0.0_r,
              0.0_r, 1.0_r;
  Simplex<real_t> simplex(vertices);
  DMatrix<real_t> invalid_bary(3, 1);
  DMatrix<real_t> cart(2, 1);
  invalid_bary << 0.2_r, 0.3_r, 0.3_r;
  EXPECT_MDECPP_FAILURE(simplex.BarycentricToCartesian(invalid_bary, cart));
  invalid_bary << 0.5_r, 0.8_r, -0.3_r;
  EXPECT_MDECPP_FAILURE(simplex.BarycentricToCartesian(invalid_bary, cart));
}

TYPED_TEST(GeometryTest, BallMagnitudeAndBoundingBox) {
  DVector<real_t> center(this->kMemType, 2);
  center << 1.0_r, 2.0_r;

  Ball<real_t> ball(center, 2.0_r);

  EXPECT_EQ(ball.GetNDims(), 2);
  EXPECT_NEAR(ball.Magnitude(), 4.0_r * Pi(), GeometryTol());

  auto bbox = ball.GetBBox();
  const real_t* low = bbox.first.HostRead();
  const real_t* high = bbox.second.HostRead();

  EXPECT_NEAR(low[0], -1.0_r, GeometryTol());
  EXPECT_NEAR(low[1], 0.0_r, GeometryTol());
  EXPECT_NEAR(high[0], 3.0_r, GeometryTol());
  EXPECT_NEAR(high[1], 4.0_r, GeometryTol());
}

TYPED_TEST(GeometryTest, BallBoundarySphere) {
  DVector<real_t> center(this->kMemType, 3);
  center << 1.0_r, 2.0_r, 3.0_r;
  Ball<real_t> ball(center, 2.0_r);

  Sphere<real_t> boundary = ball.GetBoundary();

  EXPECT_EQ(boundary.GetNDims(), 3);
  EXPECT_EQ(boundary.GetNSphDims(), 2);
  EXPECT_NEAR(boundary.GetRadius(), 2.0_r, GeometryTol());
  const real_t* c = boundary.GetCenter().HostRead();
  EXPECT_NEAR(c[0], 1.0_r, GeometryTol());
  EXPECT_NEAR(c[1], 2.0_r, GeometryTol());
  EXPECT_NEAR(c[2], 3.0_r, GeometryTol());
}

TYPED_TEST(GeometryTest, BallInsideAndBoundary) {
  DVector<real_t> center(this->kMemType, 2);
  center << 1.0_r, 2.0_r;
  Ball<real_t> ball(center, 2.0_r);

  DMatrix<real_t> points(this->kMemType, 2, 4);
  points << 1.0_r, 2.0_r,  // center: inside
            3.0_r, 2.0_r,  // boundary
            4.0_r, 2.0_r,  // outside
            1.0_r, 4.0_r;  // boundary

  DVector<int> inside(this->kMemType, 4);
  DVector<int> boundary(this->kMemType, 4);

  ball.IsInside(points, inside);
  ball.IsOnBoundary(points, boundary);

  const int* in = inside.HostRead();
  const int* bd = boundary.HostRead();

  EXPECT_EQ(in[0], 1);
  EXPECT_EQ(in[1], 0);
  EXPECT_EQ(in[2], 0);
  EXPECT_EQ(in[3], 0);

  EXPECT_EQ(bd[0], 0);
  EXPECT_EQ(bd[1], 1);
  EXPECT_EQ(bd[2], 0);
  EXPECT_EQ(bd[3], 1);
}

TYPED_TEST(GeometryTest, BallMagnitude3D) {
  DVector<real_t> center(this->kMemType, 3);
  center.SetZeros();

  Ball<real_t> ball(center, 2.0_r);
  const real_t expected = 32.0_r * Pi() / 3.0_r;

  EXPECT_NEAR(ball.Magnitude(), expected, GeometryTol());
}

TYPED_TEST(GeometryTest, BallSphericalRoundTrip3D) {
  DVector<real_t> center(this->kMemType, 3);
  center << 1.0_r, 2.0_r, 3.0_r;
  Ball<real_t> ball(center, 5.0_r);

  DMatrix<real_t> cart(this->kMemType, 3, 4);
  cart << 2.0_r, 2.0_r, 3.0_r,
          1.0_r, 3.0_r, 3.0_r,
          1.0_r, 2.0_r, 4.0_r,
          2.0_r, 3.0_r, 4.0_r;

  DMatrix<real_t> spherical(this->kMemType, 3, 4);
  DMatrix<real_t> round_trip(this->kMemType, 3, 4);

  ball.CartesianToSpherical(cart, spherical);
  ball.SphericalToCartesian(spherical, round_trip);

  const real_t* expected = cart.HostRead();
  const real_t* actual = round_trip.HostRead();
  for (int i = 0; i < cart.GetSize(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], GeometryTol());
  }
}

TYPED_TEST(GeometryTest, BallDimensionsSettersAndZeroRadius) {
  DVector<real_t> center1(this->kMemType, 1);
  center1 << 0.0_r;
  Ball<real_t> interval(center1, 2.0_r);
  EXPECT_NEAR(interval.Magnitude(), 4.0_r, GeometryTol());

  DVector<real_t> center4(this->kMemType, 4);
  center4.SetZeros();
  Ball<real_t> ball4(center4, 2.0_r);
  EXPECT_NEAR(ball4.Magnitude(), 8.0_r * Pi() * Pi(), GeometryTol());

  DVector<real_t> center(this->kMemType, 2);
  center << 1.0_r, 2.0_r;
  Ball<real_t> point_ball(center, 0.0_r);
  EXPECT_NEAR(point_ball.Magnitude(), 0.0_r, GeometryTol());

  DMatrix<real_t> points(this->kMemType, 2, 3);
  points << 1.0_r, 2.0_r,
            1.5_r, 2.0_r,
            1.0_r, 2.5_r;
  DVector<int> inside(this->kMemType, 3);
  DVector<int> boundary(this->kMemType, 3);
  point_ball.IsInside(points, inside);
  point_ball.IsOnBoundary(points, boundary);
  ExpectIntVector(inside, {0, 0, 0});
  ExpectIntVector(boundary, {1, 0, 0});

  DVector<real_t> new_center(this->kMemType, 2);
  new_center << -1.0_r, 3.0_r;
  point_ball.SetCenter(new_center);
  point_ball.SetRadius(2.5_r);
  EXPECT_NEAR(point_ball.GetRadius(), 2.5_r, GeometryTol());
  auto bbox = point_ball.GetBBox();
  ExpectVectorNear(bbox.first, {-3.5_r, 0.5_r});
  ExpectVectorNear(bbox.second, {1.5_r, 5.5_r});
}

TYPED_TEST(GeometryTest, BallKnownSphericalCoordinates) {
  DVector<real_t> center(this->kMemType, 2);
  center << 1.0_r, 2.0_r;
  Ball<real_t> disk(center, 2.0_r);

  DMatrix<real_t> cart(this->kMemType, 2, 5);
  cart << 3.0_r, 2.0_r,
          1.0_r, 4.0_r,
          -1.0_r, 2.0_r,
          1.0_r, 0.0_r,
          2.0_r, 3.0_r;
  DMatrix<real_t> spherical(this->kMemType, 2, 5);
  DMatrix<real_t> round_trip(this->kMemType, 2, 5);
  disk.CartesianToSpherical(cart, spherical);
  disk.SphericalToCartesian(spherical, round_trip);

  const real_t* s = spherical.HostRead();
  const auto& s_map = spherical.GetMap();
  const real_t expected_radius[] = {2.0_r, 2.0_r, 2.0_r, 2.0_r, Sqrt(2.0_r)};
  const real_t expected_angle[] = {0.0_r, Pi() / 2.0_r, Pi(),
                                   3.0_r * Pi() / 2.0_r, Pi() / 4.0_r};
  for (int p = 0; p < 5; ++p) {
    EXPECT_NEAR(s[s_map(0, p)], expected_radius[p], GeometryTol());
    EXPECT_NEAR(AngleDistance(s[s_map(1, p)], expected_angle[p]), 0.0_r,
                GeometryTol());
    ExpectMatrixColumnNear(round_trip, p,
                           {cart.HostRead()[cart.GetMap()(0, p)],
                            cart.HostRead()[cart.GetMap()(1, p)]});
  }

  DVector<real_t> origin(this->kMemType, 3);
  origin.SetZeros();
  Ball<real_t> ball(origin, 2.0_r);
  DMatrix<real_t> axes(this->kMemType, 3, 3);
  axes << 2.0_r, 0.0_r, 0.0_r,
          0.0_r, 2.0_r, 0.0_r,
          0.0_r, 0.0_r, 2.0_r;
  DMatrix<real_t> axes_spherical(this->kMemType, 3, 3);
  ball.CartesianToSpherical(axes, axes_spherical);
  const real_t* axes_s = axes_spherical.HostRead();
  const auto& axes_map = axes_spherical.GetMap();
  EXPECT_NEAR(axes_s[axes_map(0, 0)], 2.0_r, GeometryTol());
  EXPECT_NEAR(axes_s[axes_map(1, 0)], 0.0_r, GeometryTol());
  EXPECT_NEAR(axes_s[axes_map(2, 0)], 0.0_r, GeometryTol());
  EXPECT_NEAR(axes_s[axes_map(1, 1)], Pi() / 2.0_r, GeometryTol());
  EXPECT_NEAR(axes_s[axes_map(2, 1)], 0.0_r, GeometryTol());
  EXPECT_NEAR(axes_s[axes_map(1, 2)], Pi() / 2.0_r, GeometryTol());
  EXPECT_NEAR(axes_s[axes_map(2, 2)], Pi() / 2.0_r, GeometryTol());
}

TYPED_TEST(GeometryTest, OrthotopeMagnitudeAndBoundingBox) {
  DVector<real_t> low(this->kMemType, 2);
  DVector<real_t> high(this->kMemType, 2);
  low << 0.0_r, -1.0_r;
  high << 2.0_r, 3.0_r;

  Orthotope<real_t> box(low, high);

  EXPECT_EQ(box.GetNDims(), 2);
  EXPECT_EQ(box.GetNFaces(), 4);
  EXPECT_NEAR(box.Magnitude(), 8.0_r, GeometryTol());

  auto bbox = box.GetBBox();
  const real_t* bbox_low = bbox.first.HostRead();
  const real_t* bbox_high = bbox.second.HostRead();

  EXPECT_NEAR(bbox_low[0], 0.0_r, GeometryTol());
  EXPECT_NEAR(bbox_low[1], -1.0_r, GeometryTol());
  EXPECT_NEAR(bbox_high[0], 2.0_r, GeometryTol());
  EXPECT_NEAR(bbox_high[1], 3.0_r, GeometryTol());
}

TYPED_TEST(GeometryTest, OrthotopeBBoxConstructorVerticesAndNormals) {
  DVector<real_t> bbox(this->kMemType, 4);
  bbox << 0.0_r, 1.0_r, 2.0_r, 4.0_r;
  Orthotope<real_t> box(bbox);

  EXPECT_EQ(box.GetNDims(), 2);
  EXPECT_EQ(box.GetNFaces(), 4);
  EXPECT_EQ(box.GetVertices().GetExtent(0), 2);
  EXPECT_EQ(box.GetVertices().GetExtent(1), 4);
  EXPECT_EQ(box.GetFaceOffsets().GetSize(), 5);
  EXPECT_EQ(box.GetFaceIndices().GetSize(), 8);

  const real_t* low = box.GetLow().HostRead();
  const real_t* high = box.GetHigh().HostRead();
  EXPECT_NEAR(low[0], 0.0_r, GeometryTol());
  EXPECT_NEAR(low[1], 2.0_r, GeometryTol());
  EXPECT_NEAR(high[0], 1.0_r, GeometryTol());
  EXPECT_NEAR(high[1], 4.0_r, GeometryTol());

  DMatrix<real_t> normals = box.GetOutNormals();
  const real_t* n = normals.HostRead();
  const auto& map = normals.GetMap();
  EXPECT_NEAR(n[map(0, 0)], -1.0_r, GeometryTol());
  EXPECT_NEAR(n[map(0, 1)], 1.0_r, GeometryTol());
  EXPECT_NEAR(n[map(1, 2)], -1.0_r, GeometryTol());
  EXPECT_NEAR(n[map(1, 3)], 1.0_r, GeometryTol());
}

TYPED_TEST(GeometryTest, OrthotopeInsideAndBoundary) {
  DVector<real_t> low(this->kMemType, 2);
  DVector<real_t> high(this->kMemType, 2);
  low << 0.0_r, -1.0_r;
  high << 2.0_r, 3.0_r;
  Orthotope<real_t> box(low, high);

  DMatrix<real_t> points(this->kMemType, 2, 5);
  points << 1.0_r, 0.0_r,   // inside
            0.0_r, 0.0_r,   // boundary
            2.0_r, 3.0_r,   // boundary corner
            -1.0_r, 0.0_r,  // outside
            1.0_r, 4.0_r;   // outside

  DVector<int> inside(this->kMemType, 5);
  DVector<int> boundary(this->kMemType, 5);

  box.IsInside(points, inside);
  box.IsOnBoundary(points, boundary);

  const int* in = inside.HostRead();
  const int* bd = boundary.HostRead();

  EXPECT_EQ(in[0], 1);
  EXPECT_EQ(in[1], 0);
  EXPECT_EQ(in[2], 0);
  EXPECT_EQ(in[3], 0);
  EXPECT_EQ(in[4], 0);

  EXPECT_EQ(bd[0], 0);
  EXPECT_EQ(bd[1], 1);
  EXPECT_EQ(bd[2], 1);
  EXPECT_EQ(bd[3], 0);
  EXPECT_EQ(bd[4], 0);
}

TYPED_TEST(GeometryTest, OrthotopeOneDimensionalAndDegenerateCases) {
  DVector<real_t> bbox(this->kMemType, 2);
  bbox << 0.0_r, 5.0_r;
  Orthotope<real_t> interval(bbox);

  EXPECT_EQ(interval.GetNDims(), 1);
  EXPECT_EQ(interval.GetNFaces(), 2);
  EXPECT_NEAR(interval.Magnitude(), 5.0_r, GeometryTol());
  EXPECT_EQ(interval.GetVertices().GetExtent(0), 1);
  EXPECT_EQ(interval.GetVertices().GetExtent(1), 2);
  ExpectVectorNear(interval.GetBBoxAlternating(), {0.0_r, 5.0_r});

  DMatrix<real_t> points(this->kMemType, 1, 4);
  points << 2.5_r, 0.0_r, 5.0_r, 6.0_r;
  DVector<int> inside(this->kMemType, 4);
  DVector<int> boundary(this->kMemType, 4);
  interval.IsInside(points, inside);
  interval.IsOnBoundary(points, boundary);
  ExpectIntVector(inside, {1, 0, 0, 0});
  ExpectIntVector(boundary, {0, 1, 1, 0});

  DVector<real_t> low(this->kMemType, 2);
  DVector<real_t> high(this->kMemType, 2);
  low << 1.0_r, 2.0_r;
  high << 1.0_r, 4.0_r;
  Orthotope<real_t> slab(low, high);
  EXPECT_NEAR(slab.Magnitude(), 0.0_r, GeometryTol());

  DMatrix<real_t> slab_points(this->kMemType, 2, 2);
  slab_points << 1.0_r, 3.0_r,
                 1.5_r, 3.0_r;
  DVector<int> slab_inside(this->kMemType, 2);
  DVector<int> slab_boundary(this->kMemType, 2);
  slab.IsInside(slab_points, slab_inside);
  slab.IsOnBoundary(slab_points, slab_boundary);
  ExpectIntVector(slab_inside, {0, 0});
  ExpectIntVector(slab_boundary, {1, 0});
}

TYPED_TEST(GeometryTest, OrthotopeSettersUpdateVerticesFacesAndBBox) {
  DVector<real_t> low(this->kMemType, 3);
  DVector<real_t> high(this->kMemType, 3);
  low << 0.0_r, 0.0_r, 0.0_r;
  high << 1.0_r, 2.0_r, 3.0_r;
  Orthotope<real_t> box(low, high);

  DVector<real_t> new_low(this->kMemType, 3);
  DVector<real_t> new_high(this->kMemType, 3);
  new_low << -1.0_r, -2.0_r, -3.0_r;
  new_high << 2.0_r, 4.0_r, 6.0_r;
  box.SetLow(new_low);
  box.SetHigh(new_high);

  EXPECT_EQ(box.GetNDims(), 3);
  EXPECT_EQ(box.GetNFaces(), 6);
  EXPECT_EQ(box.GetVertices().GetExtent(0), 3);
  EXPECT_EQ(box.GetVertices().GetExtent(1), 8);
  EXPECT_EQ(box.GetFaceOffsets().GetSize(), 7);
  EXPECT_EQ(box.GetFaceIndices().GetSize(), 24);
  EXPECT_NEAR(box.Magnitude(), 162.0_r, GeometryTol());
  ExpectVectorNear(box.GetBBoxAlternating(),
                   {-1.0_r, 2.0_r, -2.0_r, 4.0_r, -3.0_r, 6.0_r});

  const real_t* vertices = box.GetVertices().HostRead();
  const auto& map = box.GetVertices().GetMap();
  for (int vertex = 0; vertex < box.GetVertices().GetExtent(1); ++vertex) {
    EXPECT_TRUE(vertices[map(0, vertex)] == -1.0_r ||
                vertices[map(0, vertex)] == 2.0_r);
    EXPECT_TRUE(vertices[map(1, vertex)] == -2.0_r ||
                vertices[map(1, vertex)] == 4.0_r);
    EXPECT_TRUE(vertices[map(2, vertex)] == -3.0_r ||
                vertices[map(2, vertex)] == 6.0_r);
  }
}

TYPED_TEST(GeometryTest, UnitConstructors) {
  auto ball = Ball<real_t>::Unit(3);
  auto box = Orthotope<real_t>::Unit(3);
  auto sphere = Sphere<real_t>::Unit(3);

  EXPECT_EQ(ball.GetNDims(), 3);
  EXPECT_NEAR(ball.GetRadius(), 1.0_r, GeometryTol());
  EXPECT_EQ(box.GetNDims(), 3);
  EXPECT_EQ(box.GetNFaces(), 6);
  EXPECT_NEAR(box.Magnitude(), 1.0_r, GeometryTol());
  EXPECT_EQ(sphere.GetNDims(), 3);
  EXPECT_EQ(sphere.GetNSphDims(), 2);
  EXPECT_NEAR(sphere.GetRadius(), 1.0_r, GeometryTol());

  const real_t* low = box.GetLow().HostRead();
  const real_t* high = box.GetHigh().HostRead();
  for (int d = 0; d < 3; ++d) {
    EXPECT_NEAR(low[d], -0.5_r, GeometryTol());
    EXPECT_NEAR(high[d], 0.5_r, GeometryTol());
  }
}

TYPED_TEST(GeometryTest, SphereMagnitudeInsideBoundaryAndCoordinates) {
  DVector<real_t> center(this->kMemType, 3);
  center.SetZeros();
  Sphere<real_t> sphere(center, 2.0_r);

  EXPECT_EQ(sphere.GetNSphDims(), 2);
  EXPECT_NEAR(sphere.Magnitude(), 16.0_r * Pi(), GeometryTol());

  DMatrix<real_t> points(this->kMemType, 3, 3);
  points << 2.0_r, 0.0_r, 0.0_r,
            0.0_r, 0.0_r, 0.0_r,
            0.0_r, 0.0_r, 3.0_r;
  DVector<int> inside(this->kMemType, 3);
  DVector<int> boundary(this->kMemType, 3);
  sphere.IsInside(points, inside);
  sphere.IsOnBoundary(points, boundary);

  const int* in = inside.HostRead();
  const int* bd = boundary.HostRead();
  EXPECT_EQ(in[0], 0);
  EXPECT_EQ(in[1], 0);
  EXPECT_EQ(in[2], 0);
  EXPECT_EQ(bd[0], 1);
  EXPECT_EQ(bd[1], 0);
  EXPECT_EQ(bd[2], 0);

  DMatrix<real_t> angles(this->kMemType, 2, 1);
  DMatrix<real_t> round_trip(this->kMemType, 3, 1);
  DMatrix<real_t> x_axis(this->kMemType, 3, 1);
  x_axis << 2.0_r, 0.0_r, 0.0_r;
  sphere.CartesianToSpherical(x_axis, angles);
  sphere.SphericalToCartesian(angles, round_trip);
  const real_t* expected = x_axis.HostRead();
  const real_t* actual = round_trip.HostRead();
  for (int i = 0; i < 3; ++i) EXPECT_NEAR(actual[i], expected[i], GeometryTol());
}

TYPED_TEST(GeometryTest, SphereDimensionsBBoxAndZeroRadius) {
  DVector<real_t> center1(this->kMemType, 1);
  center1 << 1.0_r;
  Sphere<real_t> sphere0(center1, 2.0_r);
  EXPECT_EQ(sphere0.GetNSphDims(), 0);
  EXPECT_NEAR(sphere0.Magnitude(), 2.0_r, GeometryTol());

  DVector<real_t> center2(this->kMemType, 2);
  center2 << 1.0_r, 2.0_r;
  Sphere<real_t> circle(center2, 3.0_r);
  EXPECT_NEAR(circle.Magnitude(), 6.0_r * Pi(), GeometryTol());
  auto bbox = circle.GetBBox();
  ExpectVectorNear(bbox.first, {-2.0_r, -1.0_r});
  ExpectVectorNear(bbox.second, {4.0_r, 5.0_r});

  DVector<real_t> center4(this->kMemType, 4);
  center4.SetZeros();
  Sphere<real_t> sphere3(center4, 2.0_r);
  EXPECT_NEAR(sphere3.Magnitude(), 16.0_r * Pi() * Pi(), GeometryTol());

  DVector<real_t> center3(this->kMemType, 3);
  center3 << 1.0_r, 2.0_r, 3.0_r;
  Sphere<real_t> point_sphere(center3, 0.0_r);
  EXPECT_NEAR(point_sphere.Magnitude(), 0.0_r, GeometryTol());

  DMatrix<real_t> points(this->kMemType, 3, 3);
  points << 1.0_r, 2.0_r, 3.0_r,
            1.0_r, 2.0_r, 4.0_r,
            0.0_r, 2.0_r, 3.0_r;
  DVector<int> inside(this->kMemType, 3);
  DVector<int> boundary(this->kMemType, 3);
  point_sphere.IsInside(points, inside);
  point_sphere.IsOnBoundary(points, boundary);
  ExpectIntVector(inside, {0, 0, 0});
  ExpectIntVector(boundary, {1, 0, 0});
}

TYPED_TEST(GeometryTest, SphereKnownSphericalCoordinates) {
  DVector<real_t> center(this->kMemType, 2);
  center << 1.0_r, 2.0_r;
  Sphere<real_t> circle(center, 2.0_r);

  DMatrix<real_t> cart(this->kMemType, 2, 4);
  cart << 3.0_r, 2.0_r,
          1.0_r, 4.0_r,
          -1.0_r, 2.0_r,
          1.0_r, 0.0_r;
  DMatrix<real_t> angles(this->kMemType, 1, 4);
  DMatrix<real_t> round_trip(this->kMemType, 2, 4);
  circle.CartesianToSpherical(cart, angles);
  circle.SphericalToCartesian(angles, round_trip);

  const real_t* a = angles.HostRead();
  const auto& a_map = angles.GetMap();
  const real_t expected[] = {0.0_r, Pi() / 2.0_r, Pi(),
                             3.0_r * Pi() / 2.0_r};
  for (int p = 0; p < 4; ++p) {
    EXPECT_NEAR(AngleDistance(a[a_map(0, p)], expected[p]), 0.0_r,
                GeometryTol());
    ExpectMatrixColumnNear(round_trip, p,
                           {cart.HostRead()[cart.GetMap()(0, p)],
                            cart.HostRead()[cart.GetMap()(1, p)]});
  }

  DVector<real_t> origin(this->kMemType, 3);
  origin.SetZeros();
  Sphere<real_t> sphere(origin, 2.0_r);
  DMatrix<real_t> axes(this->kMemType, 3, 4);
  axes << 2.0_r, 0.0_r, 0.0_r,
          0.0_r, 2.0_r, 0.0_r,
          0.0_r, 0.0_r, 2.0_r,
          0.0_r, 0.0_r, -2.0_r;
  DMatrix<real_t> spherical(this->kMemType, 2, 4);
  sphere.CartesianToSpherical(axes, spherical);
  const real_t* s = spherical.HostRead();
  const auto& s_map = spherical.GetMap();
  EXPECT_NEAR(s[s_map(0, 0)], 0.0_r, GeometryTol());
  EXPECT_NEAR(s[s_map(1, 0)], 0.0_r, GeometryTol());
  EXPECT_NEAR(s[s_map(0, 1)], Pi() / 2.0_r, GeometryTol());
  EXPECT_NEAR(s[s_map(1, 1)], 0.0_r, GeometryTol());
  EXPECT_NEAR(s[s_map(0, 2)], Pi() / 2.0_r, GeometryTol());
  EXPECT_NEAR(s[s_map(1, 2)], Pi() / 2.0_r, GeometryTol());
  EXPECT_NEAR(s[s_map(0, 3)], Pi() / 2.0_r, GeometryTol());
  EXPECT_NEAR(s[s_map(1, 3)], 3.0_r * Pi() / 2.0_r, GeometryTol());
}

TYPED_TEST(GeometryTest, SimplexMagnitudeBoundaryAndBarycentric) {
  DMatrix<real_t> vertices(this->kMemType, 2, 3);
  vertices << 0.0_r, 0.0_r,
              1.0_r, 0.0_r,
              0.0_r, 1.0_r;
  Simplex<real_t> simplex(vertices);

  EXPECT_EQ(simplex.GetNDims(), 2);
  EXPECT_EQ(simplex.GetNFaces(), 3);
  EXPECT_NEAR(simplex.Magnitude(), 0.5_r, GeometryTol());

  DMatrix<real_t> points(this->kMemType, 2, 4);
  points << 0.25_r, 0.25_r,
            0.50_r, 0.00_r,
            1.10_r, 0.00_r,
            0.00_r, 0.00_r;
  DVector<int> inside(this->kMemType, 4);
  DVector<int> boundary(this->kMemType, 4);
  simplex.IsInside(points, inside);
  simplex.IsOnBoundary(points, boundary);

  const int* in = inside.HostRead();
  const int* bd = boundary.HostRead();
  EXPECT_EQ(in[0], 1);
  EXPECT_EQ(in[1], 0);
  EXPECT_EQ(in[2], 0);
  EXPECT_EQ(in[3], 0);
  EXPECT_EQ(bd[0], 0);
  EXPECT_EQ(bd[1], 1);
  EXPECT_EQ(bd[2], 0);
  EXPECT_EQ(bd[3], 1);

  DMatrix<real_t> bary(this->kMemType, 3, 1);
  DMatrix<real_t> recovered(this->kMemType, 2, 1);
  DMatrix<real_t> point(this->kMemType, 2, 1);
  point << 0.25_r, 0.25_r;
  simplex.CartesianToBarycentric(point, bary);
  simplex.BarycentricToCartesian(bary, recovered);

  const real_t* b = bary.HostRead();
  EXPECT_NEAR(b[0], 0.5_r, GeometryTol());
  EXPECT_NEAR(b[1], 0.25_r, GeometryTol());
  EXPECT_NEAR(b[2], 0.25_r, GeometryTol());
  const real_t* r = recovered.HostRead();
  EXPECT_NEAR(r[0], 0.25_r, GeometryTol());
  EXPECT_NEAR(r[1], 0.25_r, GeometryTol());
}

TYPED_TEST(GeometryTest, SimplexOneAndThreeDimensionalCases) {
  DMatrix<real_t> segment_vertices(this->kMemType, 1, 2);
  segment_vertices << 0.0_r, 3.0_r;
  Simplex<real_t> segment(segment_vertices);
  EXPECT_EQ(segment.GetNDims(), 1);
  EXPECT_EQ(segment.GetNFaces(), 2);
  EXPECT_NEAR(segment.Magnitude(), 3.0_r, GeometryTol());

  DMatrix<real_t> segment_points(this->kMemType, 1, 4);
  segment_points << 1.5_r, 0.0_r, 3.0_r, 4.0_r;
  DVector<int> segment_inside(this->kMemType, 4);
  DVector<int> segment_boundary(this->kMemType, 4);
  segment.IsInside(segment_points, segment_inside);
  segment.IsOnBoundary(segment_points, segment_boundary);
  ExpectIntVector(segment_inside, {1, 0, 0, 0});
  ExpectIntVector(segment_boundary, {0, 1, 1, 0});

  DMatrix<real_t> vertices(this->kMemType, 3, 4);
  vertices << 0.0_r, 0.0_r, 0.0_r,
              1.0_r, 0.0_r, 0.0_r,
              0.0_r, 1.0_r, 0.0_r,
              0.0_r, 0.0_r, 1.0_r;
  Simplex<real_t> tetra(vertices);
  EXPECT_EQ(tetra.GetNDims(), 3);
  EXPECT_EQ(tetra.GetNFaces(), 4);
  EXPECT_NEAR(tetra.Magnitude(), 1.0_r / 6.0_r, GeometryTol());

  DMatrix<real_t> points(this->kMemType, 3, 4);
  points << 0.10_r, 0.10_r, 0.10_r,
            0.25_r, 0.25_r, 0.00_r,
            0.50_r, 0.00_r, 0.00_r,
            1.00_r, 1.00_r, 1.00_r;
  DVector<int> inside(this->kMemType, 4);
  DVector<int> boundary(this->kMemType, 4);
  tetra.IsInside(points, inside);
  tetra.IsOnBoundary(points, boundary);
  ExpectIntVector(inside, {1, 0, 0, 0});
  ExpectIntVector(boundary, {0, 1, 1, 0});

  DMatrix<real_t> bary(this->kMemType, 4, 4);
  tetra.CartesianToBarycentric(vertices, bary);
  const real_t* b = bary.HostRead();
  const auto& b_map = bary.GetMap();
  for (int col = 0; col < 4; ++col) {
    for (int row = 0; row < 4; ++row) {
      EXPECT_NEAR(b[b_map(row, col)], row == col ? 1.0_r : 0.0_r,
                  GeometryTol());
    }
  }
}

TYPED_TEST(GeometryTest, SimplexOuterNormalsAndTransform) {
  DMatrix<real_t> vertices(this->kMemType, 2, 3);
  vertices << 0.0_r, 0.0_r,
              1.0_r, 0.0_r,
              0.0_r, 1.0_r;
  Simplex<real_t> simplex(vertices);

  DMatrix<real_t> normals = simplex.GetOuterNormals();
  const real_t* n = normals.HostRead();
  const auto& n_map = normals.GetMap();
  const real_t* v = simplex.GetVertices().HostRead();
  const auto& v_map = simplex.GetVertices().GetMap();
  const int* offsets = simplex.GetFaceOffsets().HostRead();
  const int* indices = simplex.GetFaceIndices().HostRead();
  const real_t centroid[] = {1.0_r / 3.0_r, 1.0_r / 3.0_r};

  for (int face = 0; face < simplex.GetNFaces(); ++face) {
    real_t norm_sq = 0.0_r;
    for (int d = 0; d < 2; ++d) norm_sq += Square(n[n_map(d, face)]);
    EXPECT_NEAR(norm_sq, 1.0_r, GeometryTol());

    const int first_vertex = indices[offsets[face]];
    real_t inward_dot = 0.0_r;
    for (int d = 0; d < 2; ++d) {
      inward_dot +=
          n[n_map(d, face)] * (centroid[d] - v[v_map(d, first_vertex)]);
    }
    EXPECT_LT(inward_dot, -GeometryTol());
  }

  DMatrix<real_t> points(this->kMemType, 2, 3);
  points << 0.0_r, 0.0_r,
            0.25_r, 0.50_r,
            1.0_r, 0.0_r;
  DMatrix<real_t> target(this->kMemType, 2, 3);
  target << 1.0_r, 1.0_r,
            3.0_r, 1.0_r,
            1.0_r, 5.0_r;
  DMatrix<real_t> mapped(this->kMemType, 2, 3);
  simplex.Transform(points, target, mapped);
  ExpectMatrixColumnNear(mapped, 0, {1.0_r, 1.0_r});
  ExpectMatrixColumnNear(mapped, 1, {1.5_r, 3.0_r});
  ExpectMatrixColumnNear(mapped, 2, {3.0_r, 1.0_r});

  DTensor<real_t, 3> targets(this->kMemType, 2, 3, 2);
  auto& target_map = targets.GetMap();
  real_t* target_data = targets.HostWrite();
  const real_t target0[] = {1.0_r, 1.0_r, 3.0_r, 1.0_r, 1.0_r, 5.0_r};
  const real_t target1[] = {0.0_r, 0.0_r, 0.0_r, 2.0_r, 4.0_r, 0.0_r};
  for (int c = 0; c < 3; ++c) {
    for (int d = 0; d < 2; ++d) {
      target_data[target_map(d, c, 0)] = target0[2 * c + d];
      target_data[target_map(d, c, 1)] = target1[2 * c + d];
    }
  }

  DTensor<real_t, 3> mapped_batch(this->kMemType, 2, 3, 2);
  simplex.Transform(points, targets, mapped_batch);
  const real_t* mapped_batch_data = mapped_batch.HostRead();
  const auto& mapped_batch_map = mapped_batch.GetMap();
  EXPECT_NEAR(mapped_batch_data[mapped_batch_map(0, 1, 0)], 1.5_r,
              GeometryTol());
  EXPECT_NEAR(mapped_batch_data[mapped_batch_map(1, 1, 0)], 3.0_r,
              GeometryTol());
  EXPECT_NEAR(mapped_batch_data[mapped_batch_map(0, 1, 1)], 2.0_r,
              GeometryTol());
  EXPECT_NEAR(mapped_batch_data[mapped_batch_map(1, 1, 1)], 0.5_r,
              GeometryTol());
}

TYPED_TEST(GeometryTest, GenericPolytopeInsideAndBoundary) {
  DMatrix<real_t> vertices(this->kMemType, 2, 3);
  vertices << 0.0_r, 0.0_r,
              1.0_r, 0.0_r,
              0.0_r, 1.0_r;
  DVector<int> face_offsets(this->kMemType, 4);
  DVector<int> face_indices(this->kMemType, 6);
  face_offsets << 0, 2, 4, 6;
  face_indices << 0, 1, 0, 2, 1, 2;
  Polytope<real_t> polytope(vertices, face_offsets, face_indices);

  DMatrix<real_t> points(this->kMemType, 2, 3);
  points << 0.25_r, 0.25_r,
            0.50_r, 0.00_r,
            2.00_r, 0.00_r;
  DVector<int> inside(this->kMemType, 3);
  DVector<int> boundary(this->kMemType, 3);
  polytope.IsInside(points, inside);
  polytope.IsOnBoundary(points, boundary);

  const int* in = inside.HostRead();
  const int* bd = boundary.HostRead();
  EXPECT_EQ(in[0], 1);
  EXPECT_EQ(in[1], 1);
  EXPECT_EQ(in[2], 0);
  EXPECT_EQ(bd[0], 0);
  EXPECT_EQ(bd[1], 1);
  EXPECT_EQ(bd[2], 0);
}

TYPED_TEST(GeometryTest, GenericPolytopeSquareAndTetrahedron) {
  DMatrix<real_t> square_vertices(this->kMemType, 2, 4);
  square_vertices << 0.0_r, 0.0_r,
                     1.0_r, 0.0_r,
                     1.0_r, 1.0_r,
                     0.0_r, 1.0_r;
  DVector<int> square_offsets(this->kMemType, 5);
  DVector<int> square_indices(this->kMemType, 8);
  square_offsets << 0, 2, 4, 6, 8;
  square_indices << 0, 1, 1, 2, 2, 3, 3, 0;
  Polytope<real_t> square(square_vertices, square_offsets, square_indices);

  DMatrix<real_t> square_points(this->kMemType, 2, 4);
  square_points << 0.5_r, 0.5_r,
                   1.0_r, 0.5_r,
                   0.0_r, 0.0_r,
                   1.5_r, 0.5_r;
  DVector<int> square_inside(this->kMemType, 4);
  DVector<int> square_boundary(this->kMemType, 4);
  square.IsInside(square_points, square_inside);
  square.IsOnBoundary(square_points, square_boundary);
  {
    SCOPED_TRACE("square inside");
    ExpectIntVector(square_inside, {1, 1, 1, 0});
  }
  {
    SCOPED_TRACE("square boundary");
    ExpectIntVector(square_boundary, {0, 1, 1, 0});
  }

  DMatrix<real_t> vertices(this->kMemType, 3, 4);
  vertices << 0.0_r, 0.0_r, 0.0_r,
              1.0_r, 0.0_r, 0.0_r,
              0.0_r, 1.0_r, 0.0_r,
              0.0_r, 0.0_r, 1.0_r;
  DVector<int> offsets(this->kMemType, 5);
  DVector<int> indices(this->kMemType, 12);
  offsets << 0, 3, 6, 9, 12;
  indices << 1, 2, 3,
             0, 2, 3,
             0, 1, 3,
             0, 1, 2;
  Polytope<real_t> tetra(vertices, offsets, indices);

  DMatrix<real_t> points(this->kMemType, 3, 6);
  points << 0.10_r, 0.10_r, 0.10_r,
            0.25_r, 0.25_r, 0.00_r,
            0.50_r, 0.00_r, 0.00_r,
            0.00_r, 0.00_r, 0.00_r,
            2.00_r, 2.00_r, 0.00_r,
            1.00_r, 1.00_r, 1.00_r;
  DVector<int> inside(this->kMemType, 6);
  DVector<int> boundary(this->kMemType, 6);
  tetra.IsInside(points, inside);
  tetra.IsOnBoundary(points, boundary);
  {
    SCOPED_TRACE("tetra inside");
    ExpectIntVector(inside, {1, 1, 1, 1, 0, 0});
  }
  {
    SCOPED_TRACE("tetra boundary");
    ExpectIntVector(boundary, {0, 1, 1, 1, 0, 0});
  }
}

TYPED_TEST(GeometryTest, SegmentByPlaneIntersections) {
  SegmentByPlaneIntersector<real_t> intersector(3);
  DMatrix<real_t> x1(this->kMemType, 3, 3);
  DMatrix<real_t> x2(this->kMemType, 3, 3);
  x1 << 0.0_r, 0.0_r, 0.0_r,
        0.0_r, 1.0_r, 0.0_r,
        0.0_r, 2.0_r, 0.0_r;
  x2 << 2.0_r, 0.0_r, 0.0_r,
        2.0_r, 1.0_r, 0.0_r,
        2.0_r, 2.0_r, 0.0_r;
  DMatrix<real_t> normals(this->kMemType, 3, 1);
  normals << 1.0_r, 0.0_r, 0.0_r;
  DVector<real_t> offsets(this->kMemType, 1);
  offsets << -1.0_r;
  DMatrix<real_t> intersections;
  DVector<int> tf;

  intersector.Intersect(x1, x2, normals, offsets, intersections, tf);

  EXPECT_EQ(intersections.GetExtent(1), 3);
  const int* flags = tf.HostRead();
  EXPECT_EQ(flags[0], 1);
  EXPECT_EQ(flags[1], 1);
  EXPECT_EQ(flags[2], 1);
  const real_t* x = intersections.HostRead();
  const auto& map = intersections.GetMap();
  for (int p = 0; p < 3; ++p) {
    EXPECT_NEAR(x[map(0, p)], 1.0_r, GeometryTol());
  }
}

TYPED_TEST(GeometryTest, SegmentByPlaneEdgeCases) {
  SegmentByPlaneIntersector<real_t> intersector(3);

  DMatrix<real_t> x1(this->kMemType, 3, 1);
  DMatrix<real_t> x2(this->kMemType, 3, 1);
  x1 << 0.0_r, 0.0_r, 0.0_r;
  x2 << 4.0_r, 0.0_r, 0.0_r;
  DMatrix<real_t> normals(this->kMemType, 3, 3);
  normals << 1.0_r, 0.0_r, 0.0_r,
             1.0_r, 0.0_r, 0.0_r,
             1.0_r, 0.0_r, 0.0_r;
  DVector<real_t> offsets(this->kMemType, 3);
  offsets << -1.0_r, -2.0_r, -5.0_r;
  DMatrix<real_t> intersections;
  DVector<int> tf;
  intersector.Intersect(x1, x2, normals, offsets, intersections, tf);
  ExpectIntVector(tf, {1, 1, 0});
  EXPECT_EQ(intersections.GetExtent(1), 2);
  ExpectMatrixColumnNear(intersections, 0, {1.0_r, 0.0_r, 0.0_r});
  ExpectMatrixColumnNear(intersections, 1, {2.0_r, 0.0_r, 0.0_r});

  DMatrix<real_t> plane_normal(this->kMemType, 3, 1);
  plane_normal << 0.0_r, 0.0_r, 1.0_r;
  DVector<real_t> plane_offset(this->kMemType, 1);
  plane_offset << 0.0_r;
  DMatrix<real_t> line_in_plane_end(this->kMemType, 3, 1);
  line_in_plane_end << 1.0_r, 1.0_r, 0.0_r;
  intersector.Intersect(x1, line_in_plane_end, plane_normal, plane_offset,
                        intersections, tf);
  ExpectIntVector(tf, {0});
  EXPECT_EQ(intersections.GetExtent(1), 0);

  DMatrix<real_t> point(this->kMemType, 3, 1);
  point << 1.0_r, 2.0_r, 3.0_r;
  DMatrix<real_t> point_normal(this->kMemType, 3, 1);
  point_normal << 1.0_r, 0.0_r, 0.0_r;
  DVector<real_t> point_offset(this->kMemType, 1);
  point_offset << -1.0_r;
  intersector.Intersect(point, point, point_normal, point_offset,
                        intersections, tf);
  ExpectIntVector(tf, {1});
  EXPECT_EQ(intersections.GetExtent(1), 1);
  ExpectMatrixColumnNear(intersections, 0, {1.0_r, 2.0_r, 3.0_r});
}

TYPED_TEST(GeometryTest, SegmentBySegmentIntersections) {
  SegmentBySegmentIntersector<real_t> intersector(2);
  DMatrix<real_t> x1(this->kMemType, 2, 2);
  DMatrix<real_t> x2(this->kMemType, 2, 2);
  DMatrix<real_t> x3(this->kMemType, 2, 2);
  DMatrix<real_t> x4(this->kMemType, 2, 2);
  x1 << 0.0_r, 0.0_r,
        0.0_r, 0.0_r;
  x2 << 1.0_r, 1.0_r,
        1.0_r, 2.0_r;
  x3 << 0.0_r, 1.0_r,
        2.0_r, 1.0_r;
  x4 << 1.0_r, 0.0_r,
        3.0_r, 3.0_r;
  DMatrix<real_t> intersections;
  DVector<int> tf;

  intersector.Intersect(x1, x2, x3, x4, intersections, tf);

  EXPECT_EQ(intersections.GetExtent(1), 1);
  const int* flags = tf.HostRead();
  EXPECT_EQ(flags[0], 1);
  EXPECT_EQ(flags[1], 0);
  const real_t* x = intersections.HostRead();
  const auto& map = intersections.GetMap();
  EXPECT_NEAR(x[map(0, 0)], 0.5_r, GeometryTol());
  EXPECT_NEAR(x[map(1, 0)], 0.5_r, GeometryTol());
}

TYPED_TEST(GeometryTest, SegmentBySegmentEdgeCases) {
  SegmentBySegmentIntersector<real_t> intersector2(2);

  DMatrix<real_t> x1(this->kMemType, 2, 3);
  DMatrix<real_t> x2(this->kMemType, 2, 3);
  DMatrix<real_t> x3(this->kMemType, 2, 3);
  DMatrix<real_t> x4(this->kMemType, 2, 3);
  x1 << 1.0_r, 1.0_r,
        1.0_r, 1.0_r,
        0.0_r, 0.0_r;
  x2 << 1.0_r, 1.0_r,
        1.0_r, 1.0_r,
        1.0_r, 1.0_r;
  x3 << 0.0_r, 0.0_r,
        1.0_r, 1.0_r,
        2.0_r, 2.0_r;
  x4 << 2.0_r, 2.0_r,
        1.0_r, 1.0_r,
        3.0_r, 3.0_r;

  DMatrix<real_t> intersections;
  DVector<int> tf;
  intersector2.Intersect(x1, x2, x3, x4, intersections, tf);
  ExpectIntVector(tf, {1, 1, 0});
  EXPECT_EQ(intersections.GetExtent(1), 2);
  ExpectMatrixColumnNear(intersections, 0, {1.0_r, 1.0_r});
  ExpectMatrixColumnNear(intersections, 1, {1.0_r, 1.0_r});

  SegmentBySegmentIntersector<real_t> intersector3(3);
  DMatrix<real_t> s1(this->kMemType, 3, 1);
  DMatrix<real_t> s2(this->kMemType, 3, 1);
  DMatrix<real_t> s3(this->kMemType, 3, 1);
  DMatrix<real_t> s4(this->kMemType, 3, 1);
  s1 << 0.0_r, 0.0_r, 0.0_r;
  s2 << 1.0_r, 0.0_r, 0.0_r;
  s3 << 0.0_r, 0.0_r, 1.0_r;
  s4 << 1.0_r, 0.0_r, 1.0_r;
  intersector3.Intersect(s1, s2, s3, s4, intersections, tf);
  ExpectIntVector(tf, {0});
  EXPECT_EQ(intersections.GetExtent(1), 0);

  SegmentBySegmentIntersector<real_t> intersector4(4);
  DMatrix<real_t> h1(this->kMemType, 4, 1);
  DMatrix<real_t> h2(this->kMemType, 4, 1);
  DMatrix<real_t> h3(this->kMemType, 4, 1);
  DMatrix<real_t> h4(this->kMemType, 4, 1);
  h1 << 0.0_r, 0.0_r, 0.0_r, 0.0_r;
  h2 << 1.0_r, 1.0_r, 1.0_r, 1.0_r;
  h3 << 0.0_r, 0.0_r, 1.0_r, 1.0_r;
  h4 << 1.0_r, 1.0_r, 0.0_r, 0.0_r;
  intersector4.Intersect(h1, h2, h3, h4, intersections, tf);
  ExpectIntVector(tf, {1});
  EXPECT_EQ(intersections.GetExtent(1), 1);
  ExpectMatrixColumnNear(intersections, 0,
                         {0.5_r, 0.5_r, 0.5_r, 0.5_r});
}

}  // namespace mdecpp
