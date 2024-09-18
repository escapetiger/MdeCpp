#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include "mde/mesh/polytope.h"

namespace mde {

namespace mesh {

TEST(PointTest, Creation) {
  Point<int> p({3});
  EXPECT_EQ(p.VertexCount(), 1);
  EXPECT_EQ(p.EdgeCount(), 0);
  EXPECT_EQ(p.FaceCount(), 0);
  auto &v = p.Vertices();
  EXPECT_EQ(v.size(), 1);
  for (auto i = 0; i < v.size(); ++i) {
    EXPECT_EQ(v[i], i + 3);
  }
}

TEST(LineTest, Creation) {
  Line<int> p({3, 4});
  EXPECT_EQ(p.VertexCount(), 2);
  EXPECT_EQ(p.EdgeCount(), 0);
  EXPECT_EQ(p.FaceCount(), 0);
  auto &v = p.Vertices();
  EXPECT_EQ(v.size(), 2);
  for (auto i = 0; i < v.size(); ++i) {
    EXPECT_EQ(v[i], i + 3);
  }
}

TEST(TriangleTest, Creation) {
  Triangle<int> p({3, 4, 5});
  EXPECT_EQ(p.VertexCount(), 3);
  EXPECT_EQ(p.EdgeCount(), 3);
  EXPECT_EQ(p.FaceCount(), 0);
  auto &v = p.Vertices();
  EXPECT_EQ(v.size(), 3);
  for (auto i = 0; i < v.size(); ++i) {
    EXPECT_EQ(v[i], i + 3);
  }
}

TEST(QuadraliteralTest, Creation) {
  Quadraliteral<int> p({3, 4, 5, 6});
  EXPECT_EQ(p.VertexCount(), 4);
  EXPECT_EQ(p.EdgeCount(), 4);
  EXPECT_EQ(p.FaceCount(), 0);
  auto &v = p.Vertices();
  EXPECT_EQ(v.size(), 4);
  for (auto i = 0; i < v.size(); ++i) {
    EXPECT_EQ(v[i], i + 3);
  }
}
TEST(TetrahedronTest, Creation) {
  Tetrahedron<int> p({3, 4, 5, 6});
  EXPECT_EQ(p.VertexCount(), 4);
  EXPECT_EQ(p.EdgeCount(), 6);
  EXPECT_EQ(p.FaceCount(), 4);
  auto &v = p.Vertices();
  EXPECT_EQ(v.size(), 4);
  for (auto i = 0; i < v.size(); ++i) {
    EXPECT_EQ(v[i], i + 3);
  }
}

TEST(Hexahedron, Creation) {
  Hexahedron<int> p({3, 4, 5, 6, 7, 8, 9, 10});
  EXPECT_EQ(p.VertexCount(), 8);
  EXPECT_EQ(p.EdgeCount(), 12);
  EXPECT_EQ(p.FaceCount(), 6);
  auto &v = p.Vertices();
  EXPECT_EQ(v.size(), 8);
  for (auto i = 0; i < v.size(); ++i) {
    EXPECT_EQ(v[i], i + 3);
  }
}
}  // namespace mesh

}  // namespace mde
