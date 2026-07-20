// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/mesh/unit_test_mesh.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "common/common.h"
#include "mesh/mesh.h"

namespace mdecpp {

namespace {

real_t TestTol() {
#ifdef MDECPP_USE_DOUBLE
  return 1e-12_r;
#else
  return 1e-5_r;
#endif
}

#ifdef MDECPP_USE_EXCEPTION
#define EXPECT_MDECPP_FAILURE(statement) EXPECT_THROW(statement, ErrorException)
#else
#define EXPECT_MDECPP_FAILURE(statement) EXPECT_DEATH(statement, "MDECPP")
#endif

DVector<real_t> MakeVector(std::initializer_list<real_t> values) {
  DVector<real_t> result(static_cast<int>(values.size()));
  real_t* data = result.HostWrite();
  int i = 0;
  for (real_t value : values) data[i++] = value;
  return result;
}

DVector<int> MakeIntVector(std::initializer_list<int> values) {
  DVector<int> result(static_cast<int>(values.size()));
  int* data = result.HostWrite();
  int i = 0;
  for (int value : values) data[i++] = value;
  return result;
}

DMatrix<real_t> MakeMatrix(int rows, int cols,
                           std::initializer_list<real_t> values) {
  DMatrix<real_t> result(rows, cols);
  EXPECT_EQ(static_cast<int>(values.size()), rows * cols);
  real_t* data = result.HostWrite();
  const auto& map = result.GetMap();
  int i = 0;
  for (real_t value : values) {
    const int row = i % rows;
    const int col = i / rows;
    data[map(row, col)] = value;
    ++i;
  }
  return result;
}

DMatrix<int> MakeIntMatrix(int rows, int cols,
                           std::initializer_list<int> values) {
  DMatrix<int> result(rows, cols);
  EXPECT_EQ(static_cast<int>(values.size()), rows * cols);
  int* data = result.HostWrite();
  const auto& map = result.GetMap();
  int i = 0;
  for (int value : values) {
    const int row = i % rows;
    const int col = i / rows;
    data[map(row, col)] = value;
    ++i;
  }
  return result;
}

Grid<real_t> MakeNonuniformGrid2D() {
  return Grid<real_t>(
      MakeIntVector({4, 3}),
      MakeVector({0.0_r, 0.2_r, 0.7_r, 1.0_r, 0.0_r, 0.3_r, 1.0_r}));
}

}  // namespace

TEST(MeshTimelineTest, StaticTimelineAdvancesThroughSentinel) {
  StaticTimeline<real_t> timeline(
      MakeVector({0.0_r, 0.1_r, 0.2_r, 0.5_r, 1.0_r}));

  EXPECT_NEAR(timeline.GetFinal(), 1.0_r, TestTol());
  EXPECT_NEAR(timeline.GetNow(), 0.0_r, TestTol());
  EXPECT_EQ(timeline.GetCount(), 1);
  EXPECT_EQ(timeline.GetNTotalTimeSteps(), 5);
  EXPECT_NEAR(timeline.GetStepSize(), 0.1_r, TestTol());

  timeline.Advance();
  EXPECT_NEAR(timeline.GetNow(), 0.1_r, TestTol());
  EXPECT_EQ(timeline.GetCount(), 2);

  timeline.Advance();
  timeline.Advance();
  timeline.Advance();
  EXPECT_NEAR(timeline.GetNow(), 1.0_r, TestTol());
  EXPECT_FALSE(timeline.IsExhausted());
  EXPECT_TRUE(std::isinf(timeline.GetStepSize()));

  timeline.Advance();
  EXPECT_TRUE(timeline.IsExhausted());
  EXPECT_TRUE(std::isnan(timeline.GetStepSize()));
  EXPECT_MDECPP_FAILURE(timeline.Advance());

  timeline.Reset();
  EXPECT_NEAR(timeline.GetNow(), 0.0_r, TestTol());
  EXPECT_EQ(timeline.GetCount(), 1);
}

TEST(MeshTimelineTest, StaticTimelineValidationAndUniformConstruction) {
  StaticTimeline<real_t> timeline(4, 2.0_r);
  const real_t* nodes = timeline.GetNodes().HostRead();
  EXPECT_NEAR(nodes[0], 0.0_r, TestTol());
  EXPECT_NEAR(nodes[1], 0.5_r, TestTol());
  EXPECT_NEAR(nodes[4], 2.0_r, TestTol());
  EXPECT_TRUE(std::isinf(nodes[5]));

  EXPECT_MDECPP_FAILURE(
      (void)StaticTimeline<real_t>(MakeVector({0.0_r, 0.2_r, 0.1_r})));
  EXPECT_MDECPP_FAILURE((void)StaticTimeline<real_t>(0, 1.0_r));
}

TEST(MeshTimelineTest, DynamicTimelineStepQueues) {
  DynamicTimeline<real_t> timeline(1.0_r, 2);

  EXPECT_NEAR(timeline.GetNow(), 0.0_r, TestTol());
  EXPECT_NEAR(timeline.GetNext(), 0.0_r, TestTol());
  EXPECT_TRUE(timeline.HasStepSizeChanged());
  EXPECT_EQ(timeline.GetStepSizeQueue().GetSize(), 3);

  timeline.SetTimeStep(0.4_r, 1.0_r, 1.0_r);
  EXPECT_NEAR(timeline.GetStepSize(), 0.16_r, TestTol());
  EXPECT_NEAR(timeline.GetNext(), 0.16_r, TestTol());

  timeline.Advance();
  EXPECT_NEAR(timeline.GetNow(), 0.16_r, TestTol());
  EXPECT_EQ(timeline.GetCount(), 2);
  EXPECT_NEAR(timeline.GetStepSizeQueue().HostRead()[1], 0.16_r, TestTol());

  timeline.SetTimeStep(0.3_r, 1.0_r, 1.0_r);
  EXPECT_NEAR(timeline.GetStepSize(), 0.3_r, TestTol());
  EXPECT_TRUE(timeline.HasStepSizeChanged());

  timeline.SetTimeStep(2.0_r);
  EXPECT_NEAR(timeline.GetStepSize(), 0.84_r, TestTol());
  timeline.Advance();
  EXPECT_TRUE(timeline.IsExhausted());
  EXPECT_MDECPP_FAILURE(timeline.Advance());
}

TEST(MeshGraphTest, ExplicitGraphUsesColumnVerticesAndEdges) {
  DMatrix<real_t> vertices =
      MakeMatrix(2, 4, {0.0_r, 0.0_r, 1.0_r, 0.0_r,
                        0.0_r, 1.0_r, 1.0_r, 1.0_r});
  DMatrix<int> edges = MakeIntMatrix(2, 4, {0, 1, 0, 2, 1, 3, 2, 3});

  Graph<real_t> graph(vertices, edges);

  EXPECT_EQ(graph.GetNDims(), 2);
  EXPECT_EQ(graph.GetNVertices(), 4);
  EXPECT_EQ(graph.GetNEdges(), 4);
  EXPECT_NEAR(graph.GetVertices().HostRead()[0], 0.0_r, TestTol());

  EXPECT_MDECPP_FAILURE(
      (void)Graph<real_t>(vertices, MakeIntMatrix(2, 1, {0, 4})));
  EXPECT_MDECPP_FAILURE(
      (void)Graph<real_t>(vertices, MakeIntMatrix(2, 1, {-1, 2})));
  EXPECT_MDECPP_FAILURE(
      (void)Graph<real_t>(vertices, MakeIntMatrix(3, 1, {0, 1, 2})));
}

TEST(MeshGraphTest, SeparableGraphExpandsTensorProduct) {
  SeparableGraph<real_t> graph = SeparableGraph<real_t>::FromAxisVertices(
      MakeIntVector({3, 2}), MakeVector({0.0_r, 1.0_r, 2.0_r, 0.0_r, 1.0_r}));

  EXPECT_EQ(graph.GetNDims(), 2);
  EXPECT_EQ(graph.GetNTotalVertices(), 6);
  EXPECT_EQ(graph.GetNTotalEdges(), 7);
  EXPECT_EQ(graph.GetNVertices().HostRead()[0], 3);
  EXPECT_EQ(graph.GetNEdges().HostRead()[1], 1);

  Graph<real_t> full = graph.Full();
  EXPECT_EQ(full.GetNVertices(), 6);
  EXPECT_EQ(full.GetNEdges(), 7);

  const real_t* vertices = full.GetVertices().HostRead();
  const auto& vmap = full.GetVertices().GetMap();
  EXPECT_NEAR(vertices[vmap(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(vertices[vmap(0, 2)], 2.0_r, TestTol());
  EXPECT_NEAR(vertices[vmap(1, 3)], 1.0_r, TestTol());

  const int* edges = full.GetEdges().HostRead();
  const auto& emap = full.GetEdges().GetMap();
  EXPECT_EQ(edges[emap(0, 0)], 0);
  EXPECT_EQ(edges[emap(1, 0)], 1);
  EXPECT_EQ(edges[emap(0, 3)], 4);
  EXPECT_EQ(edges[emap(1, 3)], 5);
  EXPECT_EQ(edges[emap(0, 4)], 0);
  EXPECT_EQ(edges[emap(1, 4)], 3);
  EXPECT_EQ(edges[emap(0, 5)], 1);
  EXPECT_EQ(edges[emap(1, 5)], 4);
}

TEST(MeshGridTest, GridConstructionAndIndexing) {
  Grid<real_t> grid = MakeNonuniformGrid2D();

  EXPECT_EQ(grid.GetNDims(), 2);
  EXPECT_EQ(grid.GetNVertices(), 12);
  EXPECT_EQ(grid.GetNElements(), 6);
  EXPECT_EQ(grid.GetResolution().HostRead()[0], 3);
  EXPECT_EQ(grid.GetResolution().HostRead()[1], 2);

  DVector<real_t> x_centroids = grid.GetAxisCentroids(0);
  EXPECT_NEAR(x_centroids.HostRead()[0], 0.1_r, TestTol());
  EXPECT_NEAR(x_centroids.HostRead()[1], 0.45_r, TestTol());
  EXPECT_NEAR(x_centroids.HostRead()[2], 0.85_r, TestTol());

  DVector<int> multi = grid.LinearToMultiIndex(4);
  EXPECT_EQ(multi.HostRead()[0], 1);
  EXPECT_EQ(multi.HostRead()[1], 1);
  EXPECT_EQ(grid.MultiToLinearIndex(MakeIntVector({2, 1})), 5);

  DMatrix<real_t> bbox = grid.GetBBox();
  EXPECT_NEAR(bbox.HostRead()[bbox.GetMap()(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(bbox.HostRead()[bbox.GetMap()(1, 1)], 1.0_r, TestTol());
  EXPECT_NEAR(grid.ComputeMeasure(), 0.2_r, TestTol());
}

TEST(MeshGridTest, BoundaryAndNeighborQueries) {
  Grid<real_t> grid = MakeNonuniformGrid2D();

  DVector<int> left = grid.GetBoundaryElements(0);
  EXPECT_EQ(left.GetSize(), 2);
  EXPECT_EQ(left.HostRead()[0], 0);
  EXPECT_EQ(left.HostRead()[1], 3);

  DVector<int> top = grid.GetBoundaryElements(3);
  EXPECT_EQ(top.GetSize(), 3);
  EXPECT_EQ(top.HostRead()[0], 3);
  EXPECT_EQ(top.HostRead()[2], 5);

  UniformGrid<real_t> square(
      MakeVector({0.0_r, 0.0_r}), MakeVector({1.0_r, 1.0_r}),
      MakeIntVector({3, 3}));
  const int center = square.MultiToLinearIndex(MakeIntVector({1, 1}));
  EXPECT_EQ(center, 4);
  EXPECT_EQ(square.FindNeighborElement(center, 0), 3);
  EXPECT_EQ(square.FindNeighborElement(center, 1), 5);
  EXPECT_EQ(square.FindNeighborElement(center, 2), 1);
  EXPECT_EQ(square.FindNeighborElement(center, 3), 7);

  const int left_middle = square.MultiToLinearIndex(MakeIntVector({0, 1}));
  EXPECT_EQ(square.FindNeighborElement(left_middle, 0), -1);
  EXPECT_EQ(square.FindNeighborElement(left_middle, 0,
                                       MeshBoundaryCondition::kPeriodic),
            5);

  DVector<int> selected = MakeIntVector({0, 1, 3, 4});
  DVector<int> boundary = square.FindBoundaryElements(selected, 0);
  DVector<int> internal = square.FindInternalElements(selected, 0);
  EXPECT_EQ(boundary.GetSize(), 2);
  EXPECT_EQ(boundary.HostRead()[0], 0);
  EXPECT_EQ(boundary.HostRead()[1], 3);
  EXPECT_EQ(internal.GetSize(), 2);
  EXPECT_EQ(internal.HostRead()[0], 1);
  EXPECT_EQ(internal.HostRead()[1], 4);
  DVector<int> local_faces =
      square.FindNeighborLocalFaces(MakeIntVector({center}), 0);
  EXPECT_EQ(local_faces.HostRead()[0], 1);
}

TEST(MeshGridTest, GridGraphifyCollocateAndRefine) {
  Grid<real_t> grid = MakeNonuniformGrid2D();
  SeparableGraph<real_t> graph = grid.Graphify();
  EXPECT_EQ(graph.GetNTotalVertices(), grid.GetNVertices());
  EXPECT_EQ(graph.GetNTotalEdges(), 17);

  DMatrix<real_t> ref_nodes =
      MakeMatrix(2, 2, {0.0_r, 0.0_r, 0.5_r, -0.5_r});
  DVector<int> elements = MakeIntVector({4});
  DMatrix<real_t> y = grid.Collocate(ref_nodes, elements);
  const real_t* data = y.HostRead();
  const auto& map = y.GetMap();
  EXPECT_NEAR(data[map(0, 0)], 0.45_r, TestTol());
  EXPECT_NEAR(data[map(1, 0)], 0.65_r, TestTol());
  EXPECT_NEAR(data[map(0, 1)], 0.70_r, TestTol());
  EXPECT_NEAR(data[map(1, 1)], 0.30_r, TestTol());

  Grid<real_t> line(MakeIntVector({3}), MakeVector({0.0_r, 0.5_r, 1.0_r}));
  Grid<real_t> refined = line.Refine(1);
  EXPECT_EQ(refined.GetResolution().HostRead()[0], 4);
  DVector<real_t> vertices = refined.GetAxisVertices(0);
  EXPECT_NEAR(vertices.HostRead()[1], 0.25_r, TestTol());
  EXPECT_NEAR(vertices.HostRead()[3], 0.75_r, TestTol());
}

TEST(MeshGridTest, JacobianDataForNonuniformGrid) {
  Grid<real_t> grid = MakeNonuniformGrid2D();

  DVector<real_t> det = grid.ComputeElementJacobianDeterminants();
  const real_t expected_det[] = {0.06_r, 0.15_r, 0.09_r,
                                 0.14_r, 0.35_r, 0.21_r};
  for (int i = 0; i < det.GetSize(); ++i) {
    EXPECT_NEAR(det.HostRead()[i], expected_det[i], TestTol());
  }

  DTensor<real_t, 3> jac = grid.ComputeElementJacobians();
  const auto& jmap = jac.GetMap();
  EXPECT_NEAR(jac.HostRead()[jmap(0, 0, 4)], 0.5_r, TestTol());
  EXPECT_NEAR(jac.HostRead()[jmap(1, 1, 4)], 0.7_r, TestTol());

  DTensor<real_t, 3> inv = grid.ComputeElementInverseJacobians();
  const auto& imap = inv.GetMap();
  EXPECT_NEAR(inv.HostRead()[imap(0, 0, 4)], 2.0_r, TestTol());
  EXPECT_NEAR(inv.HostRead()[imap(1, 1, 4)], 1.0_r / 0.7_r, TestTol());

  DVector<real_t> face0 = grid.ComputeFaceJacobianDeterminants(0);
  const real_t expected_face0[] = {0.3_r, 0.3_r, 0.3_r,
                                   0.7_r, 0.7_r, 0.7_r};
  for (int i = 0; i < face0.GetSize(); ++i) {
    EXPECT_NEAR(face0.HostRead()[i], expected_face0[i], TestTol());
  }

  DVector<real_t> face2 = grid.ComputeFaceJacobianDeterminants(2);
  const real_t expected_face2[] = {0.2_r, 0.5_r, 0.3_r,
                                   0.2_r, 0.5_r, 0.3_r};
  for (int i = 0; i < face2.GetSize(); ++i) {
    EXPECT_NEAR(face2.HostRead()[i], expected_face2[i], TestTol());
  }

  DVector<real_t> scaling0 = grid.ComputeFaceScalingFactors(0);
  EXPECT_NEAR(scaling0.HostRead()[0], 5.0_r, TestTol());
  EXPECT_NEAR(scaling0.HostRead()[4], 2.0_r, TestTol());

  DVector<real_t> n0 = grid.ComputeOutwardNormal(0);
  DVector<real_t> n3 = grid.ComputeOutwardNormal(3);
  EXPECT_NEAR(n0.HostRead()[0], -1.0_r, TestTol());
  EXPECT_NEAR(n0.HostRead()[1], 0.0_r, TestTol());
  EXPECT_NEAR(n3.HostRead()[0], 0.0_r, TestTol());
  EXPECT_NEAR(n3.HostRead()[1], 1.0_r, TestTol());

  DVector<real_t> direction = grid.ComputeDirection();
  EXPECT_NEAR(direction.HostRead()[0], 1.0_r / std::sqrt(2.0_r), TestTol());
  EXPECT_NEAR(direction.HostRead()[1], 1.0_r / std::sqrt(2.0_r), TestTol());
}

TEST(MeshGridTest, UniformGridBuildsPackedAxes) {
  UniformGrid<real_t> grid(
      MakeVector({0.0_r, -1.0_r}), MakeVector({1.0_r, 3.0_r}),
      MakeIntVector({2, 4}));

  EXPECT_EQ(grid.GetNDims(), 2);
  EXPECT_EQ(grid.GetNElements(), 8);
  DVector<real_t> x = grid.GetAxisVertices(0);
  DVector<real_t> y = grid.GetAxisVertices(1);
  EXPECT_NEAR(x.HostRead()[1], 0.5_r, TestTol());
  EXPECT_NEAR(y.HostRead()[2], 1.0_r, TestTol());

  EXPECT_MDECPP_FAILURE((void)UniformGrid<real_t>(
      MakeVector({0.0_r}), MakeVector({1.0_r}), MakeIntVector({0})));
  EXPECT_MDECPP_FAILURE((void)UniformGrid<real_t>(
      MakeVector({1.0_r}), MakeVector({0.0_r}), MakeIntVector({2})));
}

TEST(MeshGridTest, UniformGridRefinePreservesUniformTypeAndBounds) {
  UniformGrid<real_t> grid(
      MakeVector({-1.0_r, 0.0_r}), MakeVector({1.0_r, 2.0_r}),
      MakeIntVector({2, 1}));

  UniformGrid<real_t> refined = grid.Refine(2);
  EXPECT_EQ(refined.GetResolution().HostRead()[0], 8);
  EXPECT_EQ(refined.GetResolution().HostRead()[1], 4);

  DVector<real_t> x = refined.GetAxisVertices(0);
  DVector<real_t> y = refined.GetAxisVertices(1);
  EXPECT_NEAR(x.HostRead()[0], -1.0_r, TestTol());
  EXPECT_NEAR(x.HostRead()[4], 0.0_r, TestTol());
  EXPECT_NEAR(x.HostRead()[8], 1.0_r, TestTol());
  EXPECT_NEAR(y.HostRead()[0], 0.0_r, TestTol());
  EXPECT_NEAR(y.HostRead()[4], 2.0_r, TestTol());
}

TEST(MeshTriangulationTest, ConstructorBuildsFacesAndOrientsElements) {
  DMatrix<real_t> vertices =
      MakeMatrix(2, 3, {0.0_r, 0.0_r, 1.0_r, 0.0_r, 0.0_r, 1.0_r});
  DMatrix<int> elements = MakeIntMatrix(3, 1, {0, 2, 1});

  Triangulation<real_t> mesh(vertices, elements);

  EXPECT_EQ(mesh.GetNDims(), 2);
  EXPECT_EQ(mesh.GetNVertices(), 3);
  EXPECT_EQ(mesh.GetNElements(), 1);
  EXPECT_EQ(mesh.GetNVerticesPerElement(), 3);
  EXPECT_EQ(mesh.GetNFaces(), 3);
  EXPECT_EQ(mesh.GetNBoundaryFaces(), 3);

  DVector<real_t> det = mesh.ComputeElementJacobianDeterminants();
  EXPECT_NEAR(det.HostRead()[0], 1.0_r, TestTol());
  EXPECT_EQ(mesh.GetElements().HostRead()[mesh.GetElements().GetMap()(1, 0)],
            1);
  EXPECT_EQ(mesh.GetElements().HostRead()[mesh.GetElements().GetMap()(2, 0)],
            2);
}

TEST(MeshTriangulationTest, GraphifyAndElementVertexLookup) {
  DMatrix<real_t> vertices =
      MakeMatrix(2, 4, {0.0_r, 0.0_r, 1.0_r, 0.0_r,
                        0.0_r, 1.0_r, 1.0_r, 1.0_r});
  DMatrix<int> elements = MakeIntMatrix(3, 2, {0, 1, 2, 1, 3, 2});
  Triangulation<real_t> mesh(vertices, elements);

  EXPECT_EQ(mesh.GetNFaces(), 5);
  EXPECT_EQ(mesh.GetNBoundaryFaces(), 4);
  Graph<real_t> graph = mesh.Graphify();
  EXPECT_EQ(graph.GetNVertices(), 4);
  EXPECT_EQ(graph.GetNEdges(), 5);

  DTensor<real_t, 3> element_vertices =
      mesh.FindElementVertices(MakeIntVector({1}));
  const real_t* data = element_vertices.HostRead();
  const auto& map = element_vertices.GetMap();
  EXPECT_NEAR(data[map(0, 0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(data[map(1, 0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(data[map(0, 1, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(data[map(1, 1, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(data[map(0, 2, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(data[map(1, 2, 0)], 1.0_r, TestTol());
}

TEST(MeshTriangulationTest, CollocationAndElementJacobians) {
  DMatrix<real_t> vertices =
      MakeMatrix(2, 3, {0.0_r, 0.0_r, 1.0_r, 0.0_r, 0.0_r, 1.0_r});
  DMatrix<int> elements = MakeIntMatrix(3, 1, {0, 1, 2});
  Triangulation<real_t> mesh(vertices, elements);

  DMatrix<real_t> ref_nodes =
      MakeMatrix(2, 2, {1.0_r / 3.0_r, 1.0_r / 3.0_r, 0.25_r, 0.25_r});
  DMatrix<real_t> points = mesh.Collocate(ref_nodes);
  const real_t* point_data = points.HostRead();
  const auto& point_map = points.GetMap();
  EXPECT_NEAR(point_data[point_map(0, 0)], 1.0_r / 3.0_r, TestTol());
  EXPECT_NEAR(point_data[point_map(1, 0)], 1.0_r / 3.0_r, TestTol());
  EXPECT_NEAR(point_data[point_map(0, 1)], 0.25_r, TestTol());
  EXPECT_NEAR(point_data[point_map(1, 1)], 0.25_r, TestTol());

  DTensor<real_t, 3> jac = mesh.ComputeElementJacobians();
  const auto& jac_map = jac.GetMap();
  EXPECT_NEAR(jac.HostRead()[jac_map(0, 0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(jac.HostRead()[jac_map(1, 0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(jac.HostRead()[jac_map(0, 1, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(jac.HostRead()[jac_map(1, 1, 0)], 1.0_r, TestTol());

  DTensor<real_t, 3> inv = mesh.ComputeElementInverseJacobians();
  const auto& inv_map = inv.GetMap();
  EXPECT_NEAR(inv.HostRead()[inv_map(0, 0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(inv.HostRead()[inv_map(1, 1, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(mesh.ComputeMeasure(), 1.0_r, TestTol());
}

TEST(MeshTriangulationTest, FaceMeasuresNormalsAndNeighbors) {
  DMatrix<real_t> triangle_vertices =
      MakeMatrix(2, 3, {0.0_r, 0.0_r, 1.0_r, 0.0_r, 0.0_r, 1.0_r});
  Triangulation<real_t> triangle(triangle_vertices,
                                 MakeIntMatrix(3, 1, {0, 1, 2}));

  const real_t inv_sqrt2 = 1.0_r / std::sqrt(2.0_r);
  DVector<real_t> face0 = triangle.ComputeFaceJacobianDeterminants(0);
  DVector<real_t> face1 = triangle.ComputeFaceJacobianDeterminants(1);
  DVector<real_t> face2 = triangle.ComputeFaceJacobianDeterminants(2);
  EXPECT_NEAR(face0.HostRead()[0], std::sqrt(2.0_r), TestTol());
  EXPECT_NEAR(face1.HostRead()[0], 1.0_r, TestTol());
  EXPECT_NEAR(face2.HostRead()[0], 1.0_r, TestTol());

  DVector<real_t> scaling0 = triangle.ComputeFaceScalingFactors(0);
  EXPECT_NEAR(scaling0.HostRead()[0], std::sqrt(2.0_r), TestTol());

  DMatrix<real_t> n0 = triangle.ComputeOutwardNormals(0);
  DMatrix<real_t> n1 = triangle.ComputeOutwardNormals(1);
  DMatrix<real_t> n2 = triangle.ComputeOutwardNormals(2);
  EXPECT_NEAR(n0.HostRead()[n0.GetMap()(0, 0)], inv_sqrt2, TestTol());
  EXPECT_NEAR(n0.HostRead()[n0.GetMap()(1, 0)], inv_sqrt2, TestTol());
  EXPECT_NEAR(n1.HostRead()[n1.GetMap()(0, 0)], -1.0_r, TestTol());
  EXPECT_NEAR(n1.HostRead()[n1.GetMap()(1, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(n2.HostRead()[n2.GetMap()(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(n2.HostRead()[n2.GetMap()(1, 0)], -1.0_r, TestTol());

  DVector<real_t> direction = triangle.ComputeDirection();
  real_t direction_norm = 0.0_r;
  for (int d = 0; d < direction.GetSize(); ++d) {
    direction_norm += direction.HostRead()[d] * direction.HostRead()[d];
  }
  EXPECT_NEAR(direction_norm, 1.0_r, TestTol());
  EXPECT_GT(std::abs(direction.HostRead()[0] * inv_sqrt2 +
                     direction.HostRead()[1] * inv_sqrt2),
            1e-8_r);

  DMatrix<real_t> square_vertices =
      MakeMatrix(2, 4, {0.0_r, 0.0_r, 1.0_r, 0.0_r,
                        0.0_r, 1.0_r, 1.0_r, 1.0_r});
  DMatrix<int> square_elements = MakeIntMatrix(3, 2, {0, 1, 2, 1, 3, 2});
  Triangulation<real_t> square(square_vertices, square_elements);
  EXPECT_EQ(square.FindNeighborElement(0, 0), 1);
  EXPECT_EQ(square.FindNeighborLocalFace(0, 0), 1);
  EXPECT_EQ(square.FindNeighborElement(1, 1), 0);
  EXPECT_EQ(square.FindNeighborElement(0, 1), -1);
  EXPECT_EQ(square.GetBoundaryElements().GetSize(), 2);
  EXPECT_EQ(square.GetBoundaryElements(0).GetSize(), 1);

  DVector<int> selected = MakeIntVector({0, 1});
  DVector<int> boundary = square.FindBoundaryElements(selected, 1);
  DVector<int> internal = square.FindInternalElements(selected, 1);
  EXPECT_EQ(boundary.GetSize(), 1);
  EXPECT_EQ(boundary.HostRead()[0], 0);
  EXPECT_EQ(internal.GetSize(), 1);
  EXPECT_EQ(internal.HostRead()[0], 1);
}

TEST(MeshTriangulationTest, PeriodicFaceMapConnectsBoundaryNeighbors) {
  DMatrix<real_t> vertices =
      MakeMatrix(2, 4, {0.0_r, 0.0_r, 1.0_r, 0.0_r,
                        0.0_r, 1.0_r, 1.0_r, 1.0_r});
  DMatrix<int> elements = MakeIntMatrix(3, 2, {0, 1, 2, 1, 3, 2});
  Triangulation<real_t> mesh(vertices, elements);
  DMatrix<real_t> bbox = MakeMatrix(2, 2, {0.0_r, 1.0_r, 0.0_r, 1.0_r});

  EXPECT_FALSE(mesh.HasPeriodicFaceMap());
  EXPECT_EQ(mesh.FindNeighborElement(0, 1), -1);
  EXPECT_EQ(mesh.FindNeighborElement(0, 1, MeshBoundaryCondition::kPeriodic),
            -1);

  mesh.SetPeriodic(bbox);
  EXPECT_TRUE(mesh.HasPeriodicFaceMap());
  const DVector<int>& periodic = mesh.GetPeriodicFaceMap();
  int mapped_faces = 0;
  for (int f = 0; f < periodic.GetSize(); ++f) {
    if (periodic.HostRead()[f] >= 0) ++mapped_faces;
  }
  EXPECT_EQ(mapped_faces, 4);
  EXPECT_EQ(mesh.FindNeighborElement(0, 1, MeshBoundaryCondition::kPeriodic),
            1);
  EXPECT_EQ(mesh.FindNeighborLocalFace(0, 1, MeshBoundaryCondition::kPeriodic),
            2);
  EXPECT_EQ(mesh.FindNeighborElement(1, 2, MeshBoundaryCondition::kPeriodic),
            0);
}

TEST(MeshTriangulationTest, RefinesLinesAndTriangles) {
  DMatrix<real_t> line_vertices = MakeMatrix(1, 3, {0.0_r, 1.0_r, 2.0_r});
  DMatrix<int> line_elements = MakeIntMatrix(2, 2, {0, 1, 1, 2});
  Triangulation<real_t> line(line_vertices, line_elements);
  Triangulation<real_t> refined_line = line.Refine(1);

  EXPECT_EQ(refined_line.GetNVertices(), 5);
  EXPECT_EQ(refined_line.GetNElements(), 4);
  EXPECT_NEAR(refined_line.ComputeMeasure(), 0.5_r, TestTol());
  DVector<real_t> line_det = refined_line.ComputeElementJacobianDeterminants();
  for (int e = 0; e < line_det.GetSize(); ++e) {
    EXPECT_NEAR(line_det.HostRead()[e], 0.5_r, TestTol());
  }

  DMatrix<real_t> vertices =
      MakeMatrix(2, 3, {0.0_r, 0.0_r, 1.0_r, 0.0_r, 0.0_r, 1.0_r});
  Triangulation<real_t> triangle(vertices, MakeIntMatrix(3, 1, {0, 1, 2}));
  Triangulation<real_t> refined_triangle = triangle.Refine(1);

  EXPECT_EQ(refined_triangle.GetNVertices(), 6);
  EXPECT_EQ(refined_triangle.GetNElements(), 4);
  EXPECT_EQ(refined_triangle.GetNFaces(), 9);
  EXPECT_EQ(refined_triangle.GetNBoundaryFaces(), 6);
  EXPECT_NEAR(refined_triangle.ComputeMeasure(), 0.5_r, TestTol());

  DVector<real_t> tri_det =
      refined_triangle.ComputeElementJacobianDeterminants();
  for (int e = 0; e < tri_det.GetSize(); ++e) {
    EXPECT_NEAR(tri_det.HostRead()[e], 0.25_r, TestTol());
  }
  EXPECT_EQ(triangle.Refine(2).GetNElements(), 16);
}

TEST(MeshTriangulationTest, SupportsTetrahedraAndValidationFailures) {
  DMatrix<real_t> vertices =
      MakeMatrix(3, 4, {0.0_r, 0.0_r, 0.0_r, 1.0_r, 0.0_r, 0.0_r,
                        0.0_r, 1.0_r, 0.0_r, 0.0_r, 0.0_r, 1.0_r});
  DMatrix<int> elements = MakeIntMatrix(4, 1, {0, 1, 2, 3});
  Triangulation<real_t> mesh(vertices, elements);

  EXPECT_EQ(mesh.GetNDims(), 3);
  EXPECT_EQ(mesh.GetNFaces(), 4);
  EXPECT_EQ(mesh.GetNBoundaryFaces(), 4);
  EXPECT_NEAR(mesh.ComputeElementJacobianDeterminants().HostRead()[0], 1.0_r,
              TestTol());
  EXPECT_NEAR(mesh.ComputeFaceJacobianDeterminants(0).HostRead()[0],
              std::sqrt(3.0_r), TestTol());
  EXPECT_NEAR(mesh.ComputeFaceJacobianDeterminants(1).HostRead()[0], 1.0_r,
              TestTol());

  const real_t inv_sqrt3 = 1.0_r / std::sqrt(3.0_r);
  DMatrix<real_t> n0 = mesh.ComputeOutwardNormals(0);
  EXPECT_NEAR(n0.HostRead()[n0.GetMap()(0, 0)], inv_sqrt3, TestTol());
  EXPECT_NEAR(n0.HostRead()[n0.GetMap()(1, 0)], inv_sqrt3, TestTol());
  EXPECT_NEAR(n0.HostRead()[n0.GetMap()(2, 0)], inv_sqrt3, TestTol());

  Triangulation<real_t> refined = mesh.Refine(1);
  EXPECT_EQ(refined.GetNVertices(), 10);
  EXPECT_EQ(refined.GetNElements(), 8);
  DVector<real_t> refined_det =
      refined.ComputeElementJacobianDeterminants();
  for (int e = 0; e < refined_det.GetSize(); ++e) {
    EXPECT_NEAR(refined_det.HostRead()[e], 0.125_r, TestTol());
  }

  EXPECT_MDECPP_FAILURE((void)Triangulation<real_t>(
      vertices, MakeIntMatrix(4, 1, {0, 0, 2, 3})));
  EXPECT_MDECPP_FAILURE((void)Triangulation<real_t>(
      vertices, MakeIntMatrix(4, 1, {0, 1, 2, 4})));

  DMatrix<real_t> triangle_vertices =
      MakeMatrix(2, 3, {0.0_r, 0.0_r, 1.0_r, 0.0_r, 0.0_r, 1.0_r});
  Triangulation<real_t> triangle(triangle_vertices,
                                 MakeIntMatrix(3, 1, {0, 1, 2}));
  EXPECT_MDECPP_FAILURE((void)triangle.Collocate(MakeMatrix(1, 1, {0.0_r})));
  EXPECT_MDECPP_FAILURE((void)triangle.FindNeighborElement(0, 3));
}

}  // namespace mdecpp
