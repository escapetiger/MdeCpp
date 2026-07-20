// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/visualize/unit_test_visualize.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include "common/common.h"
#include "fem/fem.h"
#include "functional/basis.h"
#include "geometry/orthotope.h"
#include "integrate/orthotope_rule.h"
#include "mesh/mesh.h"
#include "visualize/visualize.h"

namespace mdecpp {
namespace {

real_t TestTol() {
#ifdef MDECPP_USE_DOUBLE
  return 1e-11_r;
#else
  return 1e-5_r;
#endif
}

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
    data[map(i % rows, i / rows)] = value;
    ++i;
  }
  return result;
}

Quadrature<real_t> MakeUnitLineQuadrature(int n_points) {
  Orthotope<real_t> interval = Orthotope<real_t>::Unit(1);
  GaussLegendreRule<real_t> rule(1);
  return rule.Generate(interval, n_points);
}

auto MakeUnitModalLineSpace(int n_elements) {
  UniformGrid<real_t> mesh(MakeVector({0.0_r}),
                           MakeVector({static_cast<real_t>(n_elements)}),
                           MakeIntVector({n_elements}));
  Orthotope<real_t> reference = Orthotope<real_t>::Unit(1);
  Quadrature<real_t> quadrature = MakeUnitLineQuadrature(1);
  LegendreBasis<real_t> basis(1, 0.0_r, 1.0_r);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  L2Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(reference, approximator, quadrature);
  return FiniteElementSpace<UniformGrid<real_t>, decltype(element)>(mesh,
                                                                    element);
}

}  // namespace

TEST(VisualizeDatasetTest, StoresTypedFieldData) {
  Dataset<real_t> dataset("exact");
  dataset.SetData("u", MakeMatrix(2, 2, {1.0_r, 2.0_r, 3.0_r, 4.0_r}));

  EXPECT_EQ(dataset.GetType(), DatasetType::kExact);
  EXPECT_TRUE(dataset.HasField("u"));
  EXPECT_FALSE(dataset.HasField("x"));
  EXPECT_EQ(dataset.GetNFields(), 1);

  const DMatrix<real_t>& u = dataset.GetData("u");
  EXPECT_EQ(u.GetExtent(0), 2);
  EXPECT_EQ(u.GetExtent(1), 2);
}

TEST(VisualizeDatabaseTest, GroupsByComponentVariable) {
  Dataset<real_t> dataset(DatasetType::kNumeric);
  dataset.SetData("u",
                  MakeMatrix(2, 3,
                             {1.0_r, 10.0_r, 2.0_r, 20.0_r, 3.0_r,
                              30.0_r}));
  dataset.SetData("x", MakeMatrix(1, 3, {0.0_r, 0.5_r, 1.0_r}));

  Database<real_t> database;
  database.SetDataset("solution", dataset);
  Database<real_t> grouped = database.GroupBy("u2");

  EXPECT_EQ(grouped.GetNDatasets(), 1);
  const DMatrix<real_t>& u = grouped.GetDataset("solution").GetData("u");
  const real_t* data = u.HostRead();
  const auto& map = u.GetMap();
  EXPECT_NEAR(data[map(0, 0)], 10.0_r, TestTol());
  EXPECT_NEAR(data[map(0, 1)], 20.0_r, TestTol());
  EXPECT_NEAR(data[map(0, 2)], 30.0_r, TestTol());
  EXPECT_TRUE(grouped.GetDataset("solution").HasField("x"));
}

TEST(VisualizerTest, PreparesReferenceAndPhysicalNodes) {
  Visualizer<real_t> visualizer;
  visualizer.SetDensity(2);
  visualizer.AddComponent("u", MakeIntVector({1}));
  visualizer.AddDataset("numeric", DatasetType::kNumeric);
  visualizer.AddDataset("fixed", DatasetType::kFixed);
  visualizer.SetReferenceNodes(Orthotope<real_t>::Unit(1));

  EXPECT_TRUE(visualizer.IsEnabled());
  EXPECT_EQ(visualizer.GetReferenceNodes().GetExtent(0), 1);
  EXPECT_EQ(visualizer.GetReferenceNodes().GetExtent(1), 2);

  UniformGrid<real_t> mesh(MakeVector({0.0_r}), MakeVector({2.0_r}),
                           MakeIntVector({2}));
  visualizer.SetPhysicalNodes(mesh);

  EXPECT_TRUE(visualizer.GetDatabase().GetDataset("numeric").HasField("x"));
  EXPECT_FALSE(visualizer.GetDatabase().GetDataset("fixed").HasField("x"));
  const DMatrix<real_t>& x =
      visualizer.GetDatabase().GetDataset("numeric").GetData("x");
  EXPECT_EQ(x.GetExtent(1), 4);
}

TEST(VisualizerTest, UpdatesDatasetsFromFiniteElementSpace) {
  auto space = MakeUnitModalLineSpace(2);
  Visualizer<real_t> visualizer;
  visualizer.SetDensity(2);
  visualizer.AddComponent("u", MakeIntVector({1}));
  visualizer.SetReferenceNodes(Orthotope<real_t>::Unit(1));

  DMatrix<real_t> coefficients =
      MakeMatrix(space.GetNGlobalDofs(), 1, {1.0_r, 0.0_r, 2.0_r, 0.0_r});
  visualizer.UpdateNumeric("u", space, coefficients);

  auto exact = [](const DMatrix<real_t>& points) {
    DVector<real_t> values(points.GetExtent(1));
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    real_t* out = values.HostWrite();
    for (int p = 0; p < values.GetSize(); ++p) {
      out[p] = x[x_map(0, p)];
    }
    return values;
  };
  visualizer.UpdateExact("u", space, exact);

  const Dataset<real_t>& numeric =
      visualizer.GetDatabase().GetDataset("numeric");
  const Dataset<real_t>& exact_data =
      visualizer.GetDatabase().GetDataset("exact");
  EXPECT_TRUE(numeric.HasField("u"));
  EXPECT_TRUE(exact_data.HasField("u"));
  EXPECT_EQ(numeric.GetData("u").GetExtent(0), 1);
  EXPECT_EQ(numeric.GetData("u").GetExtent(1), 4);
  EXPECT_EQ(exact_data.GetData("u").GetExtent(1), 4);
}

}  // namespace mdecpp
