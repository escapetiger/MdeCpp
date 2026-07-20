// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/fem/unit_test_fem.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include <cmath>

#include "common/common.h"
#include "fem/fem.h"
#include "functional/basis.h"
#include "geometry/orthotope.h"
#include "integrate/orthotope_rule.h"
#include "mesh/mesh.h"

namespace mdecpp {

namespace {

real_t TestTol() {
#ifdef MDECPP_USE_DOUBLE
  return 1e-11_r;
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

DTensor<real_t, 3> MakeTensor3(int extent0, int extent1, int extent2,
                               std::initializer_list<real_t> values) {
  DTensor<real_t, 3> result(extent0, extent1, extent2);
  EXPECT_EQ(static_cast<int>(values.size()), extent0 * extent1 * extent2);
  real_t* data = result.HostWrite();
  const auto& map = result.GetMap();
  int i = 0;
  for (real_t value : values) {
    const int d0 = i % extent0;
    const int d1 = (i / extent0) % extent1;
    const int d2 = i / (extent0 * extent1);
    data[map(d0, d1, d2)] = value;
    ++i;
  }
  return result;
}

Quadrature<real_t> MakeLineQuadrature(int n_points) {
  Orthotope<real_t> interval(MakeVector({-1.0_r, 1.0_r}));
  GaussLegendreRule<real_t> rule(1);
  return rule.Generate(interval, n_points);
}

Quadrature<real_t> MakeLinePointQuadrature(real_t point, real_t weight) {
  Quadrature<real_t> quadrature;
  quadrature.nodes.SetShape(DShape<2>(1, 1));
  quadrature.weights.SetShape(DShape<1>(1));
  quadrature.nodes.HostWrite()[quadrature.nodes.GetMap()(0, 0)] = point;
  quadrature.weights.HostWrite()[0] = weight;
  return quadrature;
}

Quadrature<real_t> MakeUnitLineQuadrature(int n_points) {
  Orthotope<real_t> interval = Orthotope<real_t>::Unit(1);
  GaussLegendreRule<real_t> rule(1);
  return rule.Generate(interval, n_points);
}

DVector<int> MakeIntVector(std::initializer_list<int> values) {
  DVector<int> result(static_cast<int>(values.size()));
  int* data = result.HostWrite();
  int i = 0;
  for (int value : values) data[i++] = value;
  return result;
}

auto MakeDiscontinuousLineSpace(int n_elements) {
  UniformGrid<real_t> mesh(MakeVector({0.0_r}),
                           MakeVector({static_cast<real_t>(n_elements)}),
                           MakeIntVector({n_elements}));
  Orthotope<real_t> reference = Orthotope<real_t>::Unit(1);
  Quadrature<real_t> quadrature = MakeUnitLineQuadrature(1);
  LegendreBasis<real_t> basis(1, -0.5_r, 0.5_r);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  L2Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(reference, approximator, quadrature);
  return FiniteElementSpace<UniformGrid<real_t>, decltype(element)>(mesh,
                                                                    element);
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

auto MakeReferenceH1LineSpace() {
  UniformGrid<real_t> mesh(MakeVector({0.0_r}), MakeVector({1.0_r}),
                           MakeIntVector({1}));
  Orthotope<real_t> reference(MakeVector({-1.0_r, 1.0_r}));
  Quadrature<real_t> quadrature = MakeLineQuadrature(2);
  LegendreBasis<real_t> basis(1);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  H1Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(reference, approximator, quadrature);
  return FiniteElementSpace<UniformGrid<real_t>, decltype(element)>(mesh,
                                                                    element);
}

auto MakeBrokenH1LineSpace() {
  UniformGrid<real_t> mesh(MakeVector({0.0_r}), MakeVector({2.0_r}),
                           MakeIntVector({2}));
  Orthotope<real_t> reference(MakeVector({-1.0_r, 1.0_r}));
  Quadrature<real_t> volume = MakeLineQuadrature(2);
  Quadrature<real_t> fluxes[2] = {
      MakeLinePointQuadrature(-1.0_r, 1.0_r),
      MakeLinePointQuadrature(1.0_r, 1.0_r)};
  LegendreBasis<real_t> basis(1);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  BH1Element<Orthotope<real_t>,
             ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(reference, approximator, volume, fluxes, 2);
  return FiniteElementSpace<UniformGrid<real_t>, decltype(element)>(mesh,
                                                                    element);
}

auto MakeSemiLagrangianLineSpace(int n_elements) {
  UniformGrid<real_t> mesh(MakeVector({0.0_r}),
                           MakeVector({static_cast<real_t>(n_elements)}),
                           MakeIntVector({n_elements}));
  auto element = MakeModalBH1SLOrthotopeElement<real_t>(1, 0);
  return FiniteElementSpace<UniformGrid<real_t>, decltype(element)>(mesh,
                                                                    element);
}

}  // namespace

TEST(FemAssemblyTest, CreatesSparseBlockMatrixFromRepeatedLocalMatrix) {
  auto space = MakeDiscontinuousLineSpace(2);
  FiniteElementAssembly<decltype(space)> assembly(space);
  SpDMatrix<real_t> matrix =
      assembly.CreateMatrix(MakeMatrix(2, 2, {2.0_r, 1.0_r, 1.0_r, 3.0_r}));

  EXPECT_EQ(matrix.GetExtent(0), 4);
  EXPECT_EQ(matrix.GetExtent(1), 4);
  EXPECT_EQ(matrix.GetNNZ(), 8);
  EXPECT_NEAR(matrix.At(0, 0), 2.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 0), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(0, 1), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 1), 3.0_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 2), 2.0_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 3), 3.0_r, TestTol());
  EXPECT_NEAR(matrix.At(0, 2), 0.0_r, TestTol());

  SpDMatrix<real_t> zeros = assembly.CreateZeros();
  EXPECT_EQ(zeros.GetExtent(0), 4);
  EXPECT_EQ(zeros.GetExtent(1), 4);
  EXPECT_EQ(zeros.GetNNZ(), 0);
}

TEST(FemAssemblyTest, CreatesSparseMatrixFromElementWiseBlocks) {
  auto space = MakeDiscontinuousLineSpace(2);
  FiniteElementAssembly<decltype(space)> assembly(space);
  DTensor<real_t, 3> local =
      MakeTensor3(2, 2, 2,
                  {1.0_r, 2.0_r, 3.0_r, 4.0_r, 5.0_r, 6.0_r, 7.0_r,
                   8.0_r});
  SpDMatrix<real_t> matrix = assembly.CreateMatrix(local);

  EXPECT_EQ(matrix.GetNNZ(), 8);
  EXPECT_NEAR(matrix.At(0, 0), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 0), 2.0_r, TestTol());
  EXPECT_NEAR(matrix.At(0, 1), 3.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 1), 4.0_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 2), 5.0_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 3), 8.0_r, TestTol());

  SpDMatrix<real_t> subset = assembly.CreateMatrix(
      MakeMatrix(2, 2, {2.0_r, 1.0_r, 1.0_r, 3.0_r}), MakeIntVector({1}),
      MakeIntVector({0}), MakeIntVector({1}), MakeIntVector({0}));
  EXPECT_EQ(subset.GetNNZ(), 1);
  EXPECT_NEAR(subset.At(3, 0), 1.0_r, TestTol());
}

TEST(FemAssemblyTest, CreatesSparseVectorsAndBatches) {
  auto space = MakeDiscontinuousLineSpace(2);
  FiniteElementAssembly<decltype(space)> assembly(space);

  SpDMatrix<real_t> repeated =
      assembly.CreateVector(MakeMatrix(2, 1, {5.0_r, 7.0_r}));
  EXPECT_EQ(repeated.GetExtent(0), 4);
  EXPECT_EQ(repeated.GetExtent(1), 1);
  EXPECT_NEAR(repeated.At(0, 0), 5.0_r, TestTol());
  EXPECT_NEAR(repeated.At(1, 0), 7.0_r, TestTol());
  EXPECT_NEAR(repeated.At(2, 0), 5.0_r, TestTol());
  EXPECT_NEAR(repeated.At(3, 0), 7.0_r, TestTol());

  SpDMatrix<real_t> per_element =
      assembly.CreateVector(MakeMatrix(2, 2, {1.0_r, 2.0_r, 3.0_r, 4.0_r}));
  EXPECT_NEAR(per_element.At(0, 0), 1.0_r, TestTol());
  EXPECT_NEAR(per_element.At(1, 0), 2.0_r, TestTol());
  EXPECT_NEAR(per_element.At(2, 0), 3.0_r, TestTol());
  EXPECT_NEAR(per_element.At(3, 0), 4.0_r, TestTol());

  SpDMatrix<real_t> batch = assembly.CreateVectorBatch(
      MakeMatrix(2, 2, {1.0_r, 2.0_r, 10.0_r, 20.0_r}));
  EXPECT_EQ(batch.GetExtent(1), 2);
  EXPECT_NEAR(batch.At(2, 0), 1.0_r, TestTol());
  EXPECT_NEAR(batch.At(3, 0), 2.0_r, TestTol());
  EXPECT_NEAR(batch.At(2, 1), 10.0_r, TestTol());
  EXPECT_NEAR(batch.At(3, 1), 20.0_r, TestTol());

  SpDMatrix<real_t> element_batch = assembly.CreateVectorBatch(
      MakeTensor3(2, 2, 2,
                  {1.0_r, 2.0_r, 3.0_r, 4.0_r, 10.0_r, 20.0_r, 30.0_r,
                   40.0_r}));
  EXPECT_NEAR(element_batch.At(0, 0), 1.0_r, TestTol());
  EXPECT_NEAR(element_batch.At(2, 0), 3.0_r, TestTol());
  EXPECT_NEAR(element_batch.At(1, 1), 20.0_r, TestTol());
  EXPECT_NEAR(element_batch.At(3, 1), 40.0_r, TestTol());
}

TEST(FemAssemblyTest, ValidationFailures) {
  auto space = MakeDiscontinuousLineSpace(2);
  FiniteElementAssembly<decltype(space)> assembly(space);
  EXPECT_MDECPP_FAILURE(
      (void)assembly.CreateMatrix(MakeMatrix(1, 1, {1.0_r})));
  EXPECT_MDECPP_FAILURE((void)assembly.CreateMatrix(
      MakeMatrix(2, 2, {1.0_r, 0.0_r, 0.0_r, 1.0_r}), MakeIntVector({2})));
  EXPECT_MDECPP_FAILURE((void)assembly.CreateVector(
      MakeMatrix(2, 3, {1.0_r, 2.0_r, 3.0_r, 4.0_r, 5.0_r, 6.0_r})));
}

TEST(FemAssemblyTest, ComputesReferenceMassSourceAndMultiplier) {
  auto space = MakeUnitModalLineSpace(2);
  FiniteElementAssembly<decltype(space)> assembly(space);

  DMatrix<real_t> mass = assembly.CalcReferenceMassMatrix();
  EXPECT_NEAR(mass.HostRead()[mass.GetMap()(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass.GetMap()(1, 0)], -2.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass.GetMap()(0, 1)], -2.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass.GetMap()(1, 1)], 4.0_r, TestTol());

  FiniteElementSourceAssembly<decltype(space)> source(space);
  SpDMatrix<real_t> vector =
      source.AssembleVector(MakeMatrix(1, 2, {2.0_r, 3.0_r}));
  EXPECT_NEAR(vector.At(0, 0), 2.0_r, TestTol());
  EXPECT_NEAR(vector.At(1, 0), -4.0_r, TestTol());
  EXPECT_NEAR(vector.At(2, 0), 3.0_r, TestTol());
  EXPECT_NEAR(vector.At(3, 0), -6.0_r, TestTol());

  auto physical_x = [](const DMatrix<real_t>& points) {
    DVector<real_t> values(points.GetExtent(1));
    real_t* out = values.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      out[p] = x[x_map(0, p)];
    }
    return values;
  };
  SpDMatrix<real_t> function_vector = source.AssembleVector(physical_x);
  EXPECT_NEAR(function_vector.At(0, 0), 0.5_r, TestTol());
  EXPECT_NEAR(function_vector.At(1, 0), -1.0_r, TestTol());
  EXPECT_NEAR(function_vector.At(2, 0), 1.5_r, TestTol());
  EXPECT_NEAR(function_vector.At(3, 0), -3.0_r, TestTol());

  SpDMatrix<real_t> selected_vector =
      source.AssembleVector(physical_x, MakeIntVector({1}));
  EXPECT_NEAR(selected_vector.At(0, 0), 0.0_r, TestTol());
  EXPECT_NEAR(selected_vector.At(2, 0), 1.5_r, TestTol());
  EXPECT_NEAR(selected_vector.At(3, 0), -3.0_r, TestTol());

  auto affine_with_args = [](const DMatrix<real_t>& points, real_t slope,
                             real_t shift) {
    DVector<real_t> values(points.GetExtent(1));
    real_t* out = values.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      out[p] = slope * x[x_map(0, p)] + shift;
    }
    return values;
  };
  SpDMatrix<real_t> function_vector_with_args =
      source.AssembleVectorWithArgs(affine_with_args, 2.0_r, 1.0_r);
  EXPECT_NEAR(function_vector_with_args.At(0, 0), 2.0_r, TestTol());
  EXPECT_NEAR(function_vector_with_args.At(2, 0), 4.0_r, TestTol());

  FiniteElementMultiplierAssembly<decltype(space)> multiplier(space);
  SpDMatrix<real_t> matrix =
      multiplier.AssembleMatrix(MakeVector({2.0_r, 3.0_r}));
  EXPECT_NEAR(matrix.At(0, 0), 2.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 1), 8.0_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 2), 3.0_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 3), 12.0_r, TestTol());

  SpDMatrix<real_t> pointwise =
      multiplier.AssembleMatrix(MakeMatrix(1, 2, {0.5_r, 1.5_r}));
  EXPECT_NEAR(pointwise.At(0, 0), 0.5_r, TestTol());
  EXPECT_NEAR(pointwise.At(1, 1), 2.0_r, TestTol());
  EXPECT_NEAR(pointwise.At(2, 2), 1.5_r, TestTol());
  EXPECT_NEAR(pointwise.At(3, 3), 6.0_r, TestTol());

  SpDMatrix<real_t> function_matrix = multiplier.AssembleMatrix(physical_x);
  EXPECT_NEAR(function_matrix.At(0, 0), 0.5_r, TestTol());
  EXPECT_NEAR(function_matrix.At(1, 1), 2.0_r, TestTol());
  EXPECT_NEAR(function_matrix.At(2, 2), 1.5_r, TestTol());
  EXPECT_NEAR(function_matrix.At(3, 3), 6.0_r, TestTol());

  SpDMatrix<real_t> selected_matrix =
      multiplier.AssembleMatrix(physical_x, MakeIntVector({1}));
  EXPECT_NEAR(selected_matrix.At(0, 0), 0.0_r, TestTol());
  EXPECT_NEAR(selected_matrix.At(2, 2), 1.5_r, TestTol());
  EXPECT_NEAR(selected_matrix.At(3, 3), 6.0_r, TestTol());

  SpDMatrix<real_t> function_matrix_with_args =
      multiplier.AssembleMatrixWithArgs(affine_with_args, 2.0_r, 1.0_r);
  EXPECT_NEAR(function_matrix_with_args.At(0, 0), 2.0_r, TestTol());
  EXPECT_NEAR(function_matrix_with_args.At(1, 1), 8.0_r, TestTol());
  EXPECT_NEAR(function_matrix_with_args.At(2, 2), 4.0_r, TestTol());
  EXPECT_NEAR(function_matrix_with_args.At(3, 3), 16.0_r, TestTol());
}

TEST(FemAssemblyTest, ComputesReferenceEllipticStiffness) {
  auto space = MakeReferenceH1LineSpace();
  FiniteElementEllipticAssembly<decltype(space)> elliptic(space);

  DMatrix<real_t> stiffness = elliptic.CalcReferenceStiffnessMatrix(0);
  EXPECT_NEAR(stiffness.HostRead()[stiffness.GetMap()(0, 0)], 0.0_r,
              TestTol());
  EXPECT_NEAR(stiffness.HostRead()[stiffness.GetMap()(1, 0)], 0.0_r,
              TestTol());
  EXPECT_NEAR(stiffness.HostRead()[stiffness.GetMap()(0, 1)], 0.0_r,
              TestTol());
  EXPECT_NEAR(stiffness.HostRead()[stiffness.GetMap()(1, 1)], 2.0_r,
              TestTol());

  SpDMatrix<real_t> matrix = elliptic.AssembleMatrix();
  EXPECT_NEAR(matrix.At(0, 0), 0.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 1), 2.0_r, TestTol());
  EXPECT_MDECPP_FAILURE((void)elliptic.AssembleMatrix(1));
}

TEST(FemAssemblyTest, EllipticForceCompletionAddsMeanConstraint) {
  auto space = MakeUnitModalLineSpace(2);
  FiniteElementEllipticAssembly<decltype(space)> elliptic(space);

  DVector<real_t> constraint = elliptic.CalcCompletionConstraint();
  EXPECT_NEAR(constraint.HostRead()[0], 1.0_r, TestTol());
  EXPECT_NEAR(constraint.HostRead()[1], -2.0_r, TestTol());
  EXPECT_NEAR(constraint.HostRead()[2], 1.0_r, TestTol());
  EXPECT_NEAR(constraint.HostRead()[3], -2.0_r, TestTol());

  auto [matrix, rhs] =
      elliptic.ForceCompletion(elliptic.CreateZeros(),
                               elliptic.CreateZeros(1));
  EXPECT_EQ(matrix.GetExtent(0), 5);
  EXPECT_EQ(matrix.GetExtent(1), 5);
  EXPECT_EQ(rhs.GetExtent(0), 5);
  EXPECT_EQ(rhs.GetExtent(1), 1);
  EXPECT_NEAR(matrix.At(0, 4), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(4, 0), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 4), -2.0_r, TestTol());
  EXPECT_NEAR(matrix.At(4, 1), -2.0_r, TestTol());
  EXPECT_NEAR(matrix.At(4, 4), 0.0_r, TestTol());
  EXPECT_NEAR(rhs.At(4, 0), 0.0_r, TestTol());
}

TEST(FemAssemblyTest, AdjointAssemblyBuildsPenaltyBlocks) {
  auto space = MakeBrokenH1LineSpace();
  FiniteElementAdjointAssembly<decltype(space)> adjoint(space);

  auto block = adjoint.AssembleMatrix(MakeMatrix(1, 1, {1.0_r}));
  const auto& g12 = block.Component(0, 1, 0);
  const auto& g21 = block.Component(1, 0, 0);
  const auto& g11 = block.Component(0, 0, 0);

  EXPECT_EQ(block.GetNDims(), 1);
  EXPECT_NEAR(g12.At(0, 0), -0.5_r, TestTol());
  EXPECT_NEAR(g12.At(0, 1), 1.5_r, TestTol());
  EXPECT_NEAR(g12.At(1, 0), -0.5_r, TestTol());
  EXPECT_NEAR(g12.At(0, 2), 0.5_r, TestTol());
  EXPECT_NEAR(g12.At(0, 3), -0.5_r, TestTol());
  EXPECT_NEAR(g12.At(2, 0), -0.5_r, TestTol());
  EXPECT_NEAR(g12.At(3, 0), 0.5_r, TestTol());

  EXPECT_NEAR(g21.At(0, 0), 0.5_r, TestTol());
  EXPECT_NEAR(g21.At(1, 0), -1.5_r, TestTol());
  EXPECT_NEAR(g21.At(2, 3), 0.5_r, TestTol());
  EXPECT_NEAR(g11.At(0, 0), -1.5_r, TestTol());
  EXPECT_NEAR(g11.At(0, 2), 1.0_r, TestTol());
  EXPECT_NEAR(g11.At(2, 2), -1.5_r, TestTol());
}

TEST(FemAssemblyTest, AdjointBoundaryVectorAndEllipticMatrix) {
  auto space = MakeBrokenH1LineSpace();
  FiniteElementAdjointAssembly<decltype(space)> adjoint(space);
  auto one = [](const DMatrix<real_t>& points) {
    DVector<real_t> values(points.GetExtent(1));
    values = 1.0_r;
    return values;
  };

  auto vector = adjoint.AssembleVector(MakeMatrix(1, 1, {1.0_r}), one);
  const auto& g21 = vector.Component(1, 0, 0);
  const auto& g11 = vector.Component(0, 0, 0);
  EXPECT_NEAR(g21.At(0, 0), -1.0_r, TestTol());
  EXPECT_NEAR(g21.At(1, 0), 1.0_r, TestTol());
  EXPECT_NEAR(g21.At(2, 0), 1.0_r, TestTol());
  EXPECT_NEAR(g21.At(3, 0), 1.0_r, TestTol());
  EXPECT_NEAR(g11.At(0, 0), 0.5_r, TestTol());
  EXPECT_NEAR(g11.At(1, 0), -0.5_r, TestTol());
  EXPECT_NEAR(g11.At(2, 0), 0.5_r, TestTol());
  EXPECT_NEAR(g11.At(3, 0), 0.5_r, TestTol());

  FiniteElementEllipticAssembly<decltype(space)> elliptic(space);
  SpDMatrix<real_t> matrix =
      elliptic.AssembleMatrix(MakeMatrix(1, 1, {1.0_r}));
  EXPECT_NEAR(matrix.At(0, 0), -1.5_r, TestTol());
  EXPECT_NEAR(matrix.At(0, 1), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 2), -1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 2), -1.5_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 1), 2.0_r, TestTol());
}

TEST(FemAssemblyTest, AdjointAssemblyAcceptsElementWiseFields) {
  auto space = MakeBrokenH1LineSpace();
  FiniteElementAdjointAssembly<decltype(space)> adjoint(space);
  DTensor<real_t, 3> field = MakeTensor3(1, 1, 2, {2.0_r, 3.0_r});

  auto block = adjoint.AssembleMatrix(field);
  const auto& g12 = block.Component(0, 1, 0);
  const auto& g21 = block.Component(1, 0, 0);
  EXPECT_NEAR(g12.At(0, 0), -0.5_r, TestTol());
  EXPECT_NEAR(g12.At(2, 3), 1.5_r, TestTol());
  EXPECT_NEAR(g21.At(0, 0), 1.0_r, TestTol());
  EXPECT_NEAR(g21.At(1, 0), -3.0_r, TestTol());
  EXPECT_NEAR(g21.At(2, 3), 1.5_r, TestTol());

  auto one = [](const DMatrix<real_t>& points) {
    DVector<real_t> values(points.GetExtent(1));
    values = 1.0_r;
    return values;
  };
  auto vector = adjoint.AssembleVector(field, one);
  const auto& v21 = vector.Component(1, 0, 0);
  const auto& v11 = vector.Component(0, 0, 0);
  EXPECT_NEAR(v21.At(0, 0), -2.0_r, TestTol());
  EXPECT_NEAR(v21.At(1, 0), 2.0_r, TestTol());
  EXPECT_NEAR(v21.At(2, 0), 3.0_r, TestTol());
  EXPECT_NEAR(v21.At(3, 0), 3.0_r, TestTol());
  EXPECT_NEAR(v11.At(0, 0), 1.0_r, TestTol());
  EXPECT_NEAR(v11.At(1, 0), -1.0_r, TestTol());
  EXPECT_NEAR(v11.At(2, 0), 1.5_r, TestTol());
  EXPECT_NEAR(v11.At(3, 0), 1.5_r, TestTol());
}

TEST(FemAssemblyTest, AdjointAssemblyAcceptsPointwiseScalarFields) {
  auto space = MakeBrokenH1LineSpace();
  FiniteElementAdjointAssembly<decltype(space)> adjoint(space);
  auto two = [](const DMatrix<real_t>& points) {
    DVector<real_t> values(points.GetExtent(1));
    values = 2.0_r;
    return values;
  };
  auto one = [](const DMatrix<real_t>& points) {
    DVector<real_t> values(points.GetExtent(1));
    values = 1.0_r;
    return values;
  };

  auto pointwise = adjoint.AssembleMatrix(two);
  EXPECT_NEAR(pointwise.Component(0, 1, 0).At(0, 1), 3.0_r, TestTol());
  EXPECT_NEAR(pointwise.Component(1, 0, 0).At(1, 0), -3.0_r, TestTol());
  EXPECT_NEAR(pointwise.Component(0, 0, 0).At(2, 2), -3.0_r, TestTol());

  auto constant_vector =
      adjoint.AssembleVector(MakeMatrix(1, 1, {2.0_r}), one);
  auto pointwise_vector = adjoint.AssembleVector(two, one);
  EXPECT_NEAR(pointwise_vector.Component(1, 0, 0).At(0, 0),
              constant_vector.Component(1, 0, 0).At(0, 0), TestTol());
  EXPECT_NEAR(pointwise_vector.Component(0, 0, 0).At(3, 0),
              constant_vector.Component(0, 0, 0).At(3, 0), TestTol());
}

TEST(FemAssemblyTest, SemiLagrangianElementClipsVolumePieces) {
  auto element = MakeModalBH1SLOrthotopeElement<real_t>(1, 0);
  auto pieces =
      element.CalcVolumePieces(MakeVector({1.0_r}), 0.5_r,
                               MakeVector({1.0_r}));

  EXPECT_EQ(pieces.GetNPieces(), 2);
  EXPECT_NEAR(pieces.centers.HostRead()[pieces.centers.GetMap()(0, 0)],
              -0.25_r, TestTol());
  EXPECT_NEAR(pieces.centers.HostRead()[pieces.centers.GetMap()(0, 1)],
              0.25_r, TestTol());
  EXPECT_NEAR(pieces.widths.HostRead()[pieces.widths.GetMap()(0, 0)],
              0.5_r, TestTol());
  EXPECT_EQ(pieces.index_shifts.HostRead()[pieces.index_shifts.GetMap()(0, 0)],
            -1);
  EXPECT_EQ(pieces.index_shifts.HostRead()[pieces.index_shifts.GetMap()(0, 1)],
            0);
  ASSERT_EQ(pieces.eulerian.size(), 2);
  ASSERT_EQ(pieces.upstream.size(), 2);
  EXPECT_TRUE(pieces.eulerian[0].HasPartials());
  EXPECT_FALSE(pieces.upstream[0].HasPartials());
}

TEST(FemAssemblyTest, SemiLagrangianElementClipsFluxPieces) {
  auto element = MakeModalBH1SLOrthotopeElement<real_t>(1, 1);
  auto left = element.CalcFluxPieces(0, MakeVector({1.0_r}), 0.5_r,
                                    MakeVector({1.0_r}));
  auto right = element.CalcFluxPieces(1, MakeVector({1.0_r}), 0.5_r,
                                     MakeVector({1.0_r}));

  EXPECT_EQ(left.GetNPieces(), 1);
  EXPECT_EQ(right.GetNPieces(), 1);
  EXPECT_NEAR(left.centers.HostRead()[left.centers.GetMap()(0, 0)],
              -0.5_r, TestTol());
  EXPECT_NEAR(right.centers.HostRead()[right.centers.GetMap()(0, 0)],
              0.5_r, TestTol());
  EXPECT_NEAR(left.widths.HostRead()[left.widths.GetMap()(0, 0)], 0.0_r,
              TestTol());
  EXPECT_EQ(left.index_shifts.HostRead()[left.index_shifts.GetMap()(0, 0)],
            -1);
  EXPECT_EQ(right.index_shifts.HostRead()[right.index_shifts.GetMap()(0, 0)],
            0);
  EXPECT_EQ(left.eulerian_inflow[0].GetNPoints(), 1);
  EXPECT_EQ(left.eulerian_outflow[0].GetNPoints(), 1);
  EXPECT_EQ(left.upstream_inflow[0].GetNPoints(), 1);
  EXPECT_EQ(left.upstream_outflow[0].GetNPoints(), 1);

  element.ClipFlux(MakeVector({1.0_r}), 0.5_r, MakeVector({1.0_r}));
  DVector<int> counts = element.GetNFluxPieces();
  EXPECT_EQ(counts.GetSize(), 2);
  EXPECT_EQ(counts.HostRead()[0], 1);
  EXPECT_EQ(counts.HostRead()[1], 1);
}

TEST(FemAssemblyTest, SemiLagrangianAssemblyBuildsPeriodicMatrix) {
  auto space = MakeSemiLagrangianLineSpace(4);
  FiniteElementSemiLagrangianAssembly<decltype(space)> assembly(
      space, MeshBoundaryCondition::kPeriodic);

  SpDMatrix<real_t> matrix =
      assembly.AssembleMatrix(MakeVector({1.0_r}), 0.5_r, 0.0_r);
  EXPECT_NEAR(matrix.At(0, 0), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(0, 3), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 0), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 1), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 1), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 2), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 2), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 3), 0.5_r, TestTol());
}

TEST(FemAssemblyTest, SemiLagrangianAssemblyBuildsDirichletTerms) {
  auto space = MakeSemiLagrangianLineSpace(4);
  FiniteElementSemiLagrangianAssembly<decltype(space)> assembly(
      space, MeshBoundaryCondition::kDirichlet);

  SpDMatrix<real_t> matrix =
      assembly.AssembleMatrix(MakeVector({1.0_r}), 0.5_r, 0.0_r);
  EXPECT_NEAR(matrix.At(0, 0), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(0, 3), 0.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 0), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 1), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 2), 0.5_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 3), 0.5_r, TestTol());

  auto boundary = [](const DMatrix<real_t>& points,
                     const DVector<real_t>& times) {
    DVector<real_t> values(points.GetExtent(1));
    real_t* out = values.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    const real_t* t = times.HostRead();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      out[p] = 2.0_r + x[x_map(0, p)] + t[p];
    }
    return values;
  };
  SpDMatrix<real_t> vector =
      assembly.AssembleVector(MakeVector({1.0_r}), 0.5_r, 0.0_r, boundary);
  EXPECT_NEAR(vector.At(0, 0), 1.125_r, TestTol());
  EXPECT_NEAR(vector.At(1, 0), 0.0_r, TestTol());
  EXPECT_NEAR(vector.At(3, 0), 0.0_r, TestTol());

  auto boundary_out = [](const DMatrix<real_t>& points,
                         const DVector<real_t>& times,
                         DVector<real_t>& values) {
    values.SetShape(DShape<1>(points.GetExtent(1)));
    real_t* out = values.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    const real_t* t = times.HostRead();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      out[p] = 2.0_r + x[x_map(0, p)] + t[p];
    }
  };
  SpDMatrix<real_t> vector_out =
      assembly.AssembleVector(MakeVector({1.0_r}), 0.5_r, 0.0_r,
                              boundary_out);
  EXPECT_NEAR(vector_out.At(0, 0), vector.At(0, 0), TestTol());
  EXPECT_NEAR(vector_out.At(1, 0), vector.At(1, 0), TestTol());

  auto scaled_boundary = [](const DMatrix<real_t>& points,
                            const DVector<real_t>& times, real_t scale) {
    DVector<real_t> values(points.GetExtent(1));
    real_t* out = values.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    const real_t* t = times.HostRead();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      out[p] = scale * (2.0_r + x[x_map(0, p)] + t[p]);
    }
    return values;
  };
  SpDMatrix<real_t> vector_with_args = assembly.AssembleVectorWithArgs(
      MakeVector({1.0_r}), 0.5_r, 0.0_r, scaled_boundary, 2.0_r);
  EXPECT_NEAR(vector_with_args.At(0, 0), 2.0_r * vector.At(0, 0),
              TestTol());
}

TEST(FemAssemblyTest, TraceAssemblyUsesBoundaryFluxData) {
  auto space = MakeBrokenH1LineSpace();
  FiniteElementTraceAssembly<decltype(space)> trace(space);

  DMatrix<real_t> left_mass = trace.CalcReferenceFluxMassMatrix(0);
  EXPECT_NEAR(left_mass.HostRead()[left_mass.GetMap()(0, 0)], 1.0_r,
              TestTol());
  EXPECT_NEAR(left_mass.HostRead()[left_mass.GetMap()(1, 0)], -1.0_r,
              TestTol());
  EXPECT_NEAR(left_mass.HostRead()[left_mass.GetMap()(1, 1)], 1.0_r,
              TestTol());

  SpDMatrix<real_t> matrix = trace.AssembleBoundaryMatrix(0);
  EXPECT_NEAR(matrix.At(0, 0), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 0), -1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(0, 1), -1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 2), 0.0_r, TestTol());

  SpDMatrix<real_t> vector =
      trace.AssembleBoundaryVector(0, MakeMatrix(1, 1, {2.0_r}));
  EXPECT_NEAR(vector.At(0, 0), 2.0_r, TestTol());
  EXPECT_NEAR(vector.At(1, 0), -2.0_r, TestTol());
  EXPECT_NEAR(vector.At(2, 0), 0.0_r, TestTol());

  trace.SetBoundaryCondition(MeshBoundaryCondition::kPeriodic);
  EXPECT_EQ(trace.AssembleBoundaryMatrix(0).GetNNZ(), 0);
}

TEST(FemAssemblyTest, TraceAssemblyBuildsBoundaryVectorBatches) {
  auto space = MakeBrokenH1LineSpace();
  FiniteElementTraceAssembly<decltype(space)> trace(space);

  SpDMatrix<real_t> repeated =
      trace.AssembleBoundaryVectorBatch(0, MakeMatrix(1, 2, {2.0_r, 3.0_r}));
  EXPECT_EQ(repeated.GetExtent(0), 4);
  EXPECT_EQ(repeated.GetExtent(1), 2);
  EXPECT_NEAR(repeated.At(0, 0), 2.0_r, TestTol());
  EXPECT_NEAR(repeated.At(1, 0), -2.0_r, TestTol());
  EXPECT_NEAR(repeated.At(0, 1), 3.0_r, TestTol());
  EXPECT_NEAR(repeated.At(1, 1), -3.0_r, TestTol());
  EXPECT_NEAR(repeated.At(2, 0), 0.0_r, TestTol());

  SpDMatrix<real_t> per_element =
      trace.AssembleBoundaryVectorBatch(1,
                                        MakeTensor3(1, 1, 2,
                                                    {4.0_r, 5.0_r}));
  EXPECT_EQ(per_element.GetExtent(1), 2);
  EXPECT_NEAR(per_element.At(2, 0), 4.0_r, TestTol());
  EXPECT_NEAR(per_element.At(3, 0), 4.0_r, TestTol());
  EXPECT_NEAR(per_element.At(2, 1), 5.0_r, TestTol());
  EXPECT_NEAR(per_element.At(3, 1), 5.0_r, TestTol());

  auto all_faces = trace.AssembleVectorBatch(
      2, [](const DMatrix<real_t>& points) {
        DMatrix<real_t> values(points.GetExtent(1), 2);
        real_t* data = values.HostWrite();
        const auto& map = values.GetMap();
        for (int p = 0; p < points.GetExtent(1); ++p) {
          data[map(p, 0)] = 2.0_r;
          data[map(p, 1)] = 3.0_r;
        }
        return values;
      });
  ASSERT_EQ(all_faces.size(), 1);
  EXPECT_NEAR(all_faces[0].At(0, 0), -2.0_r, TestTol());
  EXPECT_NEAR(all_faces[0].At(1, 0), 2.0_r, TestTol());
  EXPECT_NEAR(all_faces[0].At(2, 0), 2.0_r, TestTol());
  EXPECT_NEAR(all_faces[0].At(3, 0), 2.0_r, TestTol());
  EXPECT_NEAR(all_faces[0].At(0, 1), -3.0_r, TestTol());
  EXPECT_NEAR(all_faces[0].At(1, 1), 3.0_r, TestTol());
  EXPECT_NEAR(all_faces[0].At(2, 1), 3.0_r, TestTol());
  EXPECT_NEAR(all_faces[0].At(3, 1), 3.0_r, TestTol());

  auto all_faces_with_args = trace.AssembleVectorBatchWithArgs(
      2, [](const DMatrix<real_t>& points, real_t first, real_t second) {
        DMatrix<real_t> values(points.GetExtent(1), 2);
        real_t* data = values.HostWrite();
        const auto& map = values.GetMap();
        for (int p = 0; p < points.GetExtent(1); ++p) {
          data[map(p, 0)] = first;
          data[map(p, 1)] = second;
        }
        return values;
      },
      2.0_r, 3.0_r);
  ASSERT_EQ(all_faces_with_args.size(), 1);
  EXPECT_NEAR(all_faces_with_args[0].At(0, 0), all_faces[0].At(0, 0),
              TestTol());
  EXPECT_NEAR(all_faces_with_args[0].At(3, 1), all_faces[0].At(3, 1),
              TestTol());

  trace.SetBoundaryCondition(MeshBoundaryCondition::kPeriodic);
  SpDMatrix<real_t> periodic =
      trace.AssembleBoundaryVectorBatch(0, MakeMatrix(1, 2, {1.0_r, 1.0_r}));
  EXPECT_EQ(periodic.GetExtent(1), 2);
  EXPECT_EQ(periodic.GetNNZ(), 0);
  auto periodic_all = trace.AssembleVectorBatch(
      2, [](const DMatrix<real_t>& points) {
        DMatrix<real_t> values(points.GetExtent(1), 2);
        values = 1.0_r;
        return values;
      });
  ASSERT_EQ(periodic_all.size(), 1);
  EXPECT_EQ(periodic_all[0].GetExtent(1), 2);
  EXPECT_EQ(periodic_all[0].GetNNZ(), 0);
}

TEST(FemAssemblyTest, UpwindAssemblyBuildsConstantAdvectionMatrix) {
  auto space = MakeBrokenH1LineSpace();
  FiniteElementUpwindAssembly<decltype(space)> upwind(space);
  auto one = [](const DMatrix<real_t>& points) {
    DVector<real_t> values(points.GetExtent(1));
    values = 1.0_r;
    return values;
  };

  SpDMatrix<real_t> matrix =
      upwind.AssembleMatrix(MakeMatrix(1, 1, {1.0_r}));
  EXPECT_NEAR(matrix.At(0, 0), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(0, 1), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 0), -1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(1, 1), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 0), -1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 1), -1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 0), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 1), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(2, 2), 1.0_r, TestTol());
  EXPECT_NEAR(matrix.At(3, 2), -1.0_r, TestTol());

  SpDMatrix<real_t> vector =
      upwind.AssembleVector(MakeMatrix(1, 1, {1.0_r}), one);
  EXPECT_NEAR(vector.At(0, 0), -1.0_r, TestTol());
  EXPECT_NEAR(vector.At(1, 0), 1.0_r, TestTol());
  EXPECT_NEAR(vector.At(2, 0), 0.0_r, TestTol());
  EXPECT_NEAR(vector.At(3, 0), 0.0_r, TestTol());

  auto constant_with_args = [](const DMatrix<real_t>& points, real_t value) {
    DVector<real_t> values(points.GetExtent(1));
    values = value;
    return values;
  };
  SpDMatrix<real_t> vector_with_args = upwind.AssembleVectorWithArgs(
      MakeMatrix(1, 1, {1.0_r}), constant_with_args, 2.0_r);
  EXPECT_NEAR(vector_with_args.At(0, 0), 2.0_r * vector.At(0, 0),
              TestTol());
  EXPECT_NEAR(vector_with_args.At(1, 0), 2.0_r * vector.At(1, 0),
              TestTol());

  SpDMatrix<real_t> right_inflow =
      upwind.AssembleVector(MakeMatrix(1, 1, {-1.0_r}), one);
  EXPECT_NEAR(right_inflow.At(0, 0), 0.0_r, TestTol());
  EXPECT_NEAR(right_inflow.At(2, 0), -1.0_r, TestTol());
  EXPECT_NEAR(right_inflow.At(3, 0), -1.0_r, TestTol());

  upwind.SetBoundaryCondition(MeshBoundaryCondition::kPeriodic);
  SpDMatrix<real_t> periodic =
      upwind.AssembleMatrix(MakeMatrix(1, 1, {1.0_r}));
  EXPECT_NEAR(periodic.At(0, 2), -1.0_r, TestTol());
  EXPECT_NEAR(periodic.At(1, 2), 1.0_r, TestTol());
  EXPECT_EQ(upwind.AssembleVector(MakeMatrix(1, 1, {1.0_r}), one).GetNNZ(),
            0);
}

TEST(FemSpaceTest, SpectralSpaceEvaluatesAndDifferentiatesElement) {
  Orthotope<real_t> interval(MakeVector({-1.0_r, 1.0_r}));
  Quadrature<real_t> quadrature = MakeLineQuadrature(2);
  LegendreBasis<real_t> basis(1);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  H1Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(interval, approximator, quadrature);
  SpectralSpace<decltype(element)> space(element);

  DMatrix<real_t> points = MakeMatrix(1, 2, {-1.0_r, 1.0_r});
  DMatrix<real_t> coefficients = MakeMatrix(2, 1, {1.0_r, 2.0_r});
  DMatrix<real_t> values = space.Eval(points, coefficients);
  DMatrix<real_t> derivative = space.Diff(points, coefficients, 0);
  DMatrix<real_t> derivative_order =
      space.DiffOrder(points, coefficients, MakeIntVector({1}));

  EXPECT_EQ(space.GetNDims(), 1);
  EXPECT_EQ(space.GetNDofs(), 2);
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 0)], -1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 1)], 3.0_r, TestTol());
  EXPECT_NEAR(derivative.HostRead()[derivative.GetMap()(0, 0)], 2.0_r,
              TestTol());
  EXPECT_NEAR(derivative.HostRead()[derivative.GetMap()(0, 1)], 2.0_r,
              TestTol());
  EXPECT_NEAR(derivative_order.HostRead()[derivative_order.GetMap()(0, 0)],
              derivative.HostRead()[derivative.GetMap()(0, 0)], TestTol());
  EXPECT_NEAR(derivative_order.HostRead()[derivative_order.GetMap()(0, 1)],
              derivative.HostRead()[derivative.GetMap()(0, 1)], TestTol());
}

TEST(FemSpaceTest, SumSpaceCombinesWeightedSpectralSpaces) {
  Orthotope<real_t> interval(MakeVector({-1.0_r, 1.0_r}));
  Quadrature<real_t> quadrature = MakeLineQuadrature(2);
  LegendreBasis<real_t> basis(1);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  H1Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(interval, approximator, quadrature);
  SpectralSpace<decltype(element)> lhs(element);
  SpectralSpace<decltype(element)> rhs(element);
  SumSpace<decltype(lhs), decltype(rhs)> sum(lhs, rhs, MakeVector({2.0_r, 1.0_r}),
                                             MakeVector({1.0_r, 0.5_r}));

  EXPECT_EQ(sum.GetNDims(), 1);
  EXPECT_EQ(sum.GetNDofs(), 4);
  DVector<real_t> weights = sum.GetWeights();
  EXPECT_NEAR(weights.HostRead()[0], 2.0_r, TestTol());
  EXPECT_NEAR(weights.HostRead()[3], 0.5_r, TestTol());

  DMatrix<real_t> points = MakeMatrix(1, 2, {0.0_r, 1.0_r});
  DMatrix<real_t> lhs_coefficients = MakeMatrix(2, 1, {1.0_r, 2.0_r});
  DMatrix<real_t> rhs_coefficients = MakeMatrix(2, 1, {3.0_r, 4.0_r});
  DMatrix<real_t> combined =
      sum.Combine(lhs_coefficients, rhs_coefficients);
  auto parts = sum.Split(combined);
  EXPECT_NEAR(parts.first.HostRead()[parts.first.GetMap()(1, 0)], 2.0_r,
              TestTol());
  EXPECT_NEAR(parts.second.HostRead()[parts.second.GetMap()(1, 0)], 4.0_r,
              TestTol());

  DMatrix<real_t> values = sum.Eval(points, combined);
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 0)], 5.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 1)], 9.0_r, TestTol());

  DMatrix<real_t> lhs_values = sum.RemoveRhs(values, points, rhs_coefficients);
  EXPECT_NEAR(lhs_values.HostRead()[lhs_values.GetMap()(0, 0)], 2.0_r,
              TestTol());
  EXPECT_NEAR(lhs_values.HostRead()[lhs_values.GetMap()(0, 1)], 4.0_r,
              TestTol());
}

TEST(FemSpaceTest, AffineSpacesAddAndRecoverDirections) {
  Orthotope<real_t> interval(MakeVector({-1.0_r, 1.0_r}));
  Quadrature<real_t> quadrature = MakeLineQuadrature(2);
  LegendreBasis<real_t> basis(1);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  L2Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(interval, approximator, quadrature);
  AffineSpace<decltype(element)> affine(element);
  ScaledAffineSpace<decltype(element)> scaled(
      element, MakeVector({2.0_r, 3.0_r, 0.5_r}));

  DMatrix<real_t> points = MakeMatrix(1, 2, {-1.0_r, 1.0_r});
  DMatrix<real_t> coefficients = MakeMatrix(2, 1, {1.0_r, 2.0_r});
  DMatrix<real_t> direction = MakeMatrix(1, 2, {10.0_r, 20.0_r});

  DMatrix<real_t> values = affine.Eval(points, coefficients, direction);
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 0)], 9.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 1)], 23.0_r, TestTol());

  DMatrix<real_t> recovered =
      affine.Direction(values, points, coefficients);
  EXPECT_NEAR(recovered.HostRead()[recovered.GetMap()(0, 0)], 10.0_r,
              TestTol());
  EXPECT_NEAR(recovered.HostRead()[recovered.GetMap()(0, 1)], 20.0_r,
              TestTol());

  DMatrix<real_t> scaled_values = scaled.Eval(points, coefficients, direction);
  EXPECT_NEAR(scaled_values.HostRead()[scaled_values.GetMap()(0, 0)], 1.0_r,
              TestTol());
  EXPECT_NEAR(scaled_values.HostRead()[scaled_values.GetMap()(0, 1)], 18.0_r,
              TestTol());
  DMatrix<real_t> scaled_recovered =
      scaled.Direction(scaled_values, points, coefficients);
  EXPECT_NEAR(scaled_recovered.HostRead()[scaled_recovered.GetMap()(0, 0)],
              10.0_r, TestTol());
  EXPECT_NEAR(scaled_recovered.HostRead()[scaled_recovered.GetMap()(0, 1)],
              20.0_r, TestTol());
}

TEST(FemSpaceTest, FiniteElementSpaceEvaluatesElementBlocks) {
  UniformGrid<real_t> mesh(MakeVector({0.0_r}), MakeVector({2.0_r}),
                           MakeIntVector({2}));
  Orthotope<real_t> reference = Orthotope<real_t>::Unit(1);
  Quadrature<real_t> quadrature = MakeUnitLineQuadrature(2);
  LegendreBasis<real_t> basis(1, -0.5_r, 0.5_r);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  H1Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(reference, approximator, quadrature);
  FiniteElementSpace<UniformGrid<real_t>, decltype(element)> space(mesh,
                                                                   element);

  DMatrix<real_t> reference_points = MakeMatrix(1, 2, {-0.5_r, 0.5_r});
  DMatrix<real_t> coefficients =
      MakeMatrix(4, 1, {1.0_r, 2.0_r, 10.0_r, 20.0_r});
  DMatrix<real_t> values = space.Eval(reference_points, coefficients);
  DMatrix<real_t> derivative = space.Diff(reference_points, coefficients, 0);
  DMatrix<real_t> default_values = space.Eval(coefficients);
  DMatrix<real_t> default_derivative = space.Diff(coefficients, 0);
  const DMatrix<real_t>& volume_points = space.GetElement().GetVolume().GetNodes();
  DMatrix<real_t> explicit_default_values =
      space.Eval(volume_points, coefficients);
  DMatrix<real_t> explicit_default_derivative =
      space.Diff(volume_points, coefficients, 0);

  EXPECT_EQ(space.GetNDims(), 1);
  EXPECT_EQ(space.GetNMeshElements(), 2);
  EXPECT_EQ(space.GetNLocalDofs(), 2);
  EXPECT_EQ(space.GetNGlobalDofs(), 4);
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 0)], -1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 1)], 3.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 2)], -10.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 3)], 30.0_r, TestTol());
  EXPECT_NEAR(derivative.HostRead()[derivative.GetMap()(0, 0)], 4.0_r,
              TestTol());
  EXPECT_NEAR(derivative.HostRead()[derivative.GetMap()(0, 2)], 40.0_r,
              TestTol());
  EXPECT_NEAR(default_values.HostRead()[default_values.GetMap()(0, 0)],
              explicit_default_values.HostRead()[
                  explicit_default_values.GetMap()(0, 0)],
              TestTol());
  EXPECT_NEAR(default_values.HostRead()[default_values.GetMap()(0, 3)],
              explicit_default_values.HostRead()[
                  explicit_default_values.GetMap()(0, 3)],
              TestTol());
  EXPECT_NEAR(default_derivative.HostRead()[default_derivative.GetMap()(0, 0)],
              explicit_default_derivative.HostRead()[
                  explicit_default_derivative.GetMap()(0, 0)],
              TestTol());

  DMatrix<real_t> physical = space.Collocate(reference_points);
  DMatrix<real_t> default_physical = space.Collocate();
  DMatrix<real_t> explicit_default_physical = space.Collocate(volume_points);
  EXPECT_NEAR(physical.HostRead()[physical.GetMap()(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(physical.HostRead()[physical.GetMap()(0, 1)], 1.0_r, TestTol());
  EXPECT_NEAR(physical.HostRead()[physical.GetMap()(0, 2)], 1.0_r, TestTol());
  EXPECT_NEAR(physical.HostRead()[physical.GetMap()(0, 3)], 2.0_r, TestTol());
  EXPECT_NEAR(default_physical.HostRead()[default_physical.GetMap()(0, 0)],
              explicit_default_physical.HostRead()[
                  explicit_default_physical.GetMap()(0, 0)],
              TestTol());
  EXPECT_NEAR(default_physical.HostRead()[default_physical.GetMap()(0, 3)],
              explicit_default_physical.HostRead()[
                  explicit_default_physical.GetMap()(0, 3)],
              TestTol());
}

TEST(FemSpaceTest, FiniteElementSpaceEvaluatesScalarCallables) {
  auto space = MakeDiscontinuousLineSpace(2);
  DMatrix<real_t> reference_points = MakeMatrix(1, 2, {-0.5_r, 0.5_r});

  auto square = [](const DMatrix<real_t>& points) {
    DVector<real_t> values(points.GetExtent(1));
    real_t* out = values.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      out[p] = x[x_map(0, p)] * x[x_map(0, p)];
    }
    return values;
  };

  DMatrix<real_t> values = space.EvaluateFunction(square, reference_points);
  EXPECT_EQ(values.GetExtent(0), 2);
  EXPECT_EQ(values.GetExtent(1), 2);
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(1, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 1)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(1, 1)], 4.0_r, TestTol());

  DMatrix<real_t> selected =
      space.Feval(square, reference_points, MakeIntVector({1}));
  EXPECT_EQ(selected.GetExtent(1), 1);
  EXPECT_NEAR(selected.HostRead()[selected.GetMap()(0, 0)], 1.0_r,
              TestTol());
  EXPECT_NEAR(selected.HostRead()[selected.GetMap()(1, 0)], 4.0_r,
              TestTol());

  auto output_square = [](const DMatrix<real_t>& points,
                          DVector<real_t>& out) {
    real_t* data = out.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      data[p] = x[x_map(0, p)] * x[x_map(0, p)];
    }
  };
  DMatrix<real_t> output_values =
      space.EvaluateFunction(output_square, reference_points);
  EXPECT_NEAR(output_values.HostRead()[output_values.GetMap()(1, 1)], 4.0_r,
              TestTol());
  DMatrix<real_t> default_output_values =
      space.EvaluateFunction(output_square);
  DMatrix<real_t> explicit_default_output_values =
      space.EvaluateFunction(output_square,
                             space.GetElement().GetVolume().GetNodes());
  EXPECT_NEAR(default_output_values.HostRead()[
                  default_output_values.GetMap()(0, 1)],
              explicit_default_output_values.HostRead()[
                  explicit_default_output_values.GetMap()(0, 1)],
              TestTol());
  DMatrix<real_t> default_selected =
      space.Feval(output_square, MakeIntVector({1}));
  EXPECT_NEAR(default_selected.HostRead()[default_selected.GetMap()(0, 0)],
              explicit_default_output_values.HostRead()[
                  explicit_default_output_values.GetMap()(0, 1)],
              TestTol());

  DMatrix<real_t> means = space.Mean(square);
  EXPECT_EQ(means.GetExtent(0), 1);
  EXPECT_EQ(means.GetExtent(1), 2);
  EXPECT_NEAR(means.HostRead()[means.GetMap()(0, 0)], 0.25_r, TestTol());
  EXPECT_NEAR(means.HostRead()[means.GetMap()(0, 1)], 2.25_r, TestTol());

  DMatrix<real_t> selected_mean = space.Mean(square, MakeIntVector({1}));
  EXPECT_EQ(selected_mean.GetExtent(1), 1);
  EXPECT_NEAR(selected_mean.HostRead()[selected_mean.GetMap()(0, 0)], 2.25_r,
              TestTol());

  auto affine_with_args = [](const DMatrix<real_t>& points, real_t slope,
                             real_t shift) {
    DVector<real_t> values(points.GetExtent(1));
    real_t* out = values.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      out[p] = slope * x[x_map(0, p)] + shift;
    }
    return values;
  };
  DMatrix<real_t> shifted =
      space.FevalWithArgs(affine_with_args, reference_points, 2.0_r, 1.0_r);
  EXPECT_NEAR(shifted.HostRead()[shifted.GetMap()(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(shifted.HostRead()[shifted.GetMap()(1, 1)], 5.0_r, TestTol());

  auto output_affine_with_args =
      [](const DMatrix<real_t>& points, real_t slope, real_t shift,
         DVector<real_t>& out) {
        real_t* data = out.HostWrite();
        const real_t* x = points.HostRead();
        const auto& x_map = points.GetMap();
        for (int p = 0; p < points.GetExtent(1); ++p) {
          data[p] = slope * x[x_map(0, p)] + shift;
        }
      };
  DMatrix<real_t> output_shifted =
      space.EvaluateFunctionWithArgs(output_affine_with_args,
                                     reference_points, MakeIntVector({1}),
                                     2.0_r, 1.0_r);
  EXPECT_NEAR(output_shifted.HostRead()[output_shifted.GetMap()(0, 0)],
              3.0_r, TestTol());
  DMatrix<real_t> shifted_mean =
      space.MeanWithArgs(affine_with_args, 2.0_r, 1.0_r);
  EXPECT_NEAR(shifted_mean.HostRead()[shifted_mean.GetMap()(0, 0)], 2.0_r,
              TestTol());
}

TEST(FemSpaceTest, FiniteElementSpaceFitsScalarCallables) {
  UniformGrid<real_t> mesh(MakeVector({0.0_r}), MakeVector({2.0_r}),
                           MakeIntVector({2}));
  auto element = MakeModalL2OrthotopeElement<real_t>(1, 1);
  FiniteElementSpace<UniformGrid<real_t>, decltype(element)> space(mesh,
                                                                   element);

  auto physical_x = [](const DMatrix<real_t>& points) {
    DVector<real_t> values(points.GetExtent(1));
    real_t* out = values.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      out[p] = x[x_map(0, p)];
    }
    return values;
  };

  DMatrix<real_t> coefficients = space.FitFunction(physical_x);
  DMatrix<real_t> point_values = space.EvaluateFunction(physical_x);
  DMatrix<real_t> coefficients_from_values = space.FitValues(point_values);
  EXPECT_EQ(coefficients.GetExtent(0), 4);
  EXPECT_EQ(coefficients.GetExtent(1), 1);
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(0, 0)], 0.5_r,
              TestTol());
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(1, 0)], 0.5_r,
              TestTol());
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(2, 0)], 1.5_r,
              TestTol());
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(3, 0)], 0.5_r,
              TestTol());
  EXPECT_NEAR(coefficients_from_values.HostRead()[
                  coefficients_from_values.GetMap()(2, 0)],
              coefficients.HostRead()[coefficients.GetMap()(2, 0)],
              TestTol());

  DMatrix<real_t> selected = space.Fit(physical_x, MakeIntVector({1}));
  DMatrix<real_t> selected_values =
      space.EvaluateFunction(physical_x, MakeIntVector({1}));
  DMatrix<real_t> selected_from_values =
      space.FitValues(selected_values, MakeIntVector({1}));
  EXPECT_NEAR(selected.HostRead()[selected.GetMap()(0, 0)], 0.0_r,
              TestTol());
  EXPECT_NEAR(selected.HostRead()[selected.GetMap()(1, 0)], 0.0_r,
              TestTol());
  EXPECT_NEAR(selected.HostRead()[selected.GetMap()(2, 0)], 1.5_r,
              TestTol());
  EXPECT_NEAR(selected.HostRead()[selected.GetMap()(3, 0)], 0.5_r,
              TestTol());
  EXPECT_NEAR(selected_from_values.HostRead()[
                  selected_from_values.GetMap()(2, 0)],
              selected.HostRead()[selected.GetMap()(2, 0)], TestTol());

  auto shifted_physical_x = [](const DMatrix<real_t>& points,
                               real_t shift) {
    DVector<real_t> values(points.GetExtent(1));
    real_t* out = values.HostWrite();
    const real_t* x = points.HostRead();
    const auto& x_map = points.GetMap();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      out[p] = x[x_map(0, p)] + shift;
    }
    return values;
  };
  DMatrix<real_t> shifted_coefficients =
      space.FitWithArgs(shifted_physical_x, 1.0_r);
  EXPECT_NEAR(shifted_coefficients.HostRead()[
                  shifted_coefficients.GetMap()(0, 0)],
              1.5_r, TestTol());
  EXPECT_NEAR(shifted_coefficients.HostRead()[
                  shifted_coefficients.GetMap()(2, 0)],
              2.5_r, TestTol());
}

TEST(FemSpaceTest, FiniteElementSpaceMapsLocalAndGlobalDofs) {
  UniformGrid<real_t> mesh(MakeVector({0.0_r}), MakeVector({2.0_r}),
                           MakeIntVector({2}));
  Orthotope<real_t> reference = Orthotope<real_t>::Unit(1);
  Quadrature<real_t> quadrature = MakeUnitLineQuadrature(1);
  LegendreBasis<real_t> basis(1, -0.5_r, 0.5_r);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  L2Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(reference, approximator, quadrature);
  FiniteElementSpace<UniformGrid<real_t>, decltype(element)> space(mesh,
                                                                   element);

  DVector<int> global =
      space.LocalToGlobal(MakeIntVector({1, 0}), MakeIntVector({0, 1}));
  EXPECT_EQ(global.GetSize(), 4);
  EXPECT_EQ(global.HostRead()[0], 2);
  EXPECT_EQ(global.HostRead()[1], 3);
  EXPECT_EQ(global.HostRead()[2], 0);
  EXPECT_EQ(global.HostRead()[3], 1);

  DMatrix<int> local = space.GlobalToLocal(MakeIntVector({0, 2, 3}));
  EXPECT_EQ(local.HostRead()[local.GetMap()(0, 0)], 0);
  EXPECT_EQ(local.HostRead()[local.GetMap()(1, 0)], 0);
  EXPECT_EQ(local.HostRead()[local.GetMap()(0, 1)], 1);
  EXPECT_EQ(local.HostRead()[local.GetMap()(1, 1)], 0);
  EXPECT_EQ(local.HostRead()[local.GetMap()(0, 2)], 1);
  EXPECT_EQ(local.HostRead()[local.GetMap()(1, 2)], 1);

  EXPECT_EQ(space.Refine(1).GetNMeshElements(), 4);
  EXPECT_MDECPP_FAILURE(space.GlobalToLocal(MakeIntVector({4})));
  EXPECT_MDECPP_FAILURE(
      space.LocalToGlobal(MakeIntVector({2}), MakeIntVector({0})));
}

TEST(TensorProductBasisTest, TensorPatternEvaluatesFullProduct) {
  LegendreBasis<real_t> factor(1);
  TensorProductBasis<real_t, LegendreBasis<real_t>> basis(factor, 2);

  EXPECT_EQ(basis.GetNDims(), 2);
  EXPECT_EQ(basis.GetNCodims(), 4);
  const DMatrix<int>& indices = basis.GetMultiIndices();
  const auto& index_map = indices.GetMap();
  EXPECT_EQ(indices.HostRead()[index_map(0, 0)], 0);
  EXPECT_EQ(indices.HostRead()[index_map(1, 0)], 0);
  EXPECT_EQ(indices.HostRead()[index_map(0, 1)], 1);
  EXPECT_EQ(indices.HostRead()[index_map(1, 1)], 0);
  EXPECT_EQ(indices.HostRead()[index_map(0, 2)], 0);
  EXPECT_EQ(indices.HostRead()[index_map(1, 2)], 1);
  EXPECT_EQ(indices.HostRead()[index_map(0, 3)], 1);
  EXPECT_EQ(indices.HostRead()[index_map(1, 3)], 1);

  DMatrix<real_t> points =
      MakeMatrix(2, 2, {0.25_r, -0.5_r, 2.0_r, 3.0_r});
  DMatrix<real_t> values(4, 2);
  basis.Eval(points, values);

  const auto& value_map = values.GetMap();
  EXPECT_NEAR(values.HostRead()[value_map(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(1, 0)], 0.25_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(2, 0)], -0.5_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(3, 0)], -0.125_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(0, 1)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(1, 1)], 2.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(2, 1)], 3.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(3, 1)], 6.0_r, TestTol());
}

TEST(TensorProductBasisTest, TotalDegreePatternUsesL1Cache) {
  LegendreBasis<real_t> factor(2);
  TensorProductBasis<real_t, LegendreBasis<real_t>> basis(
      factor, 2, TensorBasisPattern::kTotalDegree);

  EXPECT_EQ(basis.GetNCodims(), 6);
  const DMatrix<int>& indices = basis.GetMultiIndices();
  const auto& index_map = indices.GetMap();
  const int expected[12] = {0, 0, 1, 0, 0, 1, 2, 0, 1, 1, 0, 2};
  for (int col = 0; col < 6; ++col) {
    EXPECT_EQ(indices.HostRead()[index_map(0, col)], expected[2 * col]);
    EXPECT_EQ(indices.HostRead()[index_map(1, col)], expected[2 * col + 1]);
  }

  DMatrix<real_t> values(6, 1);
  basis.Eval(MakeMatrix(2, 1, {0.0_r, 0.0_r}), values);
  const auto& value_map = values.GetMap();
  EXPECT_NEAR(values.HostRead()[value_map(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(1, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(2, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(3, 0)], -0.5_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(4, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(5, 0)], -0.5_r, TestTol());
}

TEST(TensorProductBasisTest, FirstPartialDerivative) {
  LegendreBasis<real_t> factor(1);
  TensorProductBasis<real_t, LegendreBasis<real_t>> basis(factor, 2);
  DMatrix<real_t> points = MakeMatrix(2, 1, {2.0_r, 3.0_r});
  DMatrix<real_t> dx(4, 1);
  DMatrix<real_t> dy(4, 1);

  basis.Diff(points, dx, 0);
  basis.Diff(points, dy, 1);

  const auto& dx_map = dx.GetMap();
  EXPECT_NEAR(dx.HostRead()[dx_map(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(dx.HostRead()[dx_map(1, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(dx.HostRead()[dx_map(2, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(dx.HostRead()[dx_map(3, 0)], 3.0_r, TestTol());

  const auto& dy_map = dy.GetMap();
  EXPECT_NEAR(dy.HostRead()[dy_map(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(dy.HostRead()[dy_map(1, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(dy.HostRead()[dy_map(2, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(dy.HostRead()[dy_map(3, 0)], 2.0_r, TestTol());
}

TEST(TensorProductBasisTest, HigherOrderDerivativeVector) {
  LegendreBasis<real_t> factor(3);
  TensorProductBasis<real_t, LegendreBasis<real_t>> basis(factor, 2);
  DMatrix<real_t> points = MakeMatrix(2, 1, {0.0_r, 0.0_r});
  DVector<int> order = MakeIntVector({2, 1});
  DMatrix<real_t> values(basis.GetNCodims(), 1);
  basis.DiffK(points, values, order);

  const auto& value_map = values.GetMap();
  EXPECT_NEAR(values.HostRead()[value_map(6, 0)], 3.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(7, 0)], 0.0_r, TestTol());

  ModalApproximator<real_t, decltype(basis)> approximator(basis);
  DMatrix<real_t> coefficients(basis.GetNCodims(), 1);
  coefficients = 0.0_r;
  coefficients.HostReadWrite()[coefficients.GetMap()(6, 0)] = 1.0_r;
  DMatrix<real_t> derivative =
      approximator.Diff(points, coefficients, order);
  EXPECT_NEAR(derivative.HostRead()[derivative.GetMap()(0, 0)], 3.0_r,
              TestTol());
}

TEST(TensorProductBasisTest, ValidationFailures) {
  LegendreBasis<real_t> factor(1);
  EXPECT_MDECPP_FAILURE(
      (void)(TensorProductBasis<real_t, LegendreBasis<real_t>>(factor, 0)));
  EXPECT_MDECPP_FAILURE(
      (void)(TensorProductBasis<real_t, LegendreBasis<real_t>>(
          factor, 2, TensorBasisPattern::kTotalDegree, 2)));

  TensorProductBasis<real_t, LegendreBasis<real_t>> basis(factor, 2);
  DMatrix<real_t> values(basis.GetNCodims(), 1);
  EXPECT_MDECPP_FAILURE(basis.Eval(MakeMatrix(1, 1, {0.0_r}), values));
}

TEST(FemLinearApproximatorTest, ModalMassDesignEvaluationAndProjection) {
  LegendreBasis<real_t> basis(2);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  Quadrature<real_t> quadrature = MakeLineQuadrature(4);

  approximator.SetMass(quadrature.nodes, quadrature.weights);
  approximator.SetDesign(quadrature.nodes, quadrature.weights);

  const DMatrix<real_t>& mass = approximator.GetMass();
  const auto& mass_map = mass.GetMap();
  EXPECT_NEAR(mass.HostRead()[mass_map(0, 0)], 2.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(1, 1)], 2.0_r / 3.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(2, 2)], 2.0_r / 5.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(0, 1)], 0.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(1, 2)], 0.0_r, TestTol());

  DMatrix<real_t> points = MakeMatrix(1, 3, {-1.0_r, 0.0_r, 1.0_r});
  DMatrix<real_t> coefficients =
      MakeMatrix(3, 2, {1.0_r, 2.0_r, 0.0_r, 0.0_r, 0.0_r, 1.0_r});
  DMatrix<real_t> values = approximator.Eval(points, coefficients);
  const auto& value_map = values.GetMap();
  EXPECT_NEAR(values.HostRead()[value_map(0, 0)], -1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(0, 1)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(0, 2)], 3.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(1, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(1, 1)], -0.5_r, TestTol());
  EXPECT_NEAR(values.HostRead()[value_map(1, 2)], 1.0_r, TestTol());

  DMatrix<real_t> derivative = approximator.Diff(points, coefficients, 0);
  const auto& derivative_map = derivative.GetMap();
  EXPECT_NEAR(derivative.HostRead()[derivative_map(0, 0)], 2.0_r, TestTol());
  EXPECT_NEAR(derivative.HostRead()[derivative_map(0, 1)], 2.0_r, TestTol());
  EXPECT_NEAR(derivative.HostRead()[derivative_map(0, 2)], 2.0_r, TestTol());

  DMatrix<real_t> projected =
      approximator.Project(MakeMatrix(3, 1, {2.0_r, 0.0_r, 0.0_r}));
  EXPECT_NEAR(projected.HostRead()[projected.GetMap()(0, 0)], 1.0_r,
              TestTol());
  EXPECT_NEAR(projected.HostRead()[projected.GetMap()(1, 0)], 0.0_r,
              TestTol());

  DMatrix<real_t> fitted =
      approximator.Fit(MakeMatrix(3, 1, {2.0_r, 0.0_r, 0.0_r}));
  EXPECT_NEAR(fitted.HostRead()[fitted.GetMap()(0, 0)], 1.0_r, TestTol());
}

TEST(FemLinearApproximatorTest, ModalEmbeddingUsesWeightedBasisProducts) {
  LegendreBasis<real_t> basis(2);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  Quadrature<real_t> quadrature = MakeLineQuadrature(4);
  approximator.SetMass(quadrature.nodes, quadrature.weights);
  approximator.SetDesign(quadrature.nodes, quadrature.weights);

  DMatrix<real_t> values(quadrature.GetNPoints(), 1);
  real_t* value_data = values.HostWrite();
  const auto& value_map = values.GetMap();
  const real_t* node_data = quadrature.nodes.HostRead();
  const auto& node_map = quadrature.nodes.GetMap();
  for (int p = 0; p < quadrature.GetNPoints(); ++p) {
    const real_t x = node_data[node_map(0, p)];
    value_data[value_map(p, 0)] = 1.0_r + 2.0_r * x;
  }

  DMatrix<real_t> embedded =
      approximator.EmbedAtPoints(values, quadrature.nodes, quadrature.weights);
  EXPECT_NEAR(embedded.HostRead()[embedded.GetMap()(0, 0)], 2.0_r,
              TestTol());
  EXPECT_NEAR(embedded.HostRead()[embedded.GetMap()(1, 0)], 4.0_r / 3.0_r,
              TestTol());
  EXPECT_NEAR(embedded.HostRead()[embedded.GetMap()(2, 0)], 0.0_r,
              TestTol());

  DMatrix<real_t> coefficients = approximator.Project(embedded);
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(0, 0)], 1.0_r,
              TestTol());
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(1, 0)], 2.0_r,
              TestTol());
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(2, 0)], 0.0_r,
              TestTol());
}

TEST(FemLinearApproximatorTest, NodalDesignFitsPointValues) {
  LegendreBasis<real_t> basis(2);
  NodalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  DMatrix<real_t> nodes = MakeMatrix(1, 3, {-1.0_r, 0.0_r, 1.0_r});
  approximator.SetDesign(nodes);

  const DMatrix<real_t>& design = approximator.GetDesign();
  const auto& design_map = design.GetMap();
  EXPECT_NEAR(design.HostRead()[design_map(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(design.HostRead()[design_map(0, 1)], -1.0_r, TestTol());
  EXPECT_NEAR(design.HostRead()[design_map(0, 2)], 1.0_r, TestTol());
  EXPECT_NEAR(design.HostRead()[design_map(1, 2)], -0.5_r, TestTol());

  DMatrix<real_t> coefficients =
      approximator.Fit(MakeMatrix(3, 1, {-1.0_r, 1.0_r, 3.0_r}));
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(0, 0)], 1.0_r,
              TestTol());
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(1, 0)], 2.0_r,
              TestTol());
  EXPECT_NEAR(coefficients.HostRead()[coefficients.GetMap()(2, 0)], 0.0_r,
              TestTol());
}

TEST(FemElementTest, L2AndH1ElementsStoreVolumeData) {
  Orthotope<real_t> interval(MakeVector({-1.0_r, 1.0_r}));
  Quadrature<real_t> quadrature = MakeLineQuadrature(2);
  Integrator<real_t> integrator(quadrature);
  LegendreBasis<real_t> basis(1);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);

  L2Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      l2(interval, approximator, integrator);
  EXPECT_EQ(l2.GetNDims(), 1);
  EXPECT_EQ(l2.GetNDofs(), 2);
  EXPECT_TRUE(l2.GetVolume().HasValues());
  EXPECT_FALSE(l2.GetVolume().HasPartials());
  EXPECT_EQ(l2.GetVolume().GetValues().GetExtent(0), 2);
  EXPECT_EQ(l2.GetVolume().GetValues().GetExtent(1), 2);

  H1Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      h1(interval, approximator, quadrature);
  EXPECT_TRUE(h1.GetVolume().HasValues());
  EXPECT_TRUE(h1.GetVolume().HasPartials());
  const DTensor<real_t, 3>& partials = h1.GetVolume().GetPartials();
  EXPECT_EQ(partials.GetExtent(0), 2);
  EXPECT_EQ(partials.GetExtent(1), 1);
  EXPECT_EQ(partials.GetExtent(2), 2);
  for (int p = 0; p < partials.GetExtent(2); ++p) {
    EXPECT_NEAR(partials.HostRead()[partials.GetMap()(0, 0, p)], 0.0_r,
                TestTol());
    EXPECT_NEAR(partials.HostRead()[partials.GetMap()(1, 0, p)], 1.0_r,
                TestTol());
  }

  DMatrix<real_t> values =
      h1.Eval(MakeMatrix(1, 3, {-1.0_r, 0.0_r, 1.0_r}),
              MakeMatrix(2, 1, {1.0_r, 2.0_r}));
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 0)], -1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 1)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 2)], 3.0_r, TestTol());
}

TEST(FemElementTest, H1ElementAcceptsTensorProductBasis) {
  Orthotope<real_t> box(MakeVector({-1.0_r, 1.0_r, -1.0_r, 1.0_r}));
  GaussLegendreRule<real_t> rule(2);
  Quadrature<real_t> quadrature = rule.Generate(box, 2);
  LegendreBasis<real_t> factor(1);
  TensorProductBasis<real_t, LegendreBasis<real_t>> basis(factor, 2);
  ModalApproximator<real_t,
                    TensorProductBasis<real_t, LegendreBasis<real_t>>>
      approximator(basis);

  H1Element<Orthotope<real_t>,
            ModalApproximator<
                real_t, TensorProductBasis<real_t, LegendreBasis<real_t>>>>
      h1(box, approximator, quadrature);

  EXPECT_EQ(h1.GetNDims(), 2);
  EXPECT_EQ(h1.GetNDofs(), 4);
  EXPECT_TRUE(h1.GetVolume().HasValues());
  EXPECT_TRUE(h1.GetVolume().HasPartials());
  EXPECT_EQ(h1.GetVolume().GetValues().GetExtent(0), 4);
  EXPECT_EQ(h1.GetVolume().GetValues().GetExtent(1), 4);
  EXPECT_EQ(h1.GetVolume().GetPartials().GetExtent(0), 4);
  EXPECT_EQ(h1.GetVolume().GetPartials().GetExtent(1), 2);
  EXPECT_EQ(h1.GetVolume().GetPartials().GetExtent(2), 4);

  DMatrix<real_t> values =
      h1.Eval(MakeMatrix(2, 1, {0.5_r, -0.25_r}),
              MakeMatrix(4, 1, {1.0_r, 2.0_r, 3.0_r, 4.0_r}));
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 0)], 0.75_r, TestTol());
}

TEST(FemElementTest, GaussLagrangeBasisInterpolatesAndDifferentiates) {
  GaussLagrangeBasis<real_t> factor(1);
  DMatrix<real_t> points(1, 2);
  const real_t* nodes = factor.GetNodes().HostRead();
  real_t* point_data = points.HostWrite();
  point_data[points.GetMap()(0, 0)] = nodes[0];
  point_data[points.GetMap()(0, 1)] = nodes[1];

  DMatrix<real_t> values(2, 2);
  factor.Eval(points, values);
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(1, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 1)], 0.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(1, 1)], 1.0_r, TestTol());

  DMatrix<real_t> derivative(2, 2);
  factor.Diff(points, derivative, 0);
  const real_t slope = 1.0_r / (nodes[1] - nodes[0]);
  EXPECT_NEAR(derivative.HostRead()[derivative.GetMap()(0, 0)], -slope,
              TestTol());
  EXPECT_NEAR(derivative.HostRead()[derivative.GetMap()(1, 0)], slope,
              TestTol());
  EXPECT_NEAR(derivative.HostRead()[derivative.GetMap()(0, 1)], -slope,
              TestTol());
  EXPECT_NEAR(derivative.HostRead()[derivative.GetMap()(1, 1)], slope,
              TestTol());
}

TEST(FemElementTest, BrokenH1ElementStoresFluxData) {
  Orthotope<real_t> interval(MakeVector({-1.0_r, 1.0_r}));
  Quadrature<real_t> volume = MakeLineQuadrature(2);
  Quadrature<real_t> fluxes[2] = {
      MakeLinePointQuadrature(-1.0_r, 1.0_r),
      MakeLinePointQuadrature(1.0_r, 1.0_r)};
  LegendreBasis<real_t> basis(1);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);

  BH1Element<Orthotope<real_t>,
             ModalApproximator<real_t, LegendreBasis<real_t>>>
      bh1(interval, approximator, volume, fluxes, 2);

  EXPECT_TRUE(bh1.GetVolume().HasValues());
  EXPECT_TRUE(bh1.GetVolume().HasPartials());
  EXPECT_EQ(bh1.GetNFluxes(), 2);

  const DMatrix<real_t>& left = bh1.GetFlux(0).GetValues();
  const DMatrix<real_t>& right = bh1.GetFlux(1).GetValues();
  EXPECT_FALSE(bh1.GetFlux(0).HasPartials());
  EXPECT_EQ(left.GetExtent(0), 2);
  EXPECT_EQ(left.GetExtent(1), 1);
  EXPECT_NEAR(left.HostRead()[left.GetMap()(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(left.HostRead()[left.GetMap()(1, 0)], -1.0_r, TestTol());
  EXPECT_NEAR(right.HostRead()[right.GetMap()(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(right.HostRead()[right.GetMap()(1, 0)], 1.0_r, TestTol());

  EXPECT_MDECPP_FAILURE((void)bh1.GetFlux(2));
}

TEST(FemElementTest, ModalOrthotopeFactoriesBuildMassAndElementData) {
  auto l2 = MakeModalL2OrthotopeElement<real_t>(2, 1);
  EXPECT_EQ(l2.GetNDims(), 2);
  EXPECT_EQ(l2.GetNDofs(), 4);
  EXPECT_TRUE(l2.GetVolume().HasValues());
  EXPECT_FALSE(l2.GetVolume().HasPartials());
  EXPECT_EQ(l2.GetVolume().GetNPoints(), 4);

  const DMatrix<real_t>& mass = l2.GetApproximator().GetMass();
  const auto& mass_map = mass.GetMap();
  EXPECT_NEAR(mass.HostRead()[mass_map(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(1, 1)], 1.0_r / 3.0_r,
              TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(2, 2)], 1.0_r / 3.0_r,
              TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(3, 3)], 1.0_r / 9.0_r,
              TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(0, 1)], 0.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(1, 2)], 0.0_r, TestTol());

  auto h1 = MakeModalH1OrthotopeElement<real_t>(
      2, 2, TensorBasisPattern::kTotalDegree);
  EXPECT_EQ(h1.GetNDofs(), 6);
  EXPECT_TRUE(h1.GetVolume().HasValues());
  EXPECT_TRUE(h1.GetVolume().HasPartials());
}

TEST(FemElementTest, NodalOrthotopeFactoriesBuildInterpolationData) {
  auto l2 = MakeNodalL2OrthotopeElement<real_t>(1, 1);
  EXPECT_EQ(l2.GetNDims(), 1);
  EXPECT_EQ(l2.GetNDofs(), 2);
  EXPECT_EQ(l2.GetVolume().GetNPoints(), 2);
  EXPECT_TRUE(l2.GetVolume().HasValues());
  EXPECT_FALSE(l2.GetVolume().HasPartials());
  const DMatrix<real_t>& values = l2.GetVolume().GetValues();
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(1, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(0, 1)], 0.0_r, TestTol());
  EXPECT_NEAR(values.HostRead()[values.GetMap()(1, 1)], 1.0_r, TestTol());

  auto h1 = MakeNodalH1OrthotopeElement<real_t>(1, 1);
  EXPECT_TRUE(h1.GetVolume().HasPartials());
  EXPECT_EQ(h1.GetVolume().GetPartials().GetExtent(0), 2);
  EXPECT_EQ(h1.GetVolume().GetPartials().GetExtent(1), 1);

  auto bh1 = MakeNodalBH1OrthotopeElement<real_t>(2, 1);
  EXPECT_EQ(bh1.GetNDims(), 2);
  EXPECT_EQ(bh1.GetNDofs(), 4);
  EXPECT_EQ(bh1.GetNFluxes(), 4);
  EXPECT_TRUE(bh1.GetVolume().HasPartials());
  EXPECT_TRUE(bh1.GetFlux(0).HasValues());

  auto sl = MakeNodalBH1SLOrthotopeElement<real_t>(1, 1);
  auto pieces =
      sl.CalcVolumePieces(MakeVector({1.0_r}), 0.5_r,
                          MakeVector({1.0_r}));
  EXPECT_EQ(pieces.GetNPieces(), 2);
  EXPECT_TRUE(pieces.eulerian[0].HasPartials());
}

TEST(FemElementTest, ModalBrokenOrthotopeFactoryBuildsFaceQuadrature) {
  auto bh1 = MakeModalBH1OrthotopeElement<real_t>(2, 1);
  EXPECT_EQ(bh1.GetNDims(), 2);
  EXPECT_EQ(bh1.GetNDofs(), 4);
  EXPECT_EQ(bh1.GetNFluxes(), 4);

  const ElementIntegrationData<real_t>& left = bh1.GetFlux(0);
  EXPECT_EQ(left.GetNPoints(), 2);
  EXPECT_TRUE(left.HasValues());

  const real_t* nodes = left.GetNodes().HostRead();
  const auto& node_map = left.GetNodes().GetMap();
  const real_t* weights = left.GetWeights().HostRead();
  real_t weight_sum = 0.0_r;
  for (int p = 0; p < left.GetNPoints(); ++p) {
    EXPECT_NEAR(nodes[node_map(0, p)], -0.5_r, TestTol());
    EXPECT_GE(weights[p], 0.0_r);
    weight_sum += weights[p];
  }
  EXPECT_NEAR(weight_sum, 1.0_r, TestTol());

  UniformGrid<real_t> mesh(MakeVector({0.0_r, 0.0_r}),
                           MakeVector({1.0_r, 1.0_r}),
                           MakeIntVector({1, 1}));
  FiniteElementSpace<UniformGrid<real_t>, decltype(bh1)> space(mesh, bh1);
  FiniteElementAssembly<decltype(space)> assembly(space);
  DMatrix<real_t> flux_mass = assembly.CalcReferenceFluxMassMatrix(0);
  EXPECT_NEAR(flux_mass.HostRead()[flux_mass.GetMap()(0, 0)], 1.0_r,
              TestTol());
  EXPECT_NEAR(flux_mass.HostRead()[flux_mass.GetMap()(1, 0)], -1.0_r,
              TestTol());
  EXPECT_NEAR(flux_mass.HostRead()[flux_mass.GetMap()(2, 2)],
              1.0_r / 3.0_r, TestTol());

  EXPECT_MDECPP_FAILURE(
      (void)MakeUnitOrthotopeFaceQuadrature<real_t>(2, 4, 2));
}

TEST(FemElementTest, HermiteOrthotopeFactoryBuildsGaussianMass) {
  auto element = MakeHermiteL2OrthotopeElement<real_t>(2, 1, 2.0_r);
  EXPECT_EQ(element.GetNDims(), 2);
  EXPECT_EQ(element.GetNDofs(), 4);
  EXPECT_EQ(element.GetVolume().GetNPoints(), 4);
  EXPECT_TRUE(element.GetVolume().HasValues());

  const real_t* low = element.GetGeometry().GetLow().HostRead();
  const real_t* high = element.GetGeometry().GetHigh().HostRead();
  EXPECT_TRUE(std::isinf(low[0]));
  EXPECT_TRUE(std::isinf(high[0]));
  EXPECT_LT(low[0], 0.0_r);
  EXPECT_GT(high[0], 0.0_r);

  const DMatrix<real_t>& mass = element.GetApproximator().GetMass();
  const auto& mass_map = mass.GetMap();
  for (int i = 0; i < mass.GetExtent(0); ++i) {
    EXPECT_NEAR(mass.HostRead()[mass_map(i, i)], 1.0_r, TestTol());
  }
  EXPECT_NEAR(mass.HostRead()[mass_map(0, 1)], 0.0_r, TestTol());
  EXPECT_NEAR(mass.HostRead()[mass_map(1, 2)], 0.0_r, TestTol());

  auto total_degree = MakeHermiteL2OrthotopeElement<real_t>(
      2, 2, 1.0_r, TensorBasisPattern::kTotalDegree);
  EXPECT_EQ(total_degree.GetNDofs(), 6);
}

TEST(FemElementTest, ModalSphereFactoriesBuildSurfaceData) {
  const real_t pi = std::acos(-1.0_r);
  EXPECT_EQ(LebedevRule<real_t>::Precision(6), 3);
  EXPECT_EQ(LebedevRule<real_t>::Precision(5810), 131);
  EXPECT_EQ(LebedevRule<real_t>::SelectPointCountForPrecision(2), 6);

  auto zero_sphere = MakeModalL2ZeroSphereElement<real_t>(3, 2.0_r);
  EXPECT_EQ(zero_sphere.GetGeometry().GetNDims(), 1);
  EXPECT_EQ(zero_sphere.GetNDims(), 1);
  EXPECT_EQ(zero_sphere.GetNDofs(), 2);
  EXPECT_EQ(zero_sphere.GetVolume().GetNPoints(), 2);
  EXPECT_NEAR(zero_sphere.GetVolume().GetNodes().HostRead()[
                  zero_sphere.GetVolume().GetNodes().GetMap()(0, 0)],
              -2.0_r, TestTol());
  EXPECT_NEAR(zero_sphere.GetVolume().GetNodes().HostRead()[
                  zero_sphere.GetVolume().GetNodes().GetMap()(0, 1)],
              2.0_r, TestTol());
  const DMatrix<real_t>& zero_mass =
      zero_sphere.GetApproximator().GetMass();
  const auto& zero_mass_map = zero_mass.GetMap();
  EXPECT_NEAR(zero_mass.HostRead()[zero_mass_map(0, 0)], 2.0_r,
              TestTol());
  EXPECT_NEAR(zero_mass.HostRead()[zero_mass_map(1, 1)], 2.0_r,
              TestTol());
  EXPECT_NEAR(zero_mass.HostRead()[zero_mass_map(0, 1)], 0.0_r,
              TestTol());

  auto symmetry = MakeModalL2SphereSymmetryElement<real_t>(1, 2.0_r, 2);
  EXPECT_EQ(symmetry.GetGeometry().GetNDims(), 1);
  EXPECT_EQ(symmetry.GetNDims(), 1);
  EXPECT_EQ(symmetry.GetNDofs(), 2);
  EXPECT_EQ(symmetry.GetVolume().GetNPoints(), 2);
  real_t interval_length = 0.0_r;
  const real_t* symmetry_weights = symmetry.GetVolume().GetWeights().HostRead();
  for (int p = 0; p < symmetry.GetVolume().GetNPoints(); ++p) {
    interval_length += symmetry_weights[p];
  }
  EXPECT_NEAR(interval_length, 4.0_r, TestTol());
  const DMatrix<real_t>& symmetry_mass =
      symmetry.GetApproximator().GetMass();
  const auto& symmetry_mass_map = symmetry_mass.GetMap();
  EXPECT_NEAR(symmetry_mass.HostRead()[symmetry_mass_map(0, 0)], 4.0_r,
              TestTol());
  EXPECT_NEAR(symmetry_mass.HostRead()[symmetry_mass_map(1, 1)],
              4.0_r / 3.0_r, TestTol());
  EXPECT_NEAR(symmetry_mass.HostRead()[symmetry_mass_map(0, 1)], 0.0_r,
              TestTol());

  auto circle = MakeModalL2CircleElement<real_t>(1, 2.0_r, 8);
  EXPECT_EQ(circle.GetGeometry().GetNDims(), 2);
  EXPECT_EQ(circle.GetNDims(), 1);
  EXPECT_EQ(circle.GetNDofs(), 3);
  EXPECT_EQ(circle.GetVolume().GetNPoints(), 8);

  real_t circumference = 0.0_r;
  const real_t* circle_weights = circle.GetVolume().GetWeights().HostRead();
  for (int p = 0; p < circle.GetVolume().GetNPoints(); ++p) {
    circumference += circle_weights[p];
  }
  EXPECT_NEAR(circumference, 4.0_r * pi, TestTol());

  const DMatrix<real_t>& circle_mass = circle.GetApproximator().GetMass();
  const auto& circle_mass_map = circle_mass.GetMap();
  EXPECT_NEAR(circle_mass.HostRead()[circle_mass_map(0, 0)], 4.0_r * pi,
              TestTol());
  EXPECT_NEAR(circle_mass.HostRead()[circle_mass_map(1, 1)], 2.0_r * pi,
              TestTol());
  EXPECT_NEAR(circle_mass.HostRead()[circle_mass_map(2, 2)], 2.0_r * pi,
              TestTol());

  auto sphere = MakeModalL2SphereElement<real_t>(1);
  EXPECT_EQ(sphere.GetGeometry().GetNDims(), 3);
  EXPECT_EQ(sphere.GetNDims(), 2);
  EXPECT_EQ(sphere.GetNDofs(), 4);
  EXPECT_EQ(sphere.GetVolume().GetNPoints(), 6);

  real_t area = 0.0_r;
  const real_t* sphere_weights = sphere.GetVolume().GetWeights().HostRead();
  for (int p = 0; p < sphere.GetVolume().GetNPoints(); ++p) {
    area += sphere_weights[p];
  }
  EXPECT_NEAR(area, 4.0_r * pi, TestTol());

  const DMatrix<real_t>& sphere_mass = sphere.GetApproximator().GetMass();
  const auto& sphere_mass_map = sphere_mass.GetMap();
  EXPECT_NEAR(sphere_mass.HostRead()[sphere_mass_map(0, 0)], 1.0_r,
              TestTol());
  EXPECT_NEAR(sphere_mass.HostRead()[sphere_mass_map(0, 1)], 0.0_r,
              TestTol());
}

TEST(FemElementTest, NodalSphereFactoriesBuildRbfElements) {
  auto zero_sphere = MakeNodalL2ZeroSphereElement<real_t>(1.0_r, 1.0_r);
  EXPECT_EQ(zero_sphere.GetGeometry().GetNDims(), 1);
  EXPECT_EQ(zero_sphere.GetNDims(), 1);
  EXPECT_EQ(zero_sphere.GetNDofs(), 2);
  EXPECT_EQ(zero_sphere.GetVolume().GetNPoints(), 2);
  const DMatrix<real_t>& zero_design =
      zero_sphere.GetApproximator().GetDesign();
  EXPECT_EQ(zero_design.GetExtent(0), 2);
  EXPECT_EQ(zero_design.GetExtent(1), 2);
  EXPECT_NEAR(zero_design.HostRead()[zero_design.GetMap()(0, 0)], 1.0_r,
              TestTol());
  EXPECT_LT(zero_design.HostRead()[zero_design.GetMap()(0, 1)], 1.0_r);

  auto symmetry = MakeNodalL2SphereSymmetryElement<real_t>(3, 1.0_r, 1.0_r);
  EXPECT_EQ(symmetry.GetGeometry().GetNDims(), 1);
  EXPECT_EQ(symmetry.GetNDims(), 1);
  EXPECT_EQ(symmetry.GetNDofs(), 3);
  EXPECT_EQ(symmetry.GetVolume().GetNPoints(), 3);
  const DMatrix<real_t>& symmetry_design =
      symmetry.GetApproximator().GetDesign();
  EXPECT_EQ(symmetry_design.GetExtent(0), 3);
  EXPECT_EQ(symmetry_design.GetExtent(1), 3);
  EXPECT_NEAR(symmetry_design.HostRead()[symmetry_design.GetMap()(0, 0)],
              1.0_r, TestTol());

  auto circle = MakeNodalL2CircleElement<real_t>(4, 1.0_r, 1.0_r);
  EXPECT_EQ(circle.GetGeometry().GetNDims(), 2);
  EXPECT_EQ(circle.GetNDims(), 1);
  EXPECT_EQ(circle.GetNDofs(), 4);
  EXPECT_EQ(circle.GetVolume().GetNPoints(), 4);

  const DMatrix<real_t>& circle_design =
      circle.GetApproximator().GetDesign();
  EXPECT_EQ(circle_design.GetExtent(0), 4);
  EXPECT_EQ(circle_design.GetExtent(1), 4);
  const auto& circle_design_map = circle_design.GetMap();
  EXPECT_NEAR(circle_design.HostRead()[circle_design_map(0, 0)], 1.0_r,
              TestTol());
  EXPECT_LT(circle_design.HostRead()[circle_design_map(0, 1)], 1.0_r);

  auto sphere = MakeNodalL2SphereElement<real_t>(6, 1.0_r, 1.0_r);
  EXPECT_EQ(sphere.GetGeometry().GetNDims(), 3);
  EXPECT_EQ(sphere.GetNDims(), 2);
  EXPECT_EQ(sphere.GetNDofs(), 6);
  EXPECT_EQ(sphere.GetVolume().GetNPoints(), 6);
  EXPECT_EQ(sphere.GetVolume().GetNodes().GetExtent(0), 2);

  const DMatrix<real_t>& sphere_design =
      sphere.GetApproximator().GetDesign();
  EXPECT_EQ(sphere_design.GetExtent(0), 6);
  EXPECT_EQ(sphere_design.GetExtent(1), 6);
  const auto& sphere_design_map = sphere_design.GetMap();
  EXPECT_NEAR(sphere_design.HostRead()[sphere_design_map(0, 0)], 1.0_r,
              TestTol());
}

TEST(FemElementTest, ValidationFailures) {
  LegendreBasis<real_t> basis(1);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  EXPECT_MDECPP_FAILURE(
      (void)approximator.Eval(MakeMatrix(2, 1, {0.0_r, 0.0_r}),
                              MakeMatrix(2, 1, {1.0_r, 0.0_r})));
  EXPECT_MDECPP_FAILURE(
      (void)approximator.Project(MakeMatrix(2, 1, {1.0_r, 0.0_r})));

  ElementIntegrationData<real_t> data;
  EXPECT_MDECPP_FAILURE(data.SetValues(basis));
  EXPECT_MDECPP_FAILURE(
      (void)LebedevRule<real_t>::SelectPointCountForPrecision(132));
  EXPECT_MDECPP_FAILURE((void)MakeModalL2ZeroSphereElement<real_t>(-1));
  EXPECT_MDECPP_FAILURE((void)MakeNodalL2ZeroSphereElement<real_t>(0.0_r));
  EXPECT_MDECPP_FAILURE(
      (void)MakeModalL2SphereSymmetryElement<real_t>(1, -1.0_r));
  EXPECT_MDECPP_FAILURE(
      (void)MakeNodalL2SphereSymmetryElement<real_t>(0));
  EXPECT_MDECPP_FAILURE((void)MakeModalL2SphereElement<real_t>(1, 1.0_r, 123));
  EXPECT_MDECPP_FAILURE((void)MakeNodalL2SphereElement<real_t>(123));
  EXPECT_MDECPP_FAILURE(
      (void)MakeHermiteL2OrthotopeElement<real_t>(1, 1, 0.0_r));
}

}  // namespace mdecpp
