// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/simulate/unit_test_simulate.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>

#include "common/common.h"
#include "fem/fem.h"
#include "functional/basis.h"
#include "geometry/orthotope.h"
#include "integrate/orthotope_rule.h"
#include "mesh/mesh.h"
#include "simulate/simulate.h"

namespace mdecpp {
namespace {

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

auto MakeUnitSpectralLineSpace(int max_degree) {
  auto element = MakeModalL2OrthotopeElement<real_t>(1, max_degree);
  return SpectralSpace<decltype(element)>(element);
}

class CountingMolScheme : public MolScheme<State<real_t>> {
 public:
  int initialized = 0;
  int pre_steps = 0;
  int steps = 0;
  int post_steps = 0;
  int finalized = 0;

  void Initialize(State<real_t>& state) override {
    ++initialized;
    state.SetDof("u", MakeMatrix(1, 1, {0.0_r}));
  }

  void PreStep(State<real_t>& state) override {
    ++pre_steps;
    (void)state;
  }

  void Step(State<real_t>& state) override {
    ++steps;
    DMatrix<real_t>& u = state.GetDof("u");
    u.HostReadWrite()[u.GetMap()(0, 0)] += 1.0_r;
  }

  void PostStep(State<real_t>& state) override {
    ++post_steps;
    (void)state;
  }

  void Finalize(State<real_t>& state) override {
    ++finalized;
    state.SetHistory("finalized", MakeMatrix(1, 1, {1.0_r}));
  }
};

}  // namespace

TEST(SimulateStateTest, StoresDofsCoefficientsAndHistory) {
  State<real_t> state;
  state.SetDof("u", MakeVector({1.0_r, 2.0_r}));
  state.SetCoefficient("alpha", MakeMatrix(1, 1, {3.0_r}));
  state.SetHistory("time", MakeVector({0.0_r, 0.5_r}));

  EXPECT_TRUE(state.HasDof("u"));
  EXPECT_TRUE(state.HasCoefficient("alpha"));
  EXPECT_TRUE(state.HasHistory("time"));
  EXPECT_EQ(state.GetNDofs(), 1);
  EXPECT_EQ(state.GetDof("u").GetExtent(0), 2);
  EXPECT_EQ(state.GetDofName(0), "u");
}

TEST(SimulateConfigTest, ParsesAndLoadsOptions) {
  EXPECT_TRUE(ConfigParser::ParseValue("true").AsBool());
  EXPECT_EQ(ConfigParser::ParseValue("42").AsInt(), 42);
  EXPECT_DOUBLE_EQ(ConfigParser::ParseValue("0.25").AsDouble(), 0.25);
  EXPECT_EQ(ConfigParser::ParseValue("be").AsString(), "be");

  const std::string filename = "simulate_config_test.ini";
  {
    std::ofstream output(filename);
    output << "# comments are ignored\n";
    output << "OPTION=verbose=2\n";
    output << "OPTION=tFinal=1.5\n";
  }

  ConfigParser config;
  config.AddConfig("verbose", ConfigValue(0), [](const ConfigValue& value) {
    return value.IsNumeric() && value.AsDouble() >= 0.0;
  });
  config.LoadFromFile(filename);

  EXPECT_EQ(config.GetConfig("verbose").AsInt(), 2);
  EXPECT_DOUBLE_EQ(config.GetConfig("tFinal").AsDouble(), 1.5);
  std::remove(filename.c_str());
}

TEST(SimulateSchemeTest, RunsMolLifecycle) {
  CountingMolScheme scheme;
  State<real_t> state;
  scheme.Run(state, 3);

  EXPECT_EQ(scheme.initialized, 1);
  EXPECT_EQ(scheme.pre_steps, 3);
  EXPECT_EQ(scheme.steps, 3);
  EXPECT_EQ(scheme.post_steps, 3);
  EXPECT_EQ(scheme.finalized, 1);
  EXPECT_EQ(state.GetDof("u").HostRead()[state.GetDof("u").GetMap()(0, 0)],
            3.0_r);
  EXPECT_TRUE(state.HasHistory("finalized"));
}

TEST(SimulateSchemeTest, MapsOdeIntegratorNames) {
  EXPECT_EQ(OdeIntegratorKindFromName("be"), OdeIntegratorKind::kBE);
  EXPECT_EQ(OdeIntegratorKindFromName("ssprk3"), OdeIntegratorKind::kSSPRK3);
  EXPECT_TRUE(IsFullyImplicit(OdeIntegratorKind::kBE));
  EXPECT_TRUE(IsBdf(OdeIntegratorKind::kBDF2));
  EXPECT_TRUE(IsDirk(OdeIntegratorKind::kSDIRK2));
  EXPECT_EQ(SplitIntegratorKindFromName("strang"),
            SplitIntegratorKind::kStrang);
}

TEST(SimulateDomainSchemeTest, ProvidesPhysicsDefaults) {
  PoissonSchemeBase<State<real_t>> poisson;
  EXPECT_EQ(poisson.GetConfig().GetConfig("eId").AsString(), "Poisson");
  EXPECT_EQ(poisson.GetConfig().GetConfig("bcType").AsString(), "periodic");

  const std::string filename = "simulate_domain_test.ini";
  {
    std::ofstream output(filename);
    output << "OPTION=bc=left\n";
  }
  poisson.Load(filename);
  EXPECT_EQ(poisson.GetConfig().GetConfig("bcType").AsString(), "dirichlet");
  std::remove(filename.c_str());

  AdvectionSchemeBase<State<real_t>> advection;
  EXPECT_DOUBLE_EQ(advection.GetConfig().GetConfig("cfl").AsDouble(), 0.5);
  EXPECT_TRUE(advection.GetConfig().GetConfig("advection").IsVector());

  DiffusionSchemeBase<State<real_t>> diffusion;
  EXPECT_TRUE(diffusion.GetConfig().GetConfig("diffusion").IsMatrix());

  RadiationSchemeBase<State<real_t>> radiation;
  EXPECT_DOUBLE_EQ(radiation.GetConfig().GetConfig("epsilon").AsDouble(), 1.0);

  VlasovSchemeBase<State<real_t>> vlasov;
  EXPECT_EQ(vlasov.GetConfig().GetConfig("eId").AsString(), "Vlasov");
}

TEST(SimulateKineticTest, ComputesGaussianHermiteMoments) {
  DVector<real_t> moments = ExpHerm<real_t>(3, 1.0_r, 1.0_r);
  const real_t* data = moments.HostRead();
  EXPECT_DOUBLE_EQ(data[0], 1.0_r);
  EXPECT_DOUBLE_EQ(data[1], 1.0_r);
  EXPECT_DOUBLE_EQ(data[2], 1.0_r / std::sqrt(2.0_r));
  EXPECT_DOUBLE_EQ(data[3], 1.0_r / std::sqrt(6.0_r));
}

TEST(SimulateKineticTest, InitializesHermiteStateAndDistributionShape) {
  auto x_space = MakeUnitModalLineSpace(2);
  auto v_space = MakeUnitSpectralLineSpace(1);
  HermiteState<decltype(x_space), decltype(v_space)> state(x_space, v_space);
  EXPECT_TRUE(state.HasDof("D"));
  EXPECT_TRUE(state.HasCoefficient("T0"));
  EXPECT_TRUE(state.HasHistory("totalEnergy"));
  EXPECT_EQ(state.GetNXDofs(), x_space.GetNGlobalDofs());
  EXPECT_EQ(state.GetNVDofs(), v_space.GetNDofs());

  state.SetDof("D", MakeMatrix(x_space.GetNGlobalDofs(), v_space.GetNDofs(),
                               {1.0_r, 0.0_r, 0.0_r, 0.0_r, 2.0_r, 0.0_r,
                                0.0_r, 0.0_r}));
  DMatrix<real_t> distribution =
      state.Distribution(MakeMatrix(1, 1, {0.0_r}),
                         MakeMatrix(1, 2, {-0.25_r, 0.25_r}));
  EXPECT_EQ(distribution.GetExtent(0), 2);
  EXPECT_EQ(distribution.GetExtent(1), 2);
}

TEST(SimulateKineticTest, InitializesMacroMicroStateAndScaling) {
  auto x_space = MakeUnitModalLineSpace(1);
  auto macro = MakeUnitSpectralLineSpace(0);
  auto micro = MakeUnitSpectralLineSpace(0);
  SumSpace<decltype(macro), decltype(micro)> v_space(macro, micro);
  MacroMicroState<decltype(x_space), decltype(v_space)> state(x_space,
                                                              v_space);

  EXPECT_TRUE(state.HasDof("U"));
  EXPECT_TRUE(state.HasDof("G"));
  EXPECT_EQ(state.GetNVMacroDofs(), 1);
  EXPECT_EQ(state.GetNVMicroDofs(), 1);

  state.SetDecomposition("diffusive");
  DVector<real_t> scaling = state.CalcScaling(0.5_r);
  const real_t* scale = scaling.HostRead();
  EXPECT_DOUBLE_EQ(scale[0], 1.0_r);
  EXPECT_DOUBLE_EQ(scale[1], 0.5_r);

  state.SetScaling(0.5_r);
  DVector<real_t> weights = state.GetVDisc().GetWeights();
  const real_t* weight = weights.HostRead();
  EXPECT_DOUBLE_EQ(weight[0], 1.0_r);
  EXPECT_DOUBLE_EQ(weight[1], 0.5_r);
}

}  // namespace mdecpp
