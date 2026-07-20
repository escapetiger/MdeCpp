// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/odeint/unit_test_odeint.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include <cmath>

#include "common/common.h"
#include "odeint/odeint.h"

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
  EXPECT_EQ(static_cast<int>(values.size()), rows * cols);
  DMatrix<real_t> result(rows, cols);
  real_t* data = result.HostWrite();
  const auto& map = result.GetMap();
  int index = 0;
  for (real_t value : values) {
    const int row = index / cols;
    const int col = index % cols;
    data[map(row, col)] = value;
    ++index;
  }
  return result;
}

}  // namespace

TEST(OdeintTest, ForwardEulerStepsVectorStateWithOutputRhs) {
  FeIntegrator<real_t> integrator(1.0_r);
  integrator.SetInitialState(MakeVector({1.0_r, 2.0_r}));
  integrator.SetTimeStep(0.25_r);

  auto rhs = [](const DVector<real_t>&, real_t, DVector<real_t>& du) {
    real_t* data = du.HostWrite();
    data[0] = 2.0_r;
    data[1] = -4.0_r;
  };

  DVector<real_t> first = integrator.Step(rhs);
  EXPECT_NEAR(first.HostRead()[0], 1.5_r, TestTol());
  EXPECT_NEAR(first.HostRead()[1], 1.0_r, TestTol());
  EXPECT_NEAR(integrator.GetTime(), 0.25_r, TestTol());
  EXPECT_EQ(integrator.GetCount(), 2);

  DVector<real_t> second = integrator.Step(rhs, 0.5_r);
  EXPECT_NEAR(second.HostRead()[0], 2.5_r, TestTol());
  EXPECT_NEAR(second.HostRead()[1], -1.0_r, TestTol());
  EXPECT_NEAR(integrator.GetTime(), 0.75_r, TestTol());
}

TEST(OdeintTest, ForwardEulerSolvesExponentialGrowth) {
  FeIntegrator<real_t> integrator(1.0_r);
  auto rhs = [](const DVector<real_t>& u, real_t) {
    DVector<real_t> du(u.GetSize());
    du = u;
    return du;
  };

  DVector<real_t> final = integrator.Solve(rhs, MakeVector({1.0_r}), 0.1_r);
  EXPECT_NEAR(final.HostRead()[0], std::pow(1.1_r, 10), TestTol());
  EXPECT_TRUE(integrator.IsExhausted());
  EXPECT_NEAR(integrator.GetTime(), 1.0_r, TestTol());
}

TEST(OdeintTest, CustomStepperUsesTimelineAndCommitsHistory) {
  FeIntegrator<real_t> integrator(1.0_r);
  integrator.SetInitialState(MakeVector({1.0_r}));

  auto affine_step = [](const DVector<real_t>& u, real_t time, real_t dt,
                        DVector<real_t>& out) {
    out.HostWrite()[0] = u.HostRead()[0] + dt * (2.0_r + time);
  };

  DVector<real_t> first = integrator.StepCustom(affine_step, 0.25_r);
  EXPECT_NEAR(first.HostRead()[0], 1.5_r, TestTol());
  EXPECT_NEAR(integrator.GetTime(), 0.25_r, TestTol());
  EXPECT_EQ(integrator.GetCount(), 2);
  EXPECT_NEAR(integrator.GetStateHistory().HostRead()[0], 1.5_r,
              TestTol());

  auto state_doubling = [](const OdeIntegrator<real_t>& ode) {
    DVector<real_t> next(ode.GetState().GetSize());
    next.HostWrite()[0] = 2.0_r * ode.GetState().HostRead()[0];
    return next;
  };
  DVector<real_t> second = integrator.StepCustom(state_doubling, 0.25_r);
  EXPECT_NEAR(second.HostRead()[0], 3.0_r, TestTol());
}

TEST(OdeintTest, HeunIntegratesLinearTimeExactly) {
  HeunIntegrator<real_t> integrator(1.0_r);
  auto rhs = [](const DVector<real_t>& u, real_t t, DVector<real_t>& du) {
    (void)u;
    du.HostWrite()[0] = t;
  };

  DVector<real_t> final = integrator.Solve(rhs, MakeVector({0.0_r}), 0.5_r);
  EXPECT_NEAR(final.HostRead()[0], 0.5_r, TestTol());
  EXPECT_EQ(integrator.GetOrder(), 2);
  EXPECT_EQ(integrator.GetNStages(), 2);
}

TEST(OdeintTest, CustomStepperSolveLoopsUntilFinalTime) {
  FeIntegrator<real_t> integrator(1.0_r);
  auto add_one = [](const DVector<real_t>& u, real_t, real_t dt) {
    DVector<real_t> next(u.GetSize());
    next.HostWrite()[0] = u.HostRead()[0] + dt;
    return next;
  };

  DVector<real_t> final =
      integrator.SolveCustom(add_one, MakeVector({0.0_r}), 0.25_r);
  EXPECT_NEAR(final.HostRead()[0], 1.0_r, TestTol());
  EXPECT_TRUE(integrator.IsExhausted());
}

TEST(OdeintTest, ExplicitMidpointIntegratesLinearTimeExactly) {
  EmpIntegrator<real_t> integrator(1.0_r);
  auto rhs = [](const DVector<real_t>& u, real_t t, DVector<real_t>& du) {
    (void)u;
    du.HostWrite()[0] = t;
  };

  DVector<real_t> final = integrator.Solve(rhs, MakeVector({0.0_r}), 0.5_r);
  EXPECT_NEAR(final.HostRead()[0], 0.5_r, TestTol());
  EXPECT_EQ(integrator.GetOrder(), 2);
  EXPECT_EQ(integrator.GetNStages(), 2);
  EXPECT_NEAR(integrator.GetA().HostRead()[integrator.GetA().GetMap()(1, 0)],
              0.5_r, TestTol());
  EXPECT_NEAR(integrator.GetB().HostRead()[1], 1.0_r, TestTol());
}

TEST(OdeintTest, RungeKutta4ApproximatesExponentialAccurately) {
  Exrk4Integrator<real_t> integrator(1.0_r);
  auto rhs = [](const DVector<real_t>& u, real_t) {
    DVector<real_t> du(u.GetSize());
    du = u;
    return du;
  };

  DVector<real_t> final = integrator.Solve(rhs, MakeVector({1.0_r}), 0.1_r);
#ifdef MDECPP_USE_DOUBLE
  const real_t tol = 3e-6_r;
#else
  const real_t tol = 1e-4_r;
#endif
  EXPECT_NEAR(final.HostRead()[0], std::exp(1.0_r), tol);
  EXPECT_EQ(integrator.GetOrder(), 4);
  EXPECT_EQ(integrator.GetNStages(), 4);
}

TEST(OdeintTest, ExplicitRungeKuttaSolvesLinearMassSourceSystem) {
  FeIntegrator<real_t> fe(1.0_r);
  fe.SetInitialState(MakeVector({1.0_r}));
  DVector<real_t> first = fe.StepLinear(MakeMatrix(1, 1, {0.0_r}),
                                        MakeMatrix(1, 1, {2.0_r}),
                                        MakeVector({4.0_r}), 0.25_r);
  EXPECT_NEAR(first.HostRead()[0], 1.5_r, TestTol());

  HeunIntegrator<real_t> heun(1.0_r);
  DVector<real_t> constant = heun.SolveLinear(
      MakeMatrix(1, 1, {0.0_r}), MakeVector({2.0_r}),
      MakeVector({0.0_r}), 0.25_r);
  EXPECT_NEAR(constant.HostRead()[0], 2.0_r, TestTol());

  Exrk4Integrator<real_t> rk4(1.0_r);
  DVector<real_t> exponential =
      rk4.SolveLinear(MakeMatrix(1, 1, {1.0_r}), MakeVector({1.0_r}),
                      0.1_r);
#ifdef MDECPP_USE_DOUBLE
  const real_t tol = 3e-6_r;
#else
  const real_t tol = 1e-4_r;
#endif
  EXPECT_NEAR(exponential.HostRead()[0], std::exp(1.0_r), tol);
}

TEST(OdeintTest, ExplicitRungeKuttaEvaluatesCallableLinearSources) {
  Exrk4Integrator<real_t> rk4(1.0_r);
  DMatrix<real_t> zero_linear = MakeMatrix(1, 1, {0.0_r});

  auto source = [](real_t time) {
    DVector<real_t> values(1);
    values.HostWrite()[0] = time;
    return values;
  };
  DVector<real_t> final =
      rk4.SolveLinearWithSource(zero_linear, source, MakeVector({0.0_r}),
                                0.25_r);
  EXPECT_NEAR(final.HostRead()[0], 0.5_r, TestTol());

  FeIntegrator<real_t> fe(1.0_r);
  fe.SetInitialState(MakeVector({0.0_r}));
  auto output_source = [](real_t, DVector<real_t>& values) {
    values.SetShape(DShape<1>(1));
    values.HostWrite()[0] = 4.0_r;
  };
  DVector<real_t> first = fe.StepLinearWithSource(
      zero_linear, MakeMatrix(1, 1, {2.0_r}), output_source, 0.25_r);
  EXPECT_NEAR(first.HostRead()[0], 0.5_r, TestTol());
}

TEST(OdeintTest, MatrixExpHandlesDiagonalAndNilpotentMatrices) {
  DMatrix<real_t> diagonal =
      MatrixExp(MakeMatrix(2, 2, {1.0_r, 0.0_r, 0.0_r, -1.0_r}));
  EXPECT_NEAR(diagonal.HostRead()[diagonal.GetMap()(0, 0)],
              std::exp(1.0_r), TestTol());
  EXPECT_NEAR(diagonal.HostRead()[diagonal.GetMap()(1, 1)],
              std::exp(-1.0_r), TestTol());
  EXPECT_NEAR(diagonal.HostRead()[diagonal.GetMap()(0, 1)], 0.0_r,
              TestTol());

  DMatrix<real_t> nilpotent =
      MatrixExp(MakeMatrix(2, 2, {0.0_r, 1.0_r, 0.0_r, 0.0_r}));
  EXPECT_NEAR(nilpotent.HostRead()[nilpotent.GetMap()(0, 0)], 1.0_r,
              TestTol());
  EXPECT_NEAR(nilpotent.HostRead()[nilpotent.GetMap()(0, 1)], 1.0_r,
              TestTol());
  EXPECT_NEAR(nilpotent.HostRead()[nilpotent.GetMap()(1, 0)], 0.0_r,
              TestTol());
  EXPECT_NEAR(nilpotent.HostRead()[nilpotent.GetMap()(1, 1)], 1.0_r,
              TestTol());
}

TEST(OdeintTest, ExpSeqMatchesScalarPhiFunctions) {
  DTensor<real_t, 3> sequence = ExpSeq(MakeMatrix(1, 1, {1.0_r}), 3);
  DMatrix<real_t> phi0 = ExpSeqTerm(sequence, 0);
  DMatrix<real_t> phi1 = ExpSeqTerm(sequence, 1);
  DMatrix<real_t> phi2 = ExpSeqTerm(sequence, 2);
  DMatrix<real_t> phi3 = ExpSeqTerm(sequence, 3);
  const real_t e = std::exp(1.0_r);

  EXPECT_EQ(sequence.GetExtent(0), 1);
  EXPECT_EQ(sequence.GetExtent(2), 4);
  EXPECT_NEAR(phi0.HostRead()[0], e, TestTol());
  EXPECT_NEAR(phi1.HostRead()[0], e - 1.0_r, TestTol());
  EXPECT_NEAR(phi2.HostRead()[0], e - 2.0_r, TestTol());
  EXPECT_NEAR(phi3.HostRead()[0], e - 2.5_r, TestTol());
}

TEST(OdeintTest, ExpSeqUsesSeriesForSingularMatrices) {
  DTensor<real_t, 3> sequence =
      ExpSeq(MakeMatrix(2, 2, {0.0_r, 1.0_r, 0.0_r, 0.0_r}), 2);
  DMatrix<real_t> phi0 = ExpSeqTerm(sequence, 0);
  DMatrix<real_t> phi1 = ExpSeqTerm(sequence, 1);
  DMatrix<real_t> phi2 = ExpSeqTerm(sequence, 2);

  EXPECT_NEAR(phi0.HostRead()[phi0.GetMap()(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(phi0.HostRead()[phi0.GetMap()(0, 1)], 1.0_r, TestTol());
  EXPECT_NEAR(phi1.HostRead()[phi1.GetMap()(0, 0)], 1.0_r, TestTol());
  EXPECT_NEAR(phi1.HostRead()[phi1.GetMap()(0, 1)], 0.5_r, TestTol());
  EXPECT_NEAR(phi2.HostRead()[phi2.GetMap()(0, 0)], 0.5_r, TestTol());
  EXPECT_NEAR(phi2.HostRead()[phi2.GetMap()(0, 1)], 1.0_r / 6.0_r,
              TestTol());
}

TEST(OdeintTest, SsprkCoefficientsMatchLegacyTables) {
  Ssprk2Integrator<real_t> ssprk2(1.0_r);
  EXPECT_EQ(ssprk2.GetOrder(), 2);
  EXPECT_EQ(ssprk2.GetNStages(), 2);
  EXPECT_NEAR(ssprk2.GetA().HostRead()[ssprk2.GetA().GetMap()(1, 0)],
              1.0_r, TestTol());
  EXPECT_NEAR(ssprk2.GetB().HostRead()[0], 0.5_r, TestTol());
  EXPECT_NEAR(ssprk2.GetB().HostRead()[1], 0.5_r, TestTol());

  Ssprk3Integrator<real_t> ssprk3(1.0_r);
  EXPECT_EQ(ssprk3.GetOrder(), 3);
  EXPECT_EQ(ssprk3.GetNStages(), 3);
  EXPECT_NEAR(ssprk3.GetC().HostRead()[2], 0.5_r, TestTol());
  EXPECT_NEAR(ssprk3.GetA().HostRead()[ssprk3.GetA().GetMap()(2, 0)],
              0.25_r, TestTol());
  EXPECT_NEAR(ssprk3.GetA().HostRead()[ssprk3.GetA().GetMap()(2, 1)],
              0.25_r, TestTol());
  EXPECT_NEAR(ssprk3.GetB().HostRead()[2], 2.0_r / 3.0_r, TestTol());
}

TEST(OdeintTest, BackwardEulerSolvesLinearDecay) {
  BeIntegrator<real_t> integrator(1.0_r);
  DMatrix<real_t> linear = MakeMatrix(1, 1, {-1.0_r});

  DVector<real_t> final =
      integrator.SolveLinear(linear, MakeVector({1.0_r}), 0.1_r);
  EXPECT_NEAR(final.HostRead()[0], std::pow(1.0_r / 1.1_r, 10),
              TestTol());
  EXPECT_TRUE(integrator.IsExhausted());
  EXPECT_EQ(integrator.GetOrder(), 1);
}

TEST(OdeintTest, BackwardEulerUsesMassAndSource) {
  BeIntegrator<real_t> integrator(1.0_r);
  integrator.SetInitialState(MakeVector({0.0_r}));

  DMatrix<real_t> mass = MakeMatrix(1, 1, {2.0_r});
  DMatrix<real_t> linear = MakeMatrix(1, 1, {-2.0_r});
  DVector<real_t> source = MakeVector({2.0_r});

  DVector<real_t> next = integrator.StepLinear(linear, mass, source, 0.5_r);
  EXPECT_NEAR(next.HostRead()[0], 1.0_r / 3.0_r, TestTol());

  BeIntegrator<real_t> solver(0.5_r);
  DVector<real_t> final =
      solver.SolveLinear(linear, mass, source, MakeVector({0.0_r}), 0.5_r);
  EXPECT_NEAR(final.HostRead()[0], 1.0_r / 3.0_r, TestTol());

  BeIntegrator<real_t> timed(1.0_r);
  auto ramp = [](real_t time, DVector<real_t>& values) {
    values.SetShape(DShape<1>(1));
    values.HostWrite()[0] = time;
  };
  DVector<real_t> ramp_final = timed.SolveLinearWithSource(
      MakeMatrix(1, 1, {0.0_r}), ramp, MakeVector({0.0_r}), 0.5_r);
  EXPECT_NEAR(ramp_final.HostRead()[0], 0.75_r, TestTol());
}

TEST(OdeintTest, BdfAugmentedLinearStepEnforcesConstraint) {
  BeIntegrator<real_t> be(1.0_r);
  be.SetInitialState(MakeVector({0.0_r}));
  be.SetTimeStep(1.0_r);

  auto [state, multiplier] = be.StepLinearAugmented(
      MakeMatrix(1, 1, {0.0_r}), MakeMatrix(1, 1, {1.0_r}),
      MakeMatrix(1, 1, {1.0_r}), MakeMatrix(1, 1, {0.0_r}),
      MakeVector({1.0_r}));

  EXPECT_NEAR(state.HostRead()[0], 1.0_r, TestTol());
  EXPECT_NEAR(multiplier.HostRead()[0], 1.0_r, TestTol());
  EXPECT_NEAR(be.GetState().HostRead()[0], 1.0_r, TestTol());
}

TEST(OdeintTest, BdfAugmentedSolveReturnsFinalStateAndAuxiliary) {
  BeIntegrator<real_t> be(1.0_r);

  auto [state, multiplier] = be.SolveLinearAugmented(
      MakeMatrix(1, 1, {0.0_r}), MakeMatrix(1, 1, {1.0_r}),
      MakeMatrix(1, 1, {1.0_r}), MakeMatrix(1, 1, {0.0_r}),
      MakeVector({1.0_r}), MakeVector({0.0_r}), 0.5_r);

  EXPECT_NEAR(state.HostRead()[0], 1.0_r, TestTol());
  EXPECT_NEAR(multiplier.HostRead()[0], 0.0_r, TestTol());
  EXPECT_TRUE(be.IsExhausted());
  EXPECT_NEAR(be.GetState().HostRead()[0], 1.0_r, TestTol());
}

TEST(OdeintTest, ImplicitMidpointSolvesLinearScalar) {
  ImpIntegrator<real_t> integrator(0.5_r);
  DMatrix<real_t> linear = MakeMatrix(1, 1, {1.0_r});

  DVector<real_t> final =
      integrator.SolveLinear(linear, MakeVector({1.0_r}), 0.5_r);
  EXPECT_NEAR(final.HostRead()[0], 5.0_r / 3.0_r, TestTol());
  EXPECT_EQ(integrator.GetOrder(), 2);
  EXPECT_EQ(integrator.GetNStages(), 1);
}

TEST(OdeintTest, DirkCoefficientsMatchLegacyTables) {
  Sdirk2Integrator<real_t> sdirk2(1.0_r);
  const real_t gamma2 = 1.0_r - Sqrt(2.0_r) / 2.0_r;
  EXPECT_NEAR(sdirk2.GetC().HostRead()[0], gamma2, TestTol());
  EXPECT_NEAR(sdirk2.GetA().HostRead()[sdirk2.GetA().GetMap()(1, 0)],
              1.0_r - gamma2, TestTol());
  EXPECT_NEAR(sdirk2.GetB().HostRead()[1], gamma2, TestTol());

  Esdirk3Integrator<real_t> esdirk3(1.0_r);
  const real_t gamma3 = (3.0_r + Sqrt(3.0_r)) / 6.0_r;
  EXPECT_NEAR(esdirk3.GetC().HostRead()[0], 0.0_r, TestTol());
  EXPECT_NEAR(esdirk3.GetC().HostRead()[1], 2.0_r * gamma3, TestTol());
  EXPECT_NEAR(esdirk3.GetA().HostRead()[esdirk3.GetA().GetMap()(0, 0)],
              0.0_r, TestTol());
  EXPECT_NEAR(esdirk3.GetA().HostRead()[esdirk3.GetA().GetMap()(1, 1)],
              gamma3, TestTol());

  Sdirk4Integrator<real_t> sdirk4(1.0_r);
  EXPECT_EQ(sdirk4.GetOrder(), 4);
  EXPECT_EQ(sdirk4.GetNStages(), 5);
  EXPECT_NEAR(sdirk4.GetB().HostRead()[0], 25.0_r / 24.0_r, TestTol());
  EXPECT_NEAR(sdirk4.GetB().HostRead()[3], -85.0_r / 12.0_r, TestTol());
}

TEST(OdeintTest, Bdf2VariableStepCoefficientsAndStateHistory) {
  Bdf2Integrator<real_t> integrator(1.0_r);
  integrator.SetInitialState(MakeVector({0.0_r}));

  DMatrix<real_t> zero_linear = MakeMatrix(1, 1, {0.0_r});
  DVector<real_t> source = MakeVector({1.0_r});

  DVector<real_t> first = integrator.StepLinear(zero_linear, source, 0.25_r);
  EXPECT_NEAR(first.HostRead()[0], 0.25_r, TestTol());
  EXPECT_EQ(integrator.GetNStoredStates(), 2);

  integrator.SetTimeStep(0.5_r);
  EXPECT_NEAR(integrator.GetAlpha().HostRead()[0], -1.8_r, TestTol());
  EXPECT_NEAR(integrator.GetAlpha().HostRead()[1], 0.8_r, TestTol());
  EXPECT_NEAR(integrator.GetBeta(), 0.6_r, TestTol());

  DVector<real_t> second = integrator.StepLinear(zero_linear, source);
  EXPECT_NEAR(second.HostRead()[0], 0.75_r, TestTol());

  const DMatrix<real_t>& history = integrator.GetStateHistory();
  EXPECT_NEAR(history.HostRead()[history.GetMap()(0, 0)], 0.75_r, TestTol());
  EXPECT_NEAR(history.HostRead()[history.GetMap()(0, 1)], 0.25_r, TestTol());
}

TEST(OdeintTest, BdfSolveLinearSupportsMassAndSource) {
  Bdf2Integrator<real_t> integrator(0.5_r);
  DMatrix<real_t> zero_linear = MakeMatrix(1, 1, {0.0_r});
  DMatrix<real_t> mass = MakeMatrix(1, 1, {2.0_r});
  DVector<real_t> source = MakeVector({2.0_r});

  DVector<real_t> final = integrator.SolveLinear(
      zero_linear, mass, source, MakeVector({0.0_r}), 0.25_r);
  EXPECT_NEAR(final.HostRead()[0], 0.5_r, TestTol());

  Bdf2Integrator<real_t> callable(0.5_r);
  auto source_function = [](real_t) {
    DVector<real_t> values(1);
    values.HostWrite()[0] = 2.0_r;
    return values;
  };
  DVector<real_t> callable_final = callable.SolveLinearWithSource(
      zero_linear, mass, source_function, MakeVector({0.0_r}), 0.25_r);
  EXPECT_NEAR(callable_final.HostRead()[0], 0.5_r, TestTol());
}

TEST(OdeintTest, Bdf3ReducesOrderUntilEnoughHistory) {
  Bdf3Integrator<real_t> integrator(1.0_r);
  integrator.SetInitialState(MakeVector({0.0_r}));

  DMatrix<real_t> zero_linear = MakeMatrix(1, 1, {0.0_r});
  DVector<real_t> source = MakeVector({1.0_r});

  EXPECT_NEAR(integrator.StepLinear(zero_linear, source, 0.25_r).HostRead()[0],
              0.25_r, TestTol());
  integrator.SetTimeStep(0.25_r);
  EXPECT_NEAR(integrator.GetAlpha().HostRead()[0], -4.0_r / 3.0_r,
              TestTol());
  EXPECT_NEAR(integrator.GetAlpha().HostRead()[1], 1.0_r / 3.0_r,
              TestTol());
  EXPECT_NEAR(integrator.GetBeta(), 2.0_r / 3.0_r, TestTol());

  EXPECT_NEAR(integrator.StepLinear(zero_linear, source).HostRead()[0],
              0.5_r, TestTol());
  integrator.SetTimeStep(0.25_r);
  EXPECT_NEAR(integrator.GetAlpha().HostRead()[0], -18.0_r / 11.0_r,
              TestTol());
  EXPECT_NEAR(integrator.GetAlpha().HostRead()[1], 9.0_r / 11.0_r,
              TestTol());
  EXPECT_NEAR(integrator.GetAlpha().HostRead()[2], -2.0_r / 11.0_r,
              TestTol());
  EXPECT_NEAR(integrator.GetBeta(), 6.0_r / 11.0_r, TestTol());
}

TEST(OdeintTest, ArsCoefficientsMatchLegacyTables) {
  Ars111Integrator<real_t> ars111(1.0_r);
  EXPECT_EQ(ars111.GetOrder(), 1);
  EXPECT_EQ(ars111.GetNStages(), 2);
  EXPECT_NEAR(ars111.GetAE().HostRead()[ars111.GetAE().GetMap()(1, 0)],
              1.0_r, TestTol());
  EXPECT_NEAR(ars111.GetAI().HostRead()[ars111.GetAI().GetMap()(0, 0)],
              1.0_r, TestTol());

  Ars222Integrator<real_t> ars222(1.0_r);
  const real_t gamma = 1.0_r - Sqrt(2.0_r) / 2.0_r;
  const real_t delta = 1.0_r - 1.0_r / (2.0_r * gamma);
  EXPECT_EQ(ars222.GetOrder(), 2);
  EXPECT_NEAR(ars222.GetC().HostRead()[1], gamma, TestTol());
  EXPECT_NEAR(ars222.GetAE().HostRead()[ars222.GetAE().GetMap()(2, 0)],
              delta, TestTol());
  EXPECT_NEAR(ars222.GetBI().HostRead()[0], 1.0_r - gamma, TestTol());

  Ars443Integrator<real_t> ars443(1.0_r);
  EXPECT_EQ(ars443.GetOrder(), 3);
  EXPECT_EQ(ars443.GetNStages(), 5);
  EXPECT_NEAR(ars443.GetBE().HostRead()[1], 7.0_r / 4.0_r, TestTol());
  EXPECT_NEAR(ars443.GetBI().HostRead()[1], -3.0_r / 2.0_r, TestTol());
  EXPECT_NEAR(ars443.GetAI().HostRead()[ars443.GetAI().GetMap()(3, 3)],
              0.5_r, TestTol());
}

TEST(OdeintTest, Ars111CombinesExplicitAndImplicitParts) {
  Ars111Integrator<real_t> integrator(0.1_r);
  integrator.SetInitialState(MakeVector({1.0_r}));

  DMatrix<real_t> implicit_linear = MakeMatrix(1, 1, {-2.0_r});
  auto explicit_rhs = [](const DVector<real_t>& u, real_t) {
    DVector<real_t> result(u.GetSize());
    result.HostWrite()[0] = 3.0_r * u.HostRead()[0];
    return result;
  };

  DVector<real_t> next =
      integrator.Step(implicit_linear, explicit_rhs, 0.1_r);
  EXPECT_NEAR(next.HostRead()[0], 13.0_r / 12.0_r, TestTol());
  EXPECT_TRUE(integrator.IsExhausted());
}

TEST(OdeintTest, ImexSupportsCallableImplicitSources) {
  Ars111Integrator<real_t> integrator(1.0_r);
  DMatrix<real_t> zero_linear = MakeMatrix(1, 1, {0.0_r});
  auto implicit_source = [](real_t time) {
    DVector<real_t> values(1);
    values.HostWrite()[0] = time;
    return values;
  };
  auto explicit_zero = [](const DVector<real_t>& u, real_t,
                          DVector<real_t>& out) {
    (void)u;
    out = 0.0_r;
  };

  DVector<real_t> final = integrator.SolveWithImplicitSource(
      zero_linear, implicit_source, explicit_zero, MakeVector({0.0_r}),
      0.5_r);
  EXPECT_NEAR(final.HostRead()[0], 0.75_r, TestTol());
}

TEST(OdeintTest, Ars222ReducesToExplicitConstantRhsWhenImplicitPartIsZero) {
  Ars222Integrator<real_t> integrator(1.0_r);
  DMatrix<real_t> zero_linear = MakeMatrix(1, 1, {0.0_r});
  auto explicit_rhs = [](const DVector<real_t>& u, real_t,
                         DVector<real_t>& out) {
    (void)u;
    out.HostWrite()[0] = 2.0_r;
  };

  DVector<real_t> final =
      integrator.Solve(zero_linear, explicit_rhs, MakeVector({0.0_r}), 0.25_r);
  EXPECT_NEAR(final.HostRead()[0], 2.0_r, TestTol());
}

TEST(OdeintTest, LieTrotterAndStrangApplySplitFactors) {
  auto shift = [](const DVector<real_t>& u, real_t, real_t dt) {
    DVector<real_t> result(u.GetSize());
    result.HostWrite()[0] = u.HostRead()[0] + dt;
    return result;
  };
  auto scale = [](const DVector<real_t>& u, real_t, real_t,
                  DVector<real_t>& out) {
    out.HostWrite()[0] = 2.0_r * u.HostRead()[0];
  };

  LieTrotterIntegrator<real_t> lie(1.0_r);
  lie.SetInitialState(MakeVector({1.0_r}));
  DVector<real_t> lie_next = lie.StepWithTimeStep(0.5_r, shift, scale);
  EXPECT_NEAR(lie_next.HostRead()[0], 3.0_r, TestTol());

  StrangIntegrator<real_t> strang(1.0_r);
  strang.SetInitialState(MakeVector({1.0_r}));
  DVector<real_t> strang_next = strang.StepWithTimeStep(0.5_r, shift, scale);
  EXPECT_NEAR(strang_next.HostRead()[0], 2.75_r, TestTol());
}

TEST(OdeintTest, ValidationFailures) {
  EXPECT_MDECPP_FAILURE((void)FeIntegrator<real_t>(-1.0_r));

  FeIntegrator<real_t> integrator(1.0_r);
  auto rhs = [](const DVector<real_t>& u, real_t) {
    DVector<real_t> du(u.GetSize());
    du = u;
    return du;
  };
  EXPECT_MDECPP_FAILURE((void)integrator.Step(rhs));
  EXPECT_MDECPP_FAILURE(integrator.SetInitialState(DVector<real_t>(0)));
  integrator.SetInitialState(MakeVector({1.0_r}));
  EXPECT_MDECPP_FAILURE(integrator.SetTimeStep(0.0_r));

  auto wrong_rhs = [](const DVector<real_t>&, real_t) {
    return DVector<real_t>(2);
  };
  EXPECT_MDECPP_FAILURE((void)integrator.Step(wrong_rhs, 0.1_r));
  EXPECT_MDECPP_FAILURE(
      (void)integrator.StepLinear(MakeMatrix(2, 2, {1.0_r, 0.0_r, 0.0_r,
                                                    1.0_r}),
                                  0.1_r));

  BeIntegrator<real_t> implicit(1.0_r);
  implicit.SetInitialState(MakeVector({1.0_r}));
  EXPECT_MDECPP_FAILURE(
      (void)implicit.StepLinear(MakeMatrix(2, 2, {1.0_r, 0.0_r, 0.0_r,
                                                  1.0_r}),
                                0.1_r));

  EXPECT_MDECPP_FAILURE((void)ExpSeq(MakeMatrix(1, 1, {1.0_r}), -1));
  EXPECT_MDECPP_FAILURE((void)ExpSeq(MakeMatrix(1, 2, {1.0_r, 2.0_r}), 1));
  DTensor<real_t, 3> sequence = ExpSeq(MakeMatrix(1, 1, {1.0_r}), 0);
  EXPECT_MDECPP_FAILURE((void)ExpSeqTerm(sequence, 1));
}

}  // namespace mdecpp
