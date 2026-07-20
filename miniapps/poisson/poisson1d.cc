// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: miniapps/poisson/poisson1d.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <algorithm>
#include <cmath>

#include "miniapps/physics_common.h"

namespace {

mdecpp::DVector<mdecpp::real_t> SolveDirichletPoisson(int n) {
  using mdecpp::DMatrix;
  using mdecpp::DVector;
  using mdecpp::real_t;

  const real_t dx = real_t(1) / static_cast<real_t>(n + 1);
  DMatrix<real_t> A(n, n);
  DVector<real_t> b(n);
  A = real_t(0);
  real_t* a = A.HostReadWrite();
  real_t* rhs = b.HostWrite();
  const auto& map = A.GetMap();
  for (int i = 0; i < n; ++i) {
    const real_t x = static_cast<real_t>(i + 1) * dx;
    a[map(i, i)] = real_t(2) / (dx * dx);
    if (i > 0) a[map(i, i - 1)] = -real_t(1) / (dx * dx);
    if (i + 1 < n) a[map(i, i + 1)] = -real_t(1) / (dx * dx);
    rhs[i] = mdecpp::miniapp::kPi * mdecpp::miniapp::kPi *
             std::sin(mdecpp::miniapp::kPi * x);
  }
  return mdecpp::LinearSolve(A, b);
}

}  // namespace

int main(int argc, const char* argv[]) {
  using mdecpp::OptionParser;
  using mdecpp::PoissonSchemeBase;
  using mdecpp::State;
  using mdecpp::Variable;
  using mdecpp::miniapp::kPi;
  using mdecpp::real_t;

  int n = 64;
  OptionParser parser("Solve -u''=pi^2 sin(pi x), u(0)=u(1)=0");
  parser.AddOption<Variable<int>>("n", "resolution",
                                  "Number of interior grid points", n, &n);
  parser.Parse(argc, argv);
  n = std::max(4, n);

  mdecpp::miniapp::PrintReportHeader("Poisson");
  PoissonSchemeBase<State<real_t>> scheme;
  scheme.GetConfig().SetConfig("bcType", mdecpp::ConfigValue("dirichlet"));
  State<real_t> state;
  mdecpp::DVector<real_t> solution = SolveDirichletPoisson(n);
  state.SetDof("U", solution);

  const real_t dx = real_t(1) / static_cast<real_t>(n + 1);
  mdecpp::DVector<real_t> exact(n);
  real_t* exact_data = exact.HostWrite();
  for (int i = 0; i < n; ++i) {
    const real_t x = static_cast<real_t>(i + 1) * dx;
    exact_data[i] = std::sin(kPi * x);
  }

  mdecpp::miniapp::PrintErrorReport(
      n, real_t(0), mdecpp::miniapp::L2Error(solution, exact, dx),
      mdecpp::miniapp::LinfError(solution, exact));
  mdecpp::mout << "[R] bc_type    = "
               << scheme.GetConfig().GetConfig("bcType").AsString() << "\n";
  return 0;
}
