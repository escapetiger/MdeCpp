// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: miniapps/advection/advection1d.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <algorithm>
#include <cmath>

#include "miniapps/physics_common.h"

namespace {

void StepPeriodicUpwind(mdecpp::DVector<mdecpp::real_t>& u,
                        mdecpp::real_t velocity, mdecpp::real_t dt,
                        mdecpp::real_t dx) {
  using mdecpp::real_t;
  const int n = u.GetSize();
  mdecpp::DVector<real_t> old(n);
  old = u;
  const real_t* src = old.HostRead();
  real_t* dst = u.HostReadWrite();
  const real_t c = velocity * dt / dx;
  for (int i = 0; i < n; ++i) {
    if (velocity >= real_t(0)) {
      const int im = mdecpp::miniapp::WrapIndex(i - 1, n);
      dst[i] = src[i] - c * (src[i] - src[im]);
    } else {
      const int ip = mdecpp::miniapp::WrapIndex(i + 1, n);
      dst[i] = src[i] - c * (src[ip] - src[i]);
    }
  }
}

mdecpp::DVector<mdecpp::real_t> ExactAdvection(
    const mdecpp::DVector<mdecpp::real_t>& x, mdecpp::real_t velocity,
    mdecpp::real_t time) {
  using mdecpp::real_t;
  mdecpp::DVector<real_t> result(x.GetSize());
  const real_t* x_data = x.HostRead();
  real_t* out = result.HostWrite();
  for (int i = 0; i < x.GetSize(); ++i) {
    const real_t x0 = mdecpp::miniapp::WrapUnit(x_data[i] - velocity * time);
    out[i] = std::sin(real_t(2) * mdecpp::miniapp::kPi * x0);
  }
  return result;
}

}  // namespace

int main(int argc, const char* argv[]) {
  using mdecpp::AdvectionSchemeBase;
  using mdecpp::OptionParser;
  using mdecpp::State;
  using mdecpp::Variable;
  using mdecpp::real_t;

  int n = 128;
  real_t final_time = real_t(0.2);
  real_t velocity = real_t(1);
  real_t cfl = real_t(0.45);

  OptionParser parser("Periodic first-order upwind advection");
  parser.AddOption<Variable<int>>("n", "resolution",
                                  "Number of periodic cells", n, &n);
  parser.AddOption<Variable<real_t>>("tf", "final-time", "Final time",
                                     final_time, &final_time);
  parser.AddOption<Variable<real_t>>("a", "velocity", "Advection velocity",
                                     velocity, &velocity);
  parser.AddOption<Variable<real_t>>("cfl", "cfl", "CFL number", cfl, &cfl);
  parser.Parse(argc, argv);

  n = std::max(8, n);
  cfl = std::min(std::max(cfl, real_t(1e-6)), real_t(0.95));
  if (std::abs(velocity) < real_t(1e-14)) velocity = real_t(1);

  mdecpp::miniapp::PrintReportHeader("Advection");
  AdvectionSchemeBase<State<real_t>> scheme;
  State<real_t> state;

  const real_t dx = real_t(1) / static_cast<real_t>(n);
  mdecpp::DVector<real_t> x = mdecpp::miniapp::CellCenters(n);
  mdecpp::DVector<real_t> u = ExactAdvection(x, velocity, real_t(0));

  real_t time = real_t(0);
  int n_steps = 0;
  while (time < final_time - real_t(1e-14)) {
    real_t dt = cfl * dx / std::abs(velocity);
    dt = std::min(dt, final_time - time);
    StepPeriodicUpwind(u, velocity, dt, dx);
    time += dt;
    ++n_steps;
  }

  state.SetDof("U", u);
  mdecpp::DVector<real_t> exact = ExactAdvection(x, velocity, final_time);
  mdecpp::miniapp::PrintErrorReport(
      n, final_time, mdecpp::miniapp::L2Error(u, exact, dx),
      mdecpp::miniapp::LinfError(u, exact));
  mdecpp::mout << "[R] steps      = " << n_steps << "\n";
  mdecpp::mout << "[R] bc_type    = "
               << scheme.GetConfig().GetConfig("bcType").AsString() << "\n";
  return 0;
}
