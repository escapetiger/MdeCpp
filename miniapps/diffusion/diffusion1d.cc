// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: miniapps/diffusion/diffusion1d.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <algorithm>
#include <cmath>

#include "miniapps/physics_common.h"

namespace {

void StepPeriodicDiffusion(mdecpp::DVector<mdecpp::real_t>& u,
                           mdecpp::real_t diffusivity, mdecpp::real_t dt,
                           mdecpp::real_t dx) {
  using mdecpp::real_t;
  const int n = u.GetSize();
  mdecpp::DVector<real_t> old(n);
  old = u;
  const real_t* src = old.HostRead();
  real_t* dst = u.HostReadWrite();
  const real_t scale = diffusivity * dt / (dx * dx);
  for (int i = 0; i < n; ++i) {
    const int im = mdecpp::miniapp::WrapIndex(i - 1, n);
    const int ip = mdecpp::miniapp::WrapIndex(i + 1, n);
    dst[i] = src[i] + scale * (src[im] - real_t(2) * src[i] + src[ip]);
  }
}

mdecpp::DVector<mdecpp::real_t> ExactDiffusion(
    const mdecpp::DVector<mdecpp::real_t>& x, mdecpp::real_t diffusivity,
    mdecpp::real_t time) {
  using mdecpp::real_t;
  mdecpp::DVector<real_t> result(x.GetSize());
  const real_t* x_data = x.HostRead();
  real_t* out = result.HostWrite();
  const real_t decay = std::exp(-diffusivity * real_t(4) *
                                mdecpp::miniapp::kPi *
                                mdecpp::miniapp::kPi * time);
  for (int i = 0; i < x.GetSize(); ++i) {
    out[i] = decay * std::sin(real_t(2) * mdecpp::miniapp::kPi * x_data[i]);
  }
  return result;
}

}  // namespace

int main(int argc, const char* argv[]) {
  using mdecpp::DiffusionSchemeBase;
  using mdecpp::OptionParser;
  using mdecpp::State;
  using mdecpp::Variable;
  using mdecpp::real_t;

  int n = 128;
  real_t final_time = real_t(0.01);
  real_t diffusivity = real_t(0.05);
  real_t cfl = real_t(0.45);

  OptionParser parser("Periodic explicit diffusion");
  parser.AddOption<Variable<int>>("n", "resolution",
                                  "Number of periodic cells", n, &n);
  parser.AddOption<Variable<real_t>>("tf", "final-time", "Final time",
                                     final_time, &final_time);
  parser.AddOption<Variable<real_t>>("nu", "diffusivity", "Diffusivity",
                                     diffusivity, &diffusivity);
  parser.AddOption<Variable<real_t>>("cfl", "cfl", "Parabolic CFL number",
                                     cfl, &cfl);
  parser.Parse(argc, argv);

  n = std::max(8, n);
  diffusivity = std::max(diffusivity, real_t(1e-12));
  cfl = std::min(std::max(cfl, real_t(1e-6)), real_t(0.49));

  mdecpp::miniapp::PrintReportHeader("Diffusion");
  DiffusionSchemeBase<State<real_t>> scheme;
  State<real_t> state;

  const real_t dx = real_t(1) / static_cast<real_t>(n);
  mdecpp::DVector<real_t> x = mdecpp::miniapp::CellCenters(n);
  mdecpp::DVector<real_t> u = ExactDiffusion(x, diffusivity, real_t(0));

  real_t time = real_t(0);
  int n_steps = 0;
  while (time < final_time - real_t(1e-14)) {
    real_t dt = cfl * dx * dx / diffusivity;
    dt = std::min(dt, final_time - time);
    StepPeriodicDiffusion(u, diffusivity, dt, dx);
    time += dt;
    ++n_steps;
  }

  state.SetDof("U", u);
  mdecpp::DVector<real_t> exact = ExactDiffusion(x, diffusivity, final_time);
  mdecpp::miniapp::PrintErrorReport(
      n, final_time, mdecpp::miniapp::L2Error(u, exact, dx),
      mdecpp::miniapp::LinfError(u, exact));
  mdecpp::mout << "[R] steps      = " << n_steps << "\n";
  mdecpp::mout << "[R] bc_type    = "
               << scheme.GetConfig().GetConfig("bcType").AsString() << "\n";
  return 0;
}
