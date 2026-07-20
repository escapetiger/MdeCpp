// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: miniapps/radiation/radiation1d.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <algorithm>
#include <cmath>

#include "miniapps/physics_common.h"

namespace {

struct TwoStreamState {
  mdecpp::DVector<mdecpp::real_t> f_plus;
  mdecpp::DVector<mdecpp::real_t> f_minus;
};

TwoStreamState InitialTwoStream(const mdecpp::DVector<mdecpp::real_t>& x) {
  using mdecpp::real_t;
  TwoStreamState state;
  state.f_plus.SetShape(mdecpp::DShape<1>(x.GetSize()));
  state.f_minus.SetShape(mdecpp::DShape<1>(x.GetSize()));
  const real_t* x_data = x.HostRead();
  real_t* fp = state.f_plus.HostWrite();
  real_t* fm = state.f_minus.HostWrite();
  for (int i = 0; i < x.GetSize(); ++i) {
    const real_t rho =
        real_t(1) + real_t(0.2) *
                        std::cos(real_t(2) * mdecpp::miniapp::kPi * x_data[i]);
    fp[i] = rho;
    fm[i] = rho;
  }
  return state;
}

mdecpp::DVector<mdecpp::real_t> Density(const TwoStreamState& state) {
  using mdecpp::real_t;
  const int n = state.f_plus.GetSize();
  mdecpp::DVector<real_t> rho(n);
  const real_t* fp = state.f_plus.HostRead();
  const real_t* fm = state.f_minus.HostRead();
  real_t* out = rho.HostWrite();
  for (int i = 0; i < n; ++i) out[i] = real_t(0.5) * (fp[i] + fm[i]);
  return rho;
}

mdecpp::DVector<mdecpp::real_t> MicroFlux(const TwoStreamState& state) {
  using mdecpp::real_t;
  const int n = state.f_plus.GetSize();
  mdecpp::DVector<real_t> flux(n);
  const real_t* fp = state.f_plus.HostRead();
  const real_t* fm = state.f_minus.HostRead();
  real_t* out = flux.HostWrite();
  for (int i = 0; i < n; ++i) out[i] = real_t(0.5) * (fp[i] - fm[i]);
  return flux;
}

void StepTwoStream(TwoStreamState& state, mdecpp::real_t epsilon,
                   mdecpp::real_t dt, mdecpp::real_t dx) {
  using mdecpp::real_t;
  const int n = state.f_plus.GetSize();
  mdecpp::DVector<real_t> old_plus(n);
  mdecpp::DVector<real_t> old_minus(n);
  old_plus = state.f_plus;
  old_minus = state.f_minus;
  const real_t* fp0 = old_plus.HostRead();
  const real_t* fm0 = old_minus.HostRead();
  real_t* fp = state.f_plus.HostReadWrite();
  real_t* fm = state.f_minus.HostReadWrite();
  const real_t inv_eps = real_t(1) / epsilon;
  const real_t inv_eps2 = inv_eps * inv_eps;

  for (int i = 0; i < n; ++i) {
    const int im = mdecpp::miniapp::WrapIndex(i - 1, n);
    const int ip = mdecpp::miniapp::WrapIndex(i + 1, n);
    const real_t rho = real_t(0.5) * (fp0[i] + fm0[i]);
    const real_t transport_plus = -inv_eps * (fp0[i] - fp0[im]) / dx;
    const real_t transport_minus = inv_eps * (fm0[ip] - fm0[i]) / dx;
    fp[i] = fp0[i] + dt * (transport_plus + inv_eps2 * (rho - fp0[i]));
    fm[i] = fm0[i] + dt * (transport_minus + inv_eps2 * (rho - fm0[i]));
  }
}

}  // namespace

int main(int argc, const char* argv[]) {
  using mdecpp::OptionParser;
  using mdecpp::RadiationSchemeBase;
  using mdecpp::State;
  using mdecpp::Variable;
  using mdecpp::real_t;

  int n = 128;
  real_t final_time = real_t(0.05);
  real_t epsilon = real_t(1);
  real_t cfl = real_t(0.35);

  OptionParser parser("Two-stream linear radiation transport");
  parser.AddOption<Variable<int>>("n", "resolution",
                                  "Number of periodic cells", n, &n);
  parser.AddOption<Variable<real_t>>("tf", "final-time", "Final time",
                                     final_time, &final_time);
  parser.AddOption<Variable<real_t>>("eps", "epsilon",
                                     "Kinetic scaling parameter", epsilon,
                                     &epsilon);
  parser.AddOption<Variable<real_t>>("cfl", "cfl", "Stable CFL number", cfl,
                                     &cfl);
  parser.Parse(argc, argv);

  n = std::max(8, n);
  epsilon = std::max(epsilon, real_t(0.05));
  cfl = std::min(std::max(cfl, real_t(1e-6)), real_t(0.45));

  mdecpp::miniapp::PrintReportHeader("Radiation");
  RadiationSchemeBase<State<real_t>> scheme;
  State<real_t> state;
  const real_t dx = real_t(1) / static_cast<real_t>(n);
  mdecpp::DVector<real_t> x = mdecpp::miniapp::CellCenters(n);
  TwoStreamState fields = InitialTwoStream(x);

  real_t time = real_t(0);
  int n_steps = 0;
  while (time < final_time - real_t(1e-14)) {
    real_t dt = cfl * std::min(epsilon * dx, epsilon * epsilon);
    dt = std::min(dt, final_time - time);
    StepTwoStream(fields, epsilon, dt, dx);
    time += dt;
    ++n_steps;
  }

  mdecpp::DVector<real_t> rho = Density(fields);
  mdecpp::DVector<real_t> micro = MicroFlux(fields);
  state.SetDof("U", rho);
  state.SetDof("G", micro);

  real_t micro_energy = real_t(0);
  const real_t* g = micro.HostRead();
  for (int i = 0; i < micro.GetSize(); ++i) micro_energy += g[i] * g[i];
  micro_energy *= dx;

  mdecpp::miniapp::PrintDiagnosticReport(
      n, final_time, mdecpp::miniapp::Mass(rho, dx), micro_energy);
  mdecpp::mout << "[R] steps      = " << n_steps << "\n";
  mdecpp::mout << "[R] epsilon    = " << epsilon << "\n";
  mdecpp::mout << "[R] bc_type    = "
               << scheme.GetConfig().GetConfig("bcType").AsString() << "\n";
  return 0;
}
