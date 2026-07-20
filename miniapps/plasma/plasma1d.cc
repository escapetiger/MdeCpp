// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: miniapps/plasma/plasma1d.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <algorithm>
#include <cmath>
#include <complex>

#include "miniapps/physics_common.h"

namespace {

mdecpp::DVector<mdecpp::real_t> VelocityCenters(int n,
                                                mdecpp::real_t vmax) {
  using mdecpp::real_t;
  mdecpp::DVector<real_t> v(n);
  real_t* data = v.HostWrite();
  const real_t dv = real_t(2) * vmax / static_cast<real_t>(n);
  for (int i = 0; i < n; ++i) {
    data[i] = -vmax + (static_cast<real_t>(i) + real_t(0.5)) * dv;
  }
  return v;
}

mdecpp::DMatrix<mdecpp::real_t> InitialDistribution(
    const mdecpp::DVector<mdecpp::real_t>& x,
    const mdecpp::DVector<mdecpp::real_t>& v, mdecpp::real_t alpha) {
  using mdecpp::real_t;
  const int nx = x.GetSize();
  const int nv = v.GetSize();
  mdecpp::DMatrix<real_t> f(nv, nx);
  const real_t* x_data = x.HostRead();
  const real_t* v_data = v.HostRead();
  real_t* out = f.HostWrite();
  const auto& map = f.GetMap();
  const real_t normalizer = real_t(1) / std::sqrt(real_t(2) *
                                                 mdecpp::miniapp::kPi);
  for (int j = 0; j < nx; ++j) {
    const real_t perturb =
        real_t(1) + alpha *
                        std::cos(real_t(2) * mdecpp::miniapp::kPi * x_data[j]);
    for (int i = 0; i < nv; ++i) {
      const real_t maxwellian =
          normalizer * std::exp(-real_t(0.5) * v_data[i] * v_data[i]);
      out[map(i, j)] = maxwellian * perturb;
    }
  }
  return f;
}

mdecpp::DVector<mdecpp::real_t> Density(
    const mdecpp::DMatrix<mdecpp::real_t>& f, mdecpp::real_t dv) {
  using mdecpp::real_t;
  const int nv = f.GetExtent(0);
  const int nx = f.GetExtent(1);
  mdecpp::DVector<real_t> rho(nx);
  const real_t* data = f.HostRead();
  const auto& map = f.GetMap();
  real_t* out = rho.HostWrite();
  for (int j = 0; j < nx; ++j) {
    real_t value = real_t(0);
    for (int i = 0; i < nv; ++i) value += data[map(i, j)];
    out[j] = dv * value;
  }
  return rho;
}

mdecpp::DVector<mdecpp::real_t> ElectricField(
    const mdecpp::DVector<mdecpp::real_t>& rho) {
  using Complex = std::complex<mdecpp::real_t>;
  using mdecpp::real_t;
  const int n = rho.GetSize();
  const real_t* density = rho.HostRead();
  real_t mean = real_t(0);
  for (int j = 0; j < n; ++j) mean += density[j];
  mean /= static_cast<real_t>(n);

  mdecpp::DVector<real_t> electric(n);
  electric = real_t(0);
  real_t* e = electric.HostReadWrite();
  for (int k = 1; k < n; ++k) {
    const int signed_k = k <= n / 2 ? k : k - n;
    const real_t wave = real_t(2) * mdecpp::miniapp::kPi *
                        static_cast<real_t>(signed_k);
    Complex rho_hat(0, 0);
    for (int j = 0; j < n; ++j) {
      const real_t theta =
          -real_t(2) * mdecpp::miniapp::kPi * static_cast<real_t>(k * j) /
          static_cast<real_t>(n);
      rho_hat += (density[j] - mean) * Complex(std::cos(theta),
                                               std::sin(theta));
    }
    rho_hat /= static_cast<real_t>(n);
    const Complex e_hat = Complex(0, -1) * rho_hat / wave;
    for (int j = 0; j < n; ++j) {
      const real_t theta =
          real_t(2) * mdecpp::miniapp::kPi * static_cast<real_t>(k * j) /
          static_cast<real_t>(n);
      e[j] += (e_hat * Complex(std::cos(theta), std::sin(theta))).real();
    }
  }
  return electric;
}

void AdvectX(mdecpp::DMatrix<mdecpp::real_t>& f,
             const mdecpp::DVector<mdecpp::real_t>& v, mdecpp::real_t dt,
             mdecpp::real_t dx) {
  using mdecpp::real_t;
  const int nv = f.GetExtent(0);
  const int nx = f.GetExtent(1);
  mdecpp::DMatrix<real_t> old(f.GetShape());
  old = f;
  const real_t* src = old.HostRead();
  const auto& src_map = old.GetMap();
  const real_t* velocity = v.HostRead();
  real_t* dst = f.HostReadWrite();
  const auto& dst_map = f.GetMap();
  for (int i = 0; i < nv; ++i) {
    const real_t c = velocity[i] * dt / dx;
    for (int j = 0; j < nx; ++j) {
      if (velocity[i] >= real_t(0)) {
        const int jm = mdecpp::miniapp::WrapIndex(j - 1, nx);
        dst[dst_map(i, j)] =
            src[src_map(i, j)] -
            c * (src[src_map(i, j)] - src[src_map(i, jm)]);
      } else {
        const int jp = mdecpp::miniapp::WrapIndex(j + 1, nx);
        dst[dst_map(i, j)] =
            src[src_map(i, j)] -
            c * (src[src_map(i, jp)] - src[src_map(i, j)]);
      }
    }
  }
}

void AdvectV(mdecpp::DMatrix<mdecpp::real_t>& f,
             const mdecpp::DVector<mdecpp::real_t>& electric,
             mdecpp::real_t dt, mdecpp::real_t dv) {
  using mdecpp::real_t;
  const int nv = f.GetExtent(0);
  const int nx = f.GetExtent(1);
  mdecpp::DMatrix<real_t> old(f.GetShape());
  old = f;
  const real_t* src = old.HostRead();
  const auto& src_map = old.GetMap();
  const real_t* e = electric.HostRead();
  real_t* dst = f.HostReadWrite();
  const auto& dst_map = f.GetMap();
  for (int j = 0; j < nx; ++j) {
    const real_t c = e[j] * dt / dv;
    for (int i = 0; i < nv; ++i) {
      if (e[j] >= real_t(0)) {
        const int im = std::max(0, i - 1);
        dst[dst_map(i, j)] =
            src[src_map(i, j)] -
            c * (src[src_map(i, j)] - src[src_map(im, j)]);
      } else {
        const int ip = std::min(nv - 1, i + 1);
        dst[dst_map(i, j)] =
            src[src_map(i, j)] -
            c * (src[src_map(ip, j)] - src[src_map(i, j)]);
      }
    }
  }
}

mdecpp::real_t TotalMass(const mdecpp::DMatrix<mdecpp::real_t>& f,
                         mdecpp::real_t dx, mdecpp::real_t dv) {
  const mdecpp::real_t* data = f.HostRead();
  mdecpp::real_t mass = mdecpp::real_t(0);
  for (int i = 0; i < f.GetSize(); ++i) mass += data[i];
  return dx * dv * mass;
}

mdecpp::real_t FieldEnergy(const mdecpp::DVector<mdecpp::real_t>& electric,
                           mdecpp::real_t dx) {
  const mdecpp::real_t* e = electric.HostRead();
  mdecpp::real_t energy = mdecpp::real_t(0);
  for (int i = 0; i < electric.GetSize(); ++i) energy += e[i] * e[i];
  return mdecpp::real_t(0.5) * dx * energy;
}

}  // namespace

int main(int argc, const char* argv[]) {
  using mdecpp::OptionParser;
  using mdecpp::State;
  using mdecpp::Variable;
  using mdecpp::VlasovSchemeBase;
  using mdecpp::real_t;

  int nx = 48;
  int nv = 48;
  real_t final_time = real_t(0.05);
  real_t vmax = real_t(6);
  real_t alpha = real_t(0.01);
  real_t cfl = real_t(0.25);

  OptionParser parser("Plasma miniapp: split 1D1V Vlasov-Poisson");
  parser.AddOption<Variable<int>>("nx", "x-resolution", "Spatial cells", nx,
                                  &nx);
  parser.AddOption<Variable<int>>("nv", "v-resolution", "Velocity cells", nv,
                                  &nv);
  parser.AddOption<Variable<real_t>>("tf", "final-time", "Final time",
                                     final_time, &final_time);
  parser.AddOption<Variable<real_t>>("vmax", "vmax", "Velocity half width",
                                     vmax, &vmax);
  parser.AddOption<Variable<real_t>>("a", "amplitude",
                                     "Density perturbation amplitude", alpha,
                                     &alpha);
  parser.AddOption<Variable<real_t>>("cfl", "cfl", "Stable CFL number", cfl,
                                     &cfl);
  parser.Parse(argc, argv);

  nx = std::max(8, nx);
  nv = std::max(8, nv);
  vmax = std::max(vmax, real_t(1));
  cfl = std::min(std::max(cfl, real_t(1e-6)), real_t(0.45));

  mdecpp::miniapp::PrintReportHeader("Plasma");
  VlasovSchemeBase<State<real_t>> scheme;
  State<real_t> state;

  const real_t dx = real_t(1) / static_cast<real_t>(nx);
  const real_t dv = real_t(2) * vmax / static_cast<real_t>(nv);
  mdecpp::DVector<real_t> x = mdecpp::miniapp::CellCenters(nx);
  mdecpp::DVector<real_t> v = VelocityCenters(nv, vmax);
  mdecpp::DMatrix<real_t> f = InitialDistribution(x, v, alpha);

  real_t time = real_t(0);
  int n_steps = 0;
  mdecpp::DVector<real_t> electric = ElectricField(Density(f, dv));
  while (time < final_time - real_t(1e-14)) {
    const real_t emax =
        std::max(real_t(1e-12), mdecpp::miniapp::MaxAbsValue(electric));
    const real_t dt_x = cfl * dx / vmax;
    const real_t dt_v = cfl * dv / emax;
    real_t dt = std::min(dt_x, dt_v);
    dt = std::min(dt, final_time - time);
    AdvectX(f, v, real_t(0.5) * dt, dx);
    electric = ElectricField(Density(f, dv));
    AdvectV(f, electric, dt, dv);
    AdvectX(f, v, real_t(0.5) * dt, dx);
    electric = ElectricField(Density(f, dv));
    time += dt;
    ++n_steps;
  }

  mdecpp::DVector<real_t> rho = Density(f, dv);
  state.SetDof("D", f);
  state.SetDof("E", electric);
  state.SetDof("P", rho);

  mdecpp::miniapp::PrintDiagnosticReport(nx, final_time,
                                         TotalMass(f, dx, dv),
                                         FieldEnergy(electric, dx));
  mdecpp::mout << "[R] velocity_resolution = " << nv << "\n";
  mdecpp::mout << "[R] steps               = " << n_steps << "\n";
  mdecpp::mout << "[R] bc_type             = "
               << scheme.GetConfig().GetConfig("bcType").AsString() << "\n";
  return 0;
}
