// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: vpfp/dghs.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <algorithm>
#include "dghs.h"

DGHS::DGHS(std::string config_file, OptionParser& parser) {
  double lambda;

  parser.AddOption<Variable<int>>("nx", "nx", "Number of grid points in x", 32, &nx_);
  parser.AddOption<Variable<double>>("xmin", "xmin", "Minimum value of x", -6.0,
                               &xmin_);
  parser.AddOption<Variable<double>>("xmax", "xmax", "Maximum value of x", 6.0,
                               &xmax_);
  parser.AddOption<Variable<int>>("nv", "nv", "Number of grid points in v", 64, &nv_);
  parser.AddOption<Variable<double>>("vmin", "vmin", "Minimum value of v", -6.0,
                               &vmin_);
  parser.AddOption<Variable<double>>("vmax", "vmax", "Maximum value of v", 6.0,
                               &vmax_);
  parser.AddOption<Variable<int>>("nH", "nH", "Number of Hermite modes", 8, &nH_);
  parser.AddOption<Variable<int>>("mp", "mp", "Polynomial degree", 2, &mp_);
  parser.AddOption<Variable<double>>("tau0", "tau0", "Relaxation time", 1.0, &tau0_);
  parser.AddOption<Variable<double>>("lambda", "lambda", "Quasi-neutrality parameter",
                               1.0, &lambda);
  parser.AddOption<Variable<double>>(
      "delta0", "delta0", "Amplitude of density perturbation", 0.01, &delta0_);

  try {
    parser.Parse(config_file);
  } catch (const std::exception& e) {
    parser.PrintHelp();
  }

  Nm_ = (mp_ + 1) * nx_;
  lambda2_ = lambda * lambda;

  // Vlasov-Fokker-Planck
  New<double>(c0_, -1, nH_, 0, mp_, -1, nx_);
  New<double>(c1_, -1, nH_, 0, mp_, -1, nx_);

  // Poisson equation
  New<double>(E_, 0, mp_, -1, nx_);
  New<double>(phi_, 0, mp_, -1, nx_);
  New<double>(den_, 0, mp_, 0, nx_ - 1);

  // LUP matrices and vectors
  New<double>(Binv_, 0, Nm_ - 1, 0, Nm_ - 1);
  New<double>(BinvAE_, 0, Nm_ - 1, 0, Nm_ - 1);
  New<double>(BinvAP_, 0, Nm_ - 1, 0, Nm_ - 1);
  New<double>(BinvA2_, 0, Nm_ - 1, 0, Nm_ - 1);
  New<double>(BinvC_, 0, Nm_ - 1, 0, Nm_ - 1);
  New<double>(Btmp1_, 0, Nm_ - 1, 0, Nm_ - 1);
  New<double>(Btmp2_, 0, Nm_ - 1, 0, Nm_ - 1);
  New<double>(ESOL_, 0, Nm_ - 1);
  New<double>(L_, 0, Nm_ - 1, 0, Nm_ - 1);
  New<double>(U_, 0, Nm_ - 1, 0, Nm_ - 1);
  New<int>(P_, 0, Nm_ - 1);
  New<double>(B_, 0, Nm_ - 1);
  New<double>(XSOL_, 0, Nm_ - 1);

  // Hermite polynomials
  New<double>(hp_, 0, nv_);
  New<double>(hp_1_, 0, nv_);
  New<double>(hp_2_, 0, nv_);

  // DG
  New<double>(ak_, 0, mp_);
  New<double>(ak1_, 0, mp_);
  New<double>(ak_1_, 0, mp_);

  // diagnostics
  New<double>(f_diag_, 0, mp_, 0, nx_ - 1, 0, nv_);
  New<double>(rho_diag_, 0, mp_, 0, nx_ - 1);
  New<double>(J_diag_, 0, mp_, 0, nx_ - 1);
  New<double>(ekin_diag_, 0, mp_, 0, nx_ - 1);
  New<double>(E_diag_, 0, mp_, 0, nx_ - 1);
  New<double>(phi_diag_, 0, mp_, 0, nx_ - 1);
}

DGHS::~DGHS() {
  // Vlasov-Fokker-Planck
  Delete<double>(c0_, -1, nH_, 0, mp_, -1, nx_);
  Delete<double>(c1_, -1, nH_, 0, mp_, -1, nx_);

  // Poisson equation
  Delete<double>(E_, 0, mp_, -1, nx_);
  Delete<double>(phi_, 0, mp_, -1, nx_);
  Delete<double>(den_, 0, mp_, 0, nx_ - 1);

  // LUP matrices and vectors
  Delete<double>(Binv_, 0, Nm_ - 1, 0, Nm_ - 1);
  Delete<double>(BinvAE_, 0, Nm_ - 1, 0, Nm_ - 1);
  Delete<double>(BinvAP_, 0, Nm_ - 1, 0, Nm_ - 1);
  Delete<double>(BinvA2_, 0, Nm_ - 1, 0, Nm_ - 1);
  Delete<double>(BinvC_, 0, Nm_ - 1, 0, Nm_ - 1);
  Delete<double>(Btmp1_, 0, Nm_ - 1, 0, Nm_ - 1);
  Delete<double>(Btmp2_, 0, Nm_ - 1, 0, Nm_ - 1);
  Delete<double>(ESOL_, 0, Nm_ - 1);
  Delete<double>(L_, 0, Nm_ - 1, 0, Nm_ - 1);
  Delete<double>(U_, 0, Nm_ - 1, 0, Nm_ - 1);
  Delete<int>(P_, 0, Nm_ - 1);
  Delete<double>(B_, 0, Nm_ - 1);
  Delete<double>(XSOL_, 0, Nm_ - 1);

  // Hermite polynomials
  Delete<double>(hp_, 0, nv_);
  Delete<double>(hp_1_, 0, nv_);
  Delete<double>(hp_2_, 0, nv_);

  // DG
  Delete<double>(ak_, 0, mp_);
  Delete<double>(ak1_, 0, mp_);
  Delete<double>(ak_1_, 0, mp_);

  // diagnostics
  Delete<double>(f_diag_, 0, mp_, 0, nx_ - 1, 0, nv_);
  Delete<double>(rho_diag_, 0, mp_, 0, nx_ - 1);
  Delete<double>(J_diag_, 0, mp_, 0, nx_ - 1);
  Delete<double>(ekin_diag_, 0, mp_, 0, nx_ - 1);
  Delete<double>(E_diag_, 0, mp_, 0, nx_ - 1);
  Delete<double>(phi_diag_, 0, mp_, 0, nx_ - 1);
}

void DGHS::Initialize(int testcase) {
  // Initialize c0_ and c1_ to zeros

  for (int p = -1; p <= nH_; p++) {
    for (int k = -1; k <= nx_; k++) {
      for (int m = 0; m <= mp_; m++) {
        c0_[p][m][k] = 0.;
        c1_[p][m][k] = 0.;
      }
    }
  }

  double dv = (vmax_ - vmin_) / nv_;
  double dx = (xmax_ - xmin_) / nx_;
  double kx, xk, xx, ctmp;
  double d1, vj, xi_j, vth;

  // Landau damping
  if (testcase == 0) {
    mout << "Test 0: Landau damping \n";
    rho0_ = 1.;
    vth = 1.;
    kx = 2 * M_PI / (xmax_ - xmin_);
    vth0_ = 1.;

    for (int k = 0; k < nx_; k++) {
      xk = xmin_ + (k + 0.5) * dx;
      // density
      for (int m = 0; m <= mp_; m++) {
        // exact integration for 1 + delta*cos(k*x) for conservation of energy
        c0_[0][m][k] = fint(xk, dx, kx, m);

        if (m == 2) {
          c0_[0][m][k] -= fint(xk, dx, kx, 0) / 12.;
        }
        if (m == 3) {
          c0_[0][m][k] -= fint(xk, dx, kx, 1) * 3. / 20.;
        }
        c0_[0][m][k] *= delta0_ * ai[m];
      }
      c0_[0][0][k] += 1.;
    }

    // for the velocity variable (p >= 1)
    for (int j = 0; j <= nv_; j++) {
      hp_1_[j] = 1;
      hp_2_[j] = 0.;
    }

    for (int p = 1; p < nH_; p++) {
      // for the velocity variable
      for (int j = 0; j <= nv_; j++) {
        xi_j = vmin_ + j * dv;

        hp_[j] = (xi_j * hp_1_[j] - sqrt(p - 1.) * hp_2_[j]) / sqrt(p);
      }

      for (int i = 0; i < nx_; i++) {
        for (int m = 0; m <= mp_; m++) {
          c0_[p][m][i] = 0.;

          for (int j = 0; j <= nv_; j++) {
            vj = (vmin_ + j * dv) * vth0_;
            d1 = 0.5 * vj * vj / (vth * vth);
            c0_[p][m][i] +=
                hp_[j] * c0_[0][m][i] * exp(-d1) / sqrt(2 * M_PI * vth * vth);
          }
          c0_[p][m][i] *= dv * vth0_;
        }
      }

      // update the hermite basis
      for (int j = 0; j <= nv_; j++) {
        hp_2_[j] = hp_1_[j];
        hp_1_[j] = hp_[j];
      }
    }
  }

  // Two stream instability
  if (testcase == 1) {
    mout << "Test 1: two stream instability \n";
    rho0_ = 12. / 7;
    vth = 1.;
    kx = 2 * M_PI / (xmax_ - xmin_);
    vth0_ = 1.;

    for (int k = 0; k < nx_; k++) {
      xk = xmin_ + (k + 0.5) * dx;
      // density
      for (int m = 0; m <= mp_; m++) {
        // exact integration
        ctmp = fint(xk, dx, kx, m) +
               (fint(xk, dx, 2. * kx, m) + fint(xk, dx, 3. * kx, m)) / 1.2;

        if (m == 2) {
          ctmp -=
              (fint(xk, dx, kx, 0) +
               (fint(xk, dx, 2. * kx, 0) + fint(xk, dx, 3. * kx, 0)) / 1.2) /
              12.;
        }
        if (m == 3) {
          ctmp -=
              (fint(xk, dx, kx, 1) +
               (fint(xk, dx, 2. * kx, 1) + fint(xk, dx, 3. * kx, 1)) / 1.2) *
              3. / 20.;
        }

        ctmp *= delta0_ * ai[m];

        if (m == 0) {
          ctmp += 1.;
        }

        c0_[0][m][k] = ctmp * 12. / 7.;
      }
    }

    // for the velocity variable (p >= 1)
    for (int j = 0; j <= nv_; j++) {
      hp_1_[j] = 1;
      hp_2_[j] = 0.;
    }

    for (int p = 1; p < nH_; p++) {
      // for the velocity variable
      for (int j = 0; j <= nv_; j++) {
        xi_j = vmin_ + j * dv;
        hp_[j] = (xi_j * hp_1_[j] - sqrt(p - 1.) * hp_2_[j]) / sqrt(p);
      }

      for (int i = 0; i < nx_; i++) {
        for (int m = 0; m <= mp_; m++) {
          c0_[p][m][i] = 0.;
          for (int j = 0; j <= nv_; j++) {
            vj = (vmin_ + j * dv) * vth0_;
            d1 = 0.5 * vj * vj / (vth * vth);
            c0_[p][m][i] += hp_[j] * c0_[0][m][i] * (1 + 10 * d1) * exp(-d1) /
                            (6 * sqrt(2 * M_PI * vth * vth));
          }
          c0_[p][m][i] *= dv * vth0_;
        }
      }
      // update the hermite basis
      for (int j = 0; j <= nv_; j++) {
        hp_2_[j] = hp_1_[j];
        hp_1_[j] = hp_[j];
      }
    }
  }

  // Bump on the tail
  //
  // Ref. J.W. Schumer and J.P. Holloway, JCP, 1998
  // eqs. (71) (73) and Table 7
  if (testcase == 2) {
    mout << "Test 2: bump on the tail \n";
    rho0_ = 1.;
    kx = 3. * 2 * M_PI / (xmax_ - xmin_);
    vth0_ = 1.2;

    double d2, d3;
    double Tp = 1.00;
    double np = 0.90;
    double Tb = 0.25;
    double nb = 0.10;
    double vb = 4.50;

    for (int k = 0; k < nx_; k++) {
      xk = xmin_ + (k + 0.5) * dx;
      // density
      for (int m = 0; m <= mp_; m++) {
        // exact integration
        c0_[0][m][k] = fint(xk, dx, kx, m);

        if (m == 2) {
          c0_[0][m][k] -= fint(xk, dx, kx, 0) / 12.;
        } else if (m == 3) {
          c0_[0][m][k] -= fint(xk, dx, kx, 1) * 3. / 20.;
        }
        c0_[0][m][k] *= delta0_ * ai[m];
      }
      c0_[0][0][k] += 1.;
    }

    // for the velocity variable ( p >= 1)
    for (int j = 0; j <= nv_; j++) {
      hp_1_[j] = 1;
      hp_2_[j] = 0.;
    }

    for (int p = 1; p < nH_; p++) {
      // for the velocity variable
      for (int j = 0; j <= nv_; j++) {
        xi_j = vmin_ + j * dv;
        hp_[j] = (xi_j * hp_1_[j] - sqrt(p - 1.) * hp_2_[j]) / sqrt(p);
      }

      for (int i = 0; i < nx_; i++) {
        for (int m = 0; m <= mp_; m++) {
          c0_[p][m][i] = 0.;
          for (int j = 0; j <= nv_; j++) {
            vj = (vmin_ + j * dv) * vth0_;
            d1 = 0.5 * vj * vj / Tp;
            d2 = 0.5 * (vj - vb) * (vj - vb) / Tb;
            c0_[p][m][i] += hp_[j] * c0_[0][m][i] *
                            (np * exp(-d1) / sqrt(2 * M_PI * Tp) +
                             nb * exp(-d2) / sqrt(2 * M_PI * Tb));
          }
          c0_[p][m][i] *= dv * vth0_;
        }
      }

      // update the hermite basis
      for (int j = 0; j <= nv_; j++) {
        hp_2_[j] = hp_1_[j];
        hp_1_[j] = hp_[j];
      }
    }
  }

  // compute the boundary conditions in x
  BcTransport(c0_);

  // initialize the penalty coefficient
  beta_ = 1. / dx;  // it can be 1/dx multiply by a positive const.

  // prepare the mass matrix and get L and U for LU decomp.
  getA(nx_, mp_ + 1, Binv_, BinvC_, BinvAE_, BinvAP_, BinvA2_, Btmp1_, Btmp2_);

  LUP(BinvA2_, L_, U_, P_, (mp_ + 1) * nx_);

  // compute the initial electric field given by Poisson
  for (int k = 0; k < nx_; k++) {
    for (int m = 0; m <= mp_; m++) {
      den_[m][k] = c0_[0][m][k];
    }
    den_[0][k] = (den_[0][k] - rho0_);
  }

  Field(E_, phi_);
  BcField(E_, phi_);
}

void DGHS::Transport(double tn, double dt) {
  // Start the resolution
  //------------------------------------------------------------
  double dx = (xmax_ - xmin_) / nx_;

  // global LF numerical viscosity coefficient
  double nu0;

  // for DG fluxes and volume integrals
  double fp, fm, fci, fei, flx;

  // Compute rho at time tn
  for (int k = 0; k < nx_; k++) {
    for (int m = 0; m <= mp_; m++) {
      den_[m][k] = c0_[0][m][k];
    }
    den_[0][k] = den_[0][k] - rho0_;
  }

  // Compute E the electric field at time tn
  Field(E_, phi_);
  BcField(E_, phi_);

  // we take global LF flux in the following

  // First stage
  //--------------

  // Update C_0 first, which does not depend on E
  //-----------------------------------------------

  // -  compute the flux f^-
  for (int m = 0; m <= mp_; m++) {
    ak_[m] = c0_[1][m][-1];
  }
  fm = eval(ak_, 0.5);

  for (int m = 0; m <= mp_; m++) {
    ak_[m] = c0_[1][m][0];
  }
  fm = 0.5 * (eval(ak_, -0.5) + fm);

  // -  compute the flux f^+
  for (int k = 0; k < nx_; k++) {
    for (int m = 0; m <= mp_; m++) {
      ak_[m] = c0_[1][m][k];
    }
    fp = eval(ak_, 0.5);

    for (int m = 0; m <= mp_; m++) {
      ak_[m] = c0_[1][m][k + 1];
    }
    fp = 0.5 * (eval(ak_, -0.5) + fp);

    // - compute volume integral and C_0
    for (int m = 0; m <= mp_; m++) {
      ak_[m] = c0_[1][m][k];
    }

    for (int m = 0; m <= mp_; m++) {
      // volume integral
      fci = fxi(ak_, m) / dx;
      // fluxes
      flx = -(fp * pn(0.5, m) - fm * pn(-0.5, m)) / dx;
      // update C_0
      c1_[0][m][k] = c0_[0][m][k] + 0.5 * dt * ai[m] * vth0_ * (flx + fci);
    }
    // conservative fluxes
    fm = fp;
  }

  // Update C_p for p >= 1
  //-------------------------
  nu0 = sqrt(nH_ + 1);
  for (int p = 1; p < nH_; p++) {
    // - compute the flux f^-
    for (int m = 0; m <= mp_; m++) {
      ak_[m] = sqrt(p + 1.) * c0_[p + 1][m][-1] + sqrt(p) * c0_[p - 1][m][-1] +
               nu0 * c0_[p][m][-1];
    }
    fm = eval(ak_, 0.5);

    for (int m = 0; m <= mp_; m++) {
      ak_[m] = sqrt(p + 1.) * c0_[p + 1][m][0] + sqrt(p) * c0_[p - 1][m][0] -
               nu0 * c0_[p][m][0];
    }
    fm = 0.5 * (eval(ak_, -0.5) + fm);

    // - compute the flux f^+
    for (int k = 0; k < nx_; k++) {
      for (int m = 0; m <= mp_; m++) {
        ak_[m] = sqrt(p + 1.) * c0_[p + 1][m][k] + sqrt(p) * c0_[p - 1][m][k] +
                 nu0 * c0_[p][m][k];
      }
      fp = eval(ak_, 0.5);

      for (int m = 0; m <= mp_; m++) {
        ak_[m] = sqrt(p + 1.) * c0_[p + 1][m][k + 1] +
                 sqrt(p) * c0_[p - 1][m][k + 1] - nu0 * c0_[p][m][k + 1];
      }
      fp = 0.5 * (eval(ak_, -0.5) + fp);

      // - compute volume integral, source terms and C_p
      for (int m = 0; m <= mp_; m++) {
        ak_[m] = sqrt(p + 1.) * c0_[p + 1][m][k] + sqrt(p) * c0_[p - 1][m][k];
        ak1_[m] = sqrt(p) * E_[m][k];
        ak_1_[m] = c0_[p - 1][m][k];
      }

      for (int m = 0; m <= mp_; m++) {
        // volume integral
        fci = fxi(ak_, m) / dx;
        // fluxes
        flx = -(fp * pn(0.5, m) - fm * pn(-0.5, m)) / dx;
        // source terms
        fei = fi(ak_1_, ak1_, m);
        // update C_p
        c1_[p][m][k] =
            c0_[p][m][k] + 0.5 * dt *
                               (ai[m] * (vth0_ * (flx + fci) + fei / vth0_) -
                                k * c0_[p][m][k] / tau0_);
      }
      // conservative fluxes
      fm = fp;
    }
  }

  BcTransport(c1_);

  // Second stage
  //---------------

  // Compute the electric field operator at tn+dt
  for (int k = 0; k < nx_; k++) {
    for (int m = 0; m <= mp_; m++) {
      den_[m][k] = c1_[0][m][k];
    }
    den_[0][k] = den_[0][k] - rho0_;
  }
  // E at tn+dt
  Field(E_, phi_);
  BcField(E_, phi_);

  // Update C_0 first, which does not depend on E
  //--------------------------------------------------------

  // -  compute the flux f^-
  for (int m = 0; m <= mp_; m++) {
    ak_[m] = c1_[1][m][-1];
  }
  fm = eval(ak_, 0.5);

  for (int m = 0; m <= mp_; m++) {
    ak_[m] = c1_[1][m][0];
  }
  fm = 0.5 * (eval(ak_, -0.5) + fm);

  // - compute the flux f^+
  for (int k = 0; k < nx_; k++) {
    for (int m = 0; m <= mp_; m++) {
      ak_[m] = c1_[1][m][k];
    }
    fp = eval(ak_, 0.5);

    for (int m = 0; m <= mp_; m++) {
      ak_[m] = c1_[1][m][k + 1];
    }
    fp = 0.5 * (eval(ak_, -0.5) + fp);

    // - compute volume integral and C_0
    for (int m = 0; m <= mp_; m++) {
      ak_[m] = c1_[1][m][k];
    }

    for (int m = 0; m <= mp_; m++) {
      // volume integral
      fci = fxi(ak_, m) / dx;
      // fluxes
      flx = -(fp * pn(0.5, m) - fm * pn(-0.5, m)) / dx;
      // update C_0
      c0_[0][m][k] = c0_[0][m][k] + dt * ai[m] * vth0_ * (flx + fci);
    }
    // conservative fluxes
    fm = fp;
  }

  // Update C_p for p >= 1
  //---------------------------
  for (int p = 1; p < nH_; p++) {
    // - compute the flux f^-
    for (int m = 0; m <= mp_; m++) {
      ak_[m] = sqrt(p + 1.) * c1_[p + 1][m][-1] + sqrt(p) * c1_[p - 1][m][-1] +
               nu0 * c1_[p][m][-1];
    }
    fm = eval(ak_, 0.5);

    for (int m = 0; m <= mp_; m++) {
      ak_[m] = sqrt(p + 1.) * c1_[p + 1][m][0] + sqrt(p) * c1_[p - 1][m][0] -
               nu0 * c1_[p][m][0];
    }
    fm = 0.5 * (eval(ak_, -0.5) + fm);

    // - compute the flux f^+
    for (int k = 0; k < nx_; k++) {
      for (int m = 0; m <= mp_; m++) {
        ak_[m] = sqrt(p + 1.) * c1_[p + 1][m][k] + sqrt(p) * c1_[p - 1][m][k] +
                 nu0 * c1_[p][m][k];
      }

      fp = eval(ak_, 0.5);

      for (int m = 0; m <= mp_; m++) {
        ak_[m] = sqrt(p + 1.) * c1_[p + 1][m][k + 1] +
                 sqrt(p) * c1_[p - 1][m][k + 1] - nu0 * c1_[p][m][k + 1];
      }
      fp = 0.5 * (eval(ak_, -0.5) + fp);

      for (int m = 0; m <= mp_; m++) {
        ak_[m] = sqrt(p + 1.) * c1_[p + 1][m][k] + sqrt(p) * c1_[p - 1][m][k];
        ak1_[m] = sqrt(p) * E_[m][k];
        ak_1_[m] = c1_[p - 1][m][k];
      }

      for (int m = 0; m <= mp_; m++) {
        // volume integral
        fci = fxi(ak_, m) / dx;
        // fluxes
        flx = -(fp * pn(0.5, m) - fm * pn(-0.5, m)) / dx;
        // source terms
        fei = fi(ak_1_, ak1_, m);
        // update C_p
        c0_[p][m][k] =
            c0_[p][m][k] + dt * (ai[m] * (vth0_ * (flx + fci) + fei / vth0_) -
                                 k * c1_[p][m][k] / tau0_);
      }
      // conservative fluxes
      fm = fp;
    }
  }

  // Filter Cp for p >= 2*_Np/3 by multiplying exp(-36*dt*(p/_Np)^36)
  //----------------------------------------------------------------------

  for (int p = 2 * nH_ / 3; p < nH_; p++) {
    for (int k = 0; k < nx_; k++) {
      for (int m = 0; m <= mp_; m++) {
        c0_[p][m][k] *= exp(-36. * pow(p / (nH_ + 0.), 36.));
      }
    }
  }

  // Compute the boundary conditions in x
  //---------------------------------------------

  BcTransport(c0_);
}

void DGHS::BcTransport(double*** c) {
  for (int p = 0; p <= nH_; p++) {
    for (int m = 0; m <= mp_; m++) {
      c[p][m][-1] = c[p][m][nx_ - 1];
      c[p][m][nx_] = c[p][m][0];
    }
  }
}

void DGHS::Field(double** E, double** phi) {
  int mk = mp_ + 1;
  int nm = nx_ * mk;
  double dx = (xmax_ - xmin_) / nx_;
  double xx, tmp;

  for (int k = 0; k < nx_; k++) {
    // density
    for (int m = 0; m < mk; m++) {
      B_[k * mk + m] = -den_[m][k] * dx * dx;
    }
  }

  LUPSolve(L_, U_, P_, B_, nm, XSOL_);

  matrixvectorproduct(BinvAP_, XSOL_, ESOL_, nm);

  for (int i = 0; i < nx_; i++) {
    for (int m = 0; m < mk; m++) {
      E[m][i] = ESOL_[i * mk + m] / lambda2_;
      phi[m][i] = XSOL_[i * mk + m] / lambda2_;
    }
  }
}

void DGHS::BcField(double** E, double** phi) {
  for (int m = 0; m <= mp_; m++) {
    E[m][-1] = E[m][nx_ - 1];
    E[m][nx_] = E[m][0];

    phi[m][-1] = phi[m][nx_ - 1];
    phi[m][nx_] = phi[m][0];
  }
}

void DGHS::Diagnostic(double tn, int n_diag) {
  double dx = (xmax_ - xmin_) / nx_;
  double dv = (vmax_ - vmin_) / nv_;
  double xi, vj, vj_rel, tp;

  // save macroscopic quantities
  //----------------------------
  double myl2w0 = 0.;
  double l2 = 0.;

  for (int p = 0; p < nH_; p++) {
    for (int i = 0; i < nx_; i++) {
      for (int m = 0; m <= mp_; m++) {
        myl2w0 += c0_[p][m][i] * c0_[p][m][i] / ai[m];
      }
    }
  }

  myl2w0 *= dx / vth0_;
  myl2w0 = sqrt(myl2w0);

  // save mass, momentum and energy;
  for (int i = 0; i < nx_; i++) {
    for (int m = 0; m <= mp_; m++) {
      ak_[m] = c0_[0][m][i];
    }
    for (int m = 0; m <= mp_; m++) {
      rho_diag_[m][i] = eval(ak_, xp[mp_][m]);
    }

    for (int m = 0; m <= mp_; m++) {
      ak_[m] = c0_[1][m][i];
    }
    for (int m = 0; m <= mp_; m++) {
      J_diag_[m][i] = vth0_ * eval(ak_, xp[mp_][m]);
    }

    for (int m = 0; m <= mp_; m++) {
      ak_[m] = sqrt(2.) * c0_[2][m][i] + c0_[0][m][i];
    }
    for (int m = 0; m <= mp_; m++) {
      ekin_diag_[m][i] = 0.5 * vth0_ * vth0_ * eval(ak_, xp[mp_][m]);
    }

    for (int m = 0; m <= mp_; m++) {
      ak_[m] = E_[m][i];
    }
    for (int m = 0; m <= mp_; m++) {
      E_diag_[m][i] = eval(ak_, xp[mp_][m]);
    }

    for (int m = 0; m <= mp_; m++) {
      ak_[m] = phi_[m][i];
    }
    for (int m = 0; m <= mp_; m++) {
      phi_diag_[m][i] = eval(ak_, xp[mp_][m]);
    }
  }

  // save  L^2 and L^\infty norms of E
  double e2 = 0.;
  double einf = 0.;
  int im1;
  double phi_jump = 0.;

  for (int i = 0; i < nx_; i++) {
    // L^2 norm of E
    for (int m = 0; m <= mp_; m++) {
      e2 += E_[m][i] * E_[m][i] / ai[m];
      einf = std::max(einf, fabs(E_diag_[m][i]));
    }

    // jump of \phi: \beta*sum_j[\phi]^2_j+1/2
    for (int m = 0; m <= mp_; m++) {
      ak_[m] = phi_[m][i];
    }
    tp = eval(ak_, -0.5);
    for (int m = 0; m <= mp_; m++) {
      im1 = (i - 1 + nx_) % nx_;
      ak_[m] = phi_[m][im1];
    }
    tp -= eval(ak_, 0.5);
    phi_jump += beta_ * tp * tp;
  }

  // save mass, momentum and energy into file
  //------------------------------------------------
  double m0, m1, m2, mass0, mom0, engy0, fmsin, fmcos;

  m0 = 0.;
  m1 = 0.;
  m2 = 0.;

  for (int i = 0; i < nx_; i++) {
    m0 += rho_diag_[0][i];
    m1 += J_diag_[0][i];
    m2 += ekin_diag_[0][i];
  }

  m0 *= dx / (rho0_ * (xmax_ - xmin_));  // normalized mass, which is 1
  m1 *= dx / (rho0_ * (xmax_ - xmin_));
  m2 *= dx / (rho0_ * (xmax_ - xmin_));
  e2 *= dx / (rho0_ * (xmax_ - xmin_));

  // momentum and energy from previous time level at tn
  if (tn < 1.E-6) {
    engy0_ = m2 + 0.5 * (e2 + phi_jump);
    mom0_ = m1;
    mass0_ = m0;
    std::cout << "Initial mass = " << mass0_ << ", momentum = " << mom0_
              << ", energy = " << engy0_ << "\n";
  }

  // compute current values
  engy0 = m2 + 0.5 * (e2 + phi_jump);
  mom0 = m1;
  mass0 = m0;

  std::ofstream getE("data/e.out", std::ios::app);
  getE.precision(12);
  std::cout.precision(8);

  if (n_diag % 10 == 0) {
    std::ostringstream ost0;
    ost0 << n_diag / 10;

    // save  rho(t,x), J(t,x), E(t,x) and f(t,x,v)
    //----------------------------------------------

    std::string fname1("data/f.");
    std::string fname2("data/m.");
    fname1 += ost0.str();
    fname2 += ost0.str();
    std::ofstream getm(fname2.c_str(), std::ios::out);
    std::ofstream getf(fname1.c_str(), std::ios::out);
    double maxw0, maxw1;
    // p = 0
    //%%%%%%%%%%%%%%%%%%%%%%%%
    // for the velocity variable
    //----------------------------
    for (int j = 0; j <= nv_; j++) {
      hp_1_[j] = 1;
      hp_2_[j] = 0.;
    }

    // for the space variable :
    //----------------------------
    for (int i = 0; i < nx_; i++) {
      for (int m = 0; m <= mp_; m++) {
        ak_[m] = c0_[0][m][i];
      }

      for (int j = 0; j <= nv_; j++) {
        for (int m = 0; m <= mp_; m++) {
          f_diag_[m][i][j] = eval(ak_, xp[mp_][m]);
        }
      }
    }
    // p = 1,2,..
    //%%%%%%%%%%%%%%%%%%%%%%%%
    for (int p = 1; p < nH_; p++) {
      // for the velocity variable
      //----------------------------
      for (int j = 0; j <= nv_; j++) {
        vj_rel = vmin_ + j * dv;
        hp_[j] = (vj_rel * hp_1_[j] - sqrt(p - 1.) * hp_2_[j]) / sqrt(p);
      }
      // save the distribution function
      for (int i = 0; i < nx_; i++) {
        for (int m = 0; m <= mp_; m++) {
          ak_[m] = c0_[p][m][i];
        }
        for (int j = 0; j <= nv_; j++) {
          for (int m = 0; m <= mp_; m++) {
            f_diag_[m][i][j] += hp_[j] * eval(ak_, xp[mp_][m]);
          }
        }
      }

      // update the hermite basis
      for (int j = 0; j <= nv_; j++) {
        hp_2_[j] = hp_1_[j];
        hp_1_[j] = hp_[j];
      }
    }

    // save the values in the files
    double l2 = 0.;
    for (int i = 0; i < nx_; i++) {
      for (int m = 0; m <= mp_; m++) {
        xi = xmin_ + (i + 0.5 + xp[mp_][m]) * dx;
        for (int j = 0; j <= nv_; j++) {
          vj = (vmin_ + j * dv) * vth0_;
          maxw0 = exp(-0.5 * vj * vj / (vth0_ * vth0_)) /
                  sqrt(2 * M_PI * vth0_ * vth0_);
          maxw1 = exp(-0.5 * vj * vj) / sqrt(2 * M_PI);
          getf << xi << " " << vj << " " << f_diag_[m][i][j] * maxw0 << " "
               << maxw1 << "\n";
          l2 += f_diag_[m][i][j] * maxw0 * f_diag_[m][i][j] * maxw0;
        }
        getf << "\n";
        // (x,phi, E, \rho, J, Ke)
        getm << xi << " " << phi_diag_[m][i] << " " << E_diag_[m][i] << " "
             << rho_diag_[m][i] - 1 << " " << J_diag_[m][i] << " "
             << ekin_diag_[m][i] << "\n";
      }
    }

    l2 *= dx * dv;
    l2 = sqrt(l2);

    getf.close();
    getm.close();

    std::string fname3("data/b.");
    fname3 += ost0.str();
    std::ofstream getb(fname3.c_str(), std::ios::out);

    for (int i = 0; i < nx_; i++) {
      xi = xmin_ + (i + 0.5) * dx;
      for (int p = 0; p < 2 * nH_ / 3; p++) {
        getb << xi << " " << p << " " << c0_[p][0][i] << "\n";
      }
      getb << "\n";
    }
    getb.close();
  }

  getE << tn << " " << mass0_ - mass0 << " " << mom0_ - mom0 << " " << m2 << " "
       << 0.5 * e2 << " " << 0.5 * phi_jump << " " << engy0_ - engy0 << " "
       << myl2w0 << " " << l2 << "\n";

  std::cout << "tn = " << tn << ", l2w = " << myl2w0 << "\n";
  std::cout << "tn = " << tn << ", var. mass = " << mass0_ - mass0
            << ", var. momentum = " << mom0_ - mom0
            << ", var. energy = " << engy0_ - engy0 << "\n";
  getE.close();
}

double DGHS::pn(double xx, int kk) {
  double tmp = 1.;

  if (kk == 1) {
    tmp = xx;
  } else if (kk == 2) {
    tmp = xx * xx - 1. / 12.;
  } else if (kk == 3) {
    tmp = xx * xx * xx - 3. / 20. * xx;
  } else if (kk == 4) {
    tmp = pow(xx, 4.) - 3. / 14. * xx * xx + 3. / 560.;
  }

  return tmp;
}

double DGHS::pnd(double xx, int kk) {
  double tmp = 0.;

  if (kk == 1) {
    tmp = 1.;
  } else if (kk == 2) {
    tmp = 2. * xx;
  } else if (kk == 3) {
    tmp = 3. * xx * xx - 3. / 20.;
  } else if (kk == 4) {
    tmp = 4. * pow(xx, 3.) - 3. / 7. * xx;
  }
  return tmp;
}

double DGHS::eval(double* a, double xx) {
  double tmp = 0.;
  for (int k = 0; k <= mp_; k++) {
    tmp += a[k] * pn(xx, k);
  }
  return tmp;
}

double DGHS::evald(double* a, double xx) {
  double tmp = 0.;
  for (int k = 0; k <= mp_; k++) {
    tmp += a[k] * pnd(xx, k);
  }
  return tmp;
}

double DGHS::fi(double* a, double* e, int kk) {
  double tmp = 0., uu, ee;
  for (int k = 0; k <= 4; k++) {
    uu = eval(a, glp[k]);
    ee = eval(e, glp[k]);
    tmp += glw[k] * ee * uu * pn(glp[k], kk);
  }
  return tmp;
}

double DGHS::fxi(double* a, int kk) {
  double tmp = 0., uu;
  if (mp_ > 0) {
    for (int k = 0; k <= mp_; k++) {
      uu = eval(a, xp[mp_][k]);
      tmp += wt[mp_][k] * uu * pnd(xp[mp_][k], kk);
    }
  }
  return tmp;
}

double DGHS::fint(double xi, double h, double kk, int m) {
  double tmp = 0.;
  if (m == 0) {
    tmp = 2. * sin(kk * h / 2.) * cos(kk * xi) / (h * kk);
  } else if (m == 1) {
    tmp = -sin(kk * xi) / pow(h * kk, 2.);
    tmp *= 2. * sin(h * kk / 2.) - h * kk * cos(h * kk / 2.);
  } else if (m == 2) {
    tmp = cos(kk * xi) / pow(h * kk, 3.) / 2.;
    tmp *= pow(h * kk, 2.) * sin(h * kk / 2.) - 8. * sin(h * kk / 2.) +
           4. * h * kk * cos(h * kk / 2.);
  } else if (m == 3) {
    tmp = 48. * sin(h * kk / 2.) + pow(h * kk, 3.) * cos(h * kk / 2.);
    tmp += -6. * pow(h * kk, 2.) * sin(h * kk / 2.) -
           24. * h * kk * cos(h * kk / 2.);
    tmp *= sin(kk * xi) / pow(h * kk, 4.) / 4.;
  }
  return tmp;
}

void DGHS::getA(int nn, int mk, double** BLHS, double** CLHS, double** AE,
                double** AP, double** ALHS2, double** Btp, double** Btp2) {
  // AE is the mass matrix for Ex = c0 - 1
  // AP is the mass matrix for Phix = -E
  // ALHS2 is the whole mass matrix for Ax = b
  // BLHS is the diagonal matrix due to orthogonal but not normalized bases
  // CLHS is the matrix in the flux E with contribution from Phi

  // Note that for Poisson, the numerical fluxes have been incorporated into
  // the matrices here \hat Phi = 0.5*(Phi^+ + Phi^-) here \hat E = 0.5*(E^+ +
  // E^-) + (\Phi^+ - \Phi^-)

  int k1, k_1, kb, kb1, kb_1;
  double dx = (xmax_ - xmin_) / nx_;

  // each matrix is a block matrix of size nn*nn (nn=nx),
  // each block has a size of mk (mk=mp+1)
  // in total it has a size of N*N, N=nn*mk

  // initialize all matrices to be 0
  for (int k = 0; k < nn * mk; k++) {
    for (int kk = 0; kk < nn * mk; kk++) {
      AE[k][kk] = 0.;
      AP[k][kk] = 0.;
      ALHS2[k][kk] = 0.;
      BLHS[k][kk] = 0.;
      CLHS[k][kk] = 0.;
    }
  }

  for (int k = 0; k < nn; k++) {
    // the kth block

    k_1 = (k - 1 + nn) % nn;
    k1 = (k + 1) % nn;

    kb = k * mk;  // the kth block row starts from kb
    kb_1 = k_1 * mk;
    kb1 = k1 * mk;

    for (int m = 0; m < mk; m++) {
      BLHS[kb + m][kb + m] =
          ai[m];  // inverse of mass matrix, diagonal block matrix

      for (int mm = 0; mm < mk; mm++) {
        AE[kb + m][kb + mm] =
            -a0[m][mm] + (a1[m][mm] - a4[m][mm]) / 2.;  // diagnal block
        AE[kb + m][kb1 + mm] = a2[m][mm] / 2.;          // supdiagonal block
        AE[kb + m][kb_1 + mm] = -a3[m][mm] / 2.;        // subdiagonal block

        AP[kb + m][kb + mm] =
            -a0[m][mm] + (a1[m][mm] - a4[m][mm]) / 2.;  // diagonal block;
        AP[kb + m][kb1 + mm] = a2[m][mm] / 2.;          // supdiagonal block
        AP[kb + m][kb_1 + mm] = -a3[m][mm] / 2.;        // subdiagonal block

        CLHS[kb + m][kb + mm] = -(a1[m][mm] + a4[m][mm]);  // diagnal block
        CLHS[kb + m][kb1 + mm] = a2[m][mm];                // supdiagonal block;
        CLHS[kb + m][kb_1 + mm] = a3[m][mm];               // subdiagonal block;
      }
    }
  }

  matrixproduct(BLHS, AE, Btp, nn * mk);
  matrixproduct(BLHS, AP, Btp2, nn * mk);
  matrixproduct(Btp, Btp2, ALHS2, nn * mk);

  matrixproduct(BLHS, AP, Btp, nn * mk);

  for (int k = 0; k < nn * mk; k++) {
    for (int kk = 0; kk < nn * mk; kk++) {
      AP[k][kk] = -Btp[k][kk] / dx;
    }
  }

  matrixproduct(BLHS, CLHS, Btp, nn * mk);

  for (int k = 0; k < nn * mk; k++) {
    for (int kk = 0; kk < nn * mk; kk++) {
      CLHS[k][kk] =
          beta_ * Btp[k][kk];  // alpha_ is a penalty coef., defined globally
    }
  }

  for (int k = 0; k < nn * mk; k++) {
    for (int kk = 0; kk < nn * mk; kk++) {
      ALHS2[k][kk] += dx * CLHS[k][kk];
    }
  }

  // for periodic bc, A is singular,
  // we require the sum of average(phi) = 0 to avoid it
  for (int k = 0; k < nn; k++) {  // the kth block
    kb = k * mk;                  // the kth block row starts from kb
    ALHS2[0][kb] += 1.;
  }
}

void DGHS::matrixproduct(double** A, double** B, double** AB, int nn) {
  for (int i = 0; i < nn; i++) {
    for (int j = 0; j < nn; j++) {
      AB[i][j] = 0.;
      for (int k = 0; k < nn; k++) {
        AB[i][j] += A[i][k] * B[k][j];
      }
    }
  }
}

void DGHS::matrixvectorproduct(double** A, double* u, double* Au, int nn) {
  for (int i = 0; i < nn; i++) {
    Au[i] = 0.;
    for (int j = 0; j < nn; j++) {
      Au[i] += A[i][j] * u[j];
    }
  }
}
