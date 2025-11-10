// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/vpfp/DGHS.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef VPFP_DGHS_H_
#define VPFP_DGHS_H_

#include <string>
#include <filesystem>
#include "common.h"

class DGHS {
 public:
  // Constructor
  DGHS(std::string config_file, OptionParser& parser);

  // Destructor
  ~DGHS();

  void Initialize(int testcase);

  void Transport(double tn, double dt);

  void BcTransport(double*** c);

  void Field(double** E, double** phi);

  void BcField(double** E, double** phi);

  void Diagnostic(double tn, int n_diag);

 private:
  // Discretization
  double xmin_, xmax_;  // domain in x
  double vmin_, vmax_;  // domain in v
  int nx_;              // number of grid points in x
  int nv_;              // number of grid points in v
  int nH_;              // number of Hermite modes

  // Vlasov-Fokker-Planck
  double mass0_, mom0_, engy0_;  // mass, momentum and energy
  double vth0_;                  // scaling velocity
  double tau0_;                  // relaxation time
  double rho0_;                  // ion density
  double lambda2_;               // quasi-neutrality
  double delta0_;                // amplitude of density perturbation
  double ***c0_, ***c1_;         // Hermite modes at t_n and t_{n+1}

  // Poisson
  double beta_;   // penalty coefficient
  double** E_;    // electric field
  double** phi_;  // potential
  double** den_;  // density
  double **BinvAE_, **BinvAP_, **BinvA2_, *B_, *XSOL_;
  double **Binv_, **BinvC_, **Btmp1_, **Btmp2_, *ESOL_;

  // LUP
  double** L_;      // L matrix in LUP
  double** U_;      // U matrix in LUP
  int* P_;          // pivot indices

  // Hermite
  double *hp_, *hp_1_, *hp_2_;  // Hermite polynomials

  // DG
  int mp_;                     // polynomial degree
  int Nm_;                     // total number of degrees of freedom
  double *ak_, *ak1_, *ak_1_;  // local diagonal matrices

  // diagnostics
  double*** f_diag_;                            // distribution function
  double **rho_diag_, **J_diag_, **ekin_diag_;  // macroscopic quantities
  double **phi_diag_, **E_diag_;                // field quantities

  /// @brief Evaluate the 1D DG basis function
  /// @param xx reference coordinate
  /// @param kk degree
  /// @return basis function value
  double pn(double xx, int kk);

  /// @brief Evaluate the derivative of 1D DG basis function
  /// @param xx reference coordinate
  /// @param kk degree
  /// @return basis function derivative value
  double pnd(double xx, int kk);

  //----------------------------------------------------------//
  // Evalutate the function                                   //
  //----------------------------------------------------------//

  /// @brief Evaluate the DG polynomial
  /// @param a coefficients
  /// @param xx reference coordinate
  /// @return polynomial value
  double eval(double* a, double xx);

  /// @brief Evaluate the derivative of the DG polynomial
  /// @param a coefficients
  /// @param xx reference coordinate
  /// @return polynomial derivative value
  double evald(double* a, double xx);

  /// @brief Volume integral of int sqrt(p)*E*C_p dx, with 5 quadrature pts to
  /// ensure exact integration
  /// @param a coefficients
  /// @param e coefficients
  /// @param kk degree
  /// @return integral value
  double fi(double* a, double* e, int kk);

  /// @brief Integral int_V_i sqrt(p+1) * C_{p+1} + sqrt(p)*C_{p-1}dx
  /// @param a coefficients
  /// @param kk degree
  /// @return integral value
  double fxi(double* a, int kk);

  /// @brief Exact integration of initial function cos(kk*x)*pn(x,m)
  /// @param xi cell center
  /// @param h cell size
  /// @param kk wave number
  /// @param m degree
  /// @return integral value
  double fint(double xi, double h, double kk, int m);

  /// @brief Get the matrices for Poisson equation
  /// @param nn number of cells
  /// @param mk polynomial degree + 1
  /// @param BLHS output matrix BLHS
  /// @param CLHS output matrix CLHS
  /// @param AE output matrix AE
  /// @param AP output matrix AP
  /// @param ALHS2 output matrix ALHS2
  /// @param Btp temporary matrix Btp
  /// @param Btp2 temporary matrix Btp2
  void getA(int nn, int mk, double** BLHS, double** CLHS, double** AE,
            double** AP, double** ALHS2, double** Btp, double** Btp2);

  /// @brief Matrix multiplication
  /// @param A input matrix A
  /// @param B input matrix B
  /// @param AB output matrix AB
  /// @param nn matrix size nn x nn
  void matrixproduct(double** A, double** B, double** AB, int nn);

  /// @brief Matrix-vector multiplication
  /// @param A input matrix A
  /// @param u input vector u
  /// @param Au output vector Au
  /// @param nn matrix size nn x nn
  void matrixvectorproduct(double** A, double* u, double* Au, int nn);
};

#endif  // VPFP_DGHS_H_
