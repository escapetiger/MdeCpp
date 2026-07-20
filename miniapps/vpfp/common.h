// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/vpfp/DGHS.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef VPFP_GLOBALS_H_
#define VPFP_GLOBALS_H_

#include <algorithm>
#include <cmath>
#include <string>
#include <filesystem>
#include <vector>

#include "mdecpp.h"

using mdecpp::Delete;
using mdecpp::FuzzyEqual;
using mdecpp::FuzzyLess;
using mdecpp::LUP;
using mdecpp::LUPSolve;
using mdecpp::merr;
using mdecpp::mout;
using mdecpp::New;
using mdecpp::OptionParser;
using mdecpp::Print;
using mdecpp::Timer;
using mdecpp::TimeUnit;

inline bool FuzzyLt(double a, double b) { return FuzzyLess(a, b); }

inline void LUP(double** A, double** L, double** U, int* P, int n) {
  for (int i = 0; i < n; ++i) {
    P[i] = i;
    for (int j = 0; j < n; ++j) {
      L[i][j] = 0.0;
      U[i][j] = A[i][j];
    }
    L[i][i] = 1.0;
  }

  for (int k = 0; k < n; ++k) {
    int pivot = k;
    double pivot_abs = std::abs(U[k][k]);
    for (int i = k + 1; i < n; ++i) {
      const double candidate = std::abs(U[i][k]);
      if (candidate > pivot_abs) {
        pivot = i;
        pivot_abs = candidate;
      }
    }
    MDECPP_VERIFY(pivot_abs > 0.0, "Singular matrix in VPFP LUP");
    if (pivot != k) {
      std::swap(U[pivot], U[k]);
      for (int j = 0; j < k; ++j) std::swap(L[pivot][j], L[k][j]);
      std::swap(P[pivot], P[k]);
    }

    for (int i = k + 1; i < n; ++i) {
      L[i][k] = U[i][k] / U[k][k];
      U[i][k] = 0.0;
      for (int j = k + 1; j < n; ++j) {
        U[i][j] -= L[i][k] * U[k][j];
      }
    }
  }
}

inline void LUPSolve(double** L, double** U, int* P, double* b, int n,
                     double* x) {
  std::vector<double> y(n);
  for (int i = 0; i < n; ++i) {
    double value = b[P[i]];
    for (int j = 0; j < i; ++j) value -= L[i][j] * y[j];
    y[i] = value / L[i][i];
  }
  for (int i = n - 1; i >= 0; --i) {
    double value = y[i];
    for (int j = i + 1; j < n; ++j) value -= U[i][j] * x[j];
    x[i] = value / U[i][i];
  }
}

template <typename T>
using Variable = mdecpp::Variable<T>;

// Gaussian pts and weights, array starts from 0 and row in priori
// ai is the inverse of mass matrix (non-normalized basis)
// Number of GP is the same as the polydegree+1
const double xp[4][4] = {{0., 0., 0., 0.},
                         {-1. / sqrt(3.) / 2., 1. / sqrt(3.) / 2., 0., 0.},
                         {-sqrt(3. / 5.) / 2., 0., sqrt(3. / 5.) / 2., 0.},
                         {-sqrt((3. + 2. * sqrt(6. / 5.)) / 7.) / 2.,
                          -sqrt((3. - 2. * sqrt(6. / 5.)) / 7.) / 2.,
                          sqrt((3. - 2. * sqrt(6. / 5.)) / 7.) / 2.,
                          sqrt((3. + 2. * sqrt(6. / 5.)) / 7.) / 2.}};

const double wt[4][4] = {{1., 0., 0., 0.},
                         {1. / 2., 1. / 2., 0., 0.},
                         {5. / 18., 4. / 9., 5. / 18., 0.},
                         {(18. - sqrt(30.)) / 72., (18. + sqrt(30.)) / 72.,
                          (18. + sqrt(30.)) / 72., (18. - sqrt(30.)) / 72.}};

const double glp[5] = {-sqrt(5. + 2. * sqrt(10. / 7.)) / 6.,
                       -sqrt(5. - 2. * sqrt(10. / 7.)) / 6., 0.,
                       sqrt(5. - 2. * sqrt(10. / 7.)) / 6.,
                       sqrt(5. + 2. * sqrt(10. / 7.)) / 6.};

const double glw[5] = {(322. - 13. * sqrt(70.)) / 1800.,
                       (322. + 13. * sqrt(70.)) / 1800., 64. / 225.,
                       (322. + 13. * sqrt(70.)) / 1800.,
                       (322. - 13. * sqrt(70.)) / 1800.};

const double ai[4] = {1., 12., 180., 2800.};

const double a0[4][4] = {{0., 0., 0., 0.},
                         {1., 0., 0., 0.},
                         {
                             0.,
                             1. / 6.,
                             0.,
                             0.,
                         },
                         {1. / 10., 0., 1. / 60., 0.}};

const double a1[4][4] = {{1., 1. / 2., 1. / 6., 1. / 20.},
                         {1. / 2., 1. / 4., 1. / 12., 1. / 40.},
                         {1. / 6., 1. / 12., 1. / 36., 1. / 120.},
                         {1. / 20., 1. / 40., 1. / 120., 1. / 400.}};

const double a2[4][4] = {{1., -1. / 2., 1. / 6., -1. / 20.},
                         {1. / 2., -1. / 4., 1. / 12., -1. / 40.},
                         {1. / 6., -1. / 12., 1. / 36., -1. / 120.},
                         {1. / 20., -1. / 40., 1. / 120., -1. / 400.}};

const double a3[4][4] = {{1., 1. / 2., 1. / 6., 1. / 20.},
                         {-1. / 2., -1. / 4., -1. / 12., -1. / 40.},
                         {1. / 6., 1. / 12., 1. / 36., 1. / 120.},
                         {-1. / 20., -1. / 40., -1. / 120., -1. / 400.}};

const double a4[4][4] = {{1., -1. / 2., 1. / 6., -1. / 20.},
                         {-1. / 2., 1. / 4., -1. / 12., 1. / 40.},
                         {1. / 6., -1. / 12., 1. / 36., -1. / 120.},
                         {-1. / 20., 1. / 40., -1. / 120., 1. / 400.}};

#endif  // VPFP_GLOBALS_H_
