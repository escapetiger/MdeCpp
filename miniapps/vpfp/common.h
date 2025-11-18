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

#include <string>
#include <filesystem>

#include "mdecpp.h"

using mdecpp::Delete;
using mdecpp::FuzzyEqual;
using mdecpp::FuzzyLt;
using mdecpp::LUP;
using mdecpp::LUPSolve;
using mdecpp::merr;
using mdecpp::mout;
using mdecpp::New;
using mdecpp::OptionParser;
using mdecpp::Print;
using mdecpp::Timer;
using mdecpp::TimeUnit;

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
