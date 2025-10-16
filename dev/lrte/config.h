// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: lrte/config.h
// Author: Yi Cai
// Date: 2025-07-05
// ============================================================================

#ifndef MINIAPPS_LRTE_CONFIG_H_
#define MINIAPPS_LRTE_CONFIG_H_

#include <array>

#include "mde.h"

static constexpr const char* kTmpPath = "tmp/";   ///< Path to temporary data
static constexpr const char* kOutPath = "data/";  ///< Path to output data
static constexpr const char* kDataExt = ".txt";   ///< Extension of data files

struct Config {
  int id;                 ///< Problem ID
  int order_t;            ///< Temporal accuracy
  int order_x;            ///< Spatial accuracy
  std::array<int, 3> nx;  ///< Spatial resolution
  std::array<int, 2> nv;  ///< Velocity resolution
  mde::real_t cfl;          ///< CFL number
  mde::real_t t_final;      ///< Final time
  int nth;                ///< number of threads
};

#endif  // MINIAPPS_LRTE_CONFIG_H_
