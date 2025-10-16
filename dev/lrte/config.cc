// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: lrte/config.cc
// Author: Yi Cai
// Date: 2025-07-05
// ============================================================================

#include "config.h"

// optional global variables
int kProblemId = 1;                             ///< Problem ID
int kOrderT = 1;                                ///< Temporal accuracy
int kOrderX = 1;                                ///< Spatial accuracy
std::array<int, 3> kNx = std::array<int, 3>();  ///< Spatial resolution
std::array<int, 2> kNv = std::array<int, 2>();  ///< Velocity resolution
mde::real_t kCfl = 0.5;                           ///< CFL number
mde::real_t kT = 0.0;                             ///< Final time
mde::real_t kEpsilon = 1.0;                       ///< Scaling parameter
int kNth = 1;                                   ///< number of threads
