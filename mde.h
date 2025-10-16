// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: mde/mde.h
// Author: Yi Cai
// Date: 2025-11-09
// ============================================================================

#ifndef MDE_H_
#define MDE_H_

#include "core/globals.h"
#include "core/error.h"
#include "core/casts.h"
#include "core/optparser.h"
#include "core/timer.h"
#include "core/memory.h"
#include "core/forall.h"
#include "core/carray.h"
#include "core/uarray.h"

#include "algebra/mspan.h"
#include "algebra/marray.h"
#ifdef MDE_USE_EIGEN
#include "algebra/eigen.h"
#endif

// Geometry layer (Layer 2): Computational geometry toolkits
// #include "geometry/orthotope.h"
// #include "geometry/simplex.h"
// #include "geometry/hypersphere.h"

// Approximation layer (Layer 3): Function approximation toolkits
// #include "approx/interpolation.h"
// #include "approx/basis.h"

// Physics layer (Layer 4): High-level physical simulators
// #include "physics/mesh.h"
// #include "physics/solver.h"

#endif  // MDE_H_
