// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/mdecpp.h
// Author: Yi Cai
// ============================================================================

#ifndef MDECPP_H_
#define MDECPP_H_

#include "config/config.h"

#include "generic/core/globals.h"
#include "generic/core/error.h"
#include "generic/core/casts.h"
#include "generic/core/string.h"
#include "generic/array/carray.h"
#include "generic/utility/config.h"
#include "generic/utility/optparser.h"
#include "generic/utility/timer.h"
#include "generic/core/numeric.h"
#ifdef MDECPP_USE_CUDA
#include "generic/device/cuda.h"
#endif
#include "generic/device/device.h"
#include "generic/device/forall.h"
#include "generic/device/memory.h"
#include "generic/array/mshape.h"
#include "generic/array/mlayout.h"
#include "generic/array/mindex.h"
#include "generic/array/miterator.h"
#include "generic/array/marray.h"

#include "random/generator.h"
#include "random/sampler.h"

#include "algebra/blas.h"
#include "algebra/decomp.h"
#include "algebra/lapack.h"
#ifdef MDECPP_USE_EIGEN
#include "algebra/eigen.h"
#endif

#include "functional/linear.h"
#include "functional/nonlinear.h"
#include "functional/basis.h"

#include "geometry/gobject.h"
#include "geometry/polytope.h"
#include "geometry/sphere.h"
#include "geometry/ball.h"
#include "geometry/simplex.h"
#include "geometry/orthotope.h"
#include "geometry/intersector.h"

#include "integrate/integrate.h"

#include "mesh/mesh.h"

#include "fem/fem.h"

#include "odeint/odeint.h"

#include "analyze/analyze.h"

#include "visualize/visualize.h"

#include "simulate/simulate.h"

#endif  // MDECPP_H_
