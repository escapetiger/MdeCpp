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

#include "generic/globals.h"
#include "generic/error.h"
#include "generic/casts.h"
#include "generic/typedefs.h"
#include "generic/concepts.h"
#include "generic/carray.h"
#include "generic/optparser.h"
#include "generic/timer.h"
#include "generic/numeric.h"
#ifdef MDECPP_USE_CUDA
#include "generic/cuda.h"
#endif
#include "generic/device.h"
#include "generic/forall.h"
#include "generic/memory.h"
#include "generic/mshape.h"
#include "generic/mlayout.h"
#include "generic/mindex.h"
#include "generic/miterator.h"
#include "generic/marray.h"

// Note: algebra, random, and functional modules have been removed
// They will be re-added later with the new architecture

#include "random/generator.h"
#include "random/sampler.h"

#include "algebra/algops.h"
#include "algebra/lup.h"
#ifdef MDECPP_USE_EIGEN
#include "algebra/eigen.h"
#endif

#include "functional/linear.h"
#include "functional/nonlinear.h"
#include "functional/basis.h"

#endif  // MDECPP_H_
