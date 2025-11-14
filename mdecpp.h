// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/mdecpp.h
// Author: Yi Cai
// ============================================================================

#ifndef MDECPP_H_
#define MDECPP_H_

#include "generic/globals.h"
#include "generic/error.h"
#include "generic/casts.h"
#include "generic/optparser.h"
#include "generic/timer.h"
#include "generic/numeric.h"
#include "generic/forall.h"
#include "generic/carray.h"
#include "generic/uarray.h"
#include "generic/mspan.h"
#include "generic/mindex.h"
#include "generic/marray.h"

#include "algebra/algops.h"
#include "algebra/lup.h"

#ifdef MDECPP_USE_EIGEN
#include "algebra/eigen.h"
#endif

#include "random/generator.h"
#include "random/sampler.h"

#endif  // MDECPP_H_
