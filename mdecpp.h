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
#include "generic/memory.h"
#include "generic/forall.h"
#include "generic/carray.h"
#include "generic/uarray.h"

#include "algebra/lup.h"
// #include "algebra/mspan.h"
// #include "algebra/marray.h"

#ifdef MDECPP_USE_EIGEN
#include "algebra/eigen.h"
#endif

#endif  // MDECPP_H_
