// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: cmake/config.h.in
// Author: Yi Cai
// ============================================================================

#ifndef MDE_CMAKE_CONFIG_H_IN_
#define MDE_CMAKE_CONFIG_H_IN_

// MDE version: integer of the form: (major*100 + minor)*100 + patch.
#define MDE_VERSION @MDE_VERSION @

// MDE version string of the form "3.3" or "3.3.1".
#define MDE_VERSION_STRING "1.0.0"

// MDE version type, see the MDE_VERSION_TYPE_* constants below.
#define MDE_VERSION_TYPE ((MDE_VERSION) % 2)

// MDE version type constants.
#define MDE_VERSION_TYPE_RELEASE 0
#define MDE_VERSION_TYPE_DEVELOPMENT 1

// Separate MDE version numbers for major, minor, and patch.
#define MDE_VERSION_MAJOR ((MDE_VERSION) / 10000)
#define MDE_VERSION_MINOR (((MDE_VERSION) / 100) % 100)
#define MDE_VERSION_PATCH ((MDE_VERSION) % 100)

// MDE source directory.
#define MDE_SOURCE_DIR "/home/yicai/repo/develop/MdeCpp"

// MDE install directory.
#define MDE_INSTALL_DIR "/usr/local"

// Description of the git commit used to build MDE.
#define MDE_GIT_STRING "(unknown)"

// Enable shared library build of MDE.
/* #undef MDE_SHARED_BUILD */

// Use double precision floating point type
#define MDE_USE_DOUBLE

// Use single precision floating point type
/* #undef MDE_USE_SINGLE */

// Enable the debug mode
#define MDE_DEBUG

// Enable the use of exceptions
#define MDE_USE_EXCEPTIONS

// Enable interface to the GoogleTest library
/* #undef MDE_USE_GTEST */

// Enable interface to the Eigen library
/* #undef MDE_USE_EIGEN */

// Enable interface to the MKL library
/* #undef MDE_USE_MKL */

// Enable the OpenMP backend
/* #undef MDE_USE_OPENMP */

// Enable the MPI backend
/* #undef MDE_USE_MPI */

// Build the NVIDIA GPU/CUDA-enabled version of the MDE library.
// Requires a CUDA compiler (nvcc).
#define MDE_USE_CUDA

#endif  // MDE_CMAKE_CONFIG_H_IN_
