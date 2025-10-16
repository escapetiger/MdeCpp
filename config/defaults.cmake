# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences. 
# All rights reserved. See files LICENSE for details.
# 
# File: config/defaults.cmake
# Author: Yi Cai
# ============================================================================

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type: Debug, Release." FORCE)
endif()

# MDE options.
option(BUILD_SHARED_LIBS "Enable shared library build of MDE" OFF)
set(MDE_PRECISION "double" CACHE STRING
    "Floating-point precision to use: single, or double")
option(MDE_DEBUG "Enable the debug mode" ON)
option(MDE_USE_EXCEPTIONS "Enable the exceptions" ON)
option(MDE_USE_GTEST "Enable the GoogleTest library" OFF)
option(MDE_USE_EIGEN "Enable the Eigen library" OFF)
option(MDE_USE_MKL "Enable the MKL library" OFF)
option(MDE_USE_OPENMP "Enable the OpenMP backend" OFF)
option(MDE_USE_MPI "Enable the MPI backend" OFF)
option(MDE_USE_CUDA "Enable the CUDA backend" OFF)

# Allow a user to disable testing and examples. 
option(MDE_USE_TESTING "Enable the ctest framework for testing" ON)
option(MDE_USE_EXAMPLES "Build all of the examples" ON)
option(MDE_USE_MINIAPPS "Build all of the miniapps" OFF)

# Set the target CUDA architecture
set(CUDA_ARCH "sm_86" CACHE STRING "Target CUDA architecture.")

set(MDE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

