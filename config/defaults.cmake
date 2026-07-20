# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: config/defaults.cmake
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type: Debug, Release." FORCE)
endif()

# MDECPP options.
option(BUILD_SHARED_LIBS "Enable shared library build of MDECPP" OFF)
set(MDECPP_PRECISION "double" CACHE STRING
    "Floating-point precision to use: single, or double")
option(MDECPP_DEBUG "Enable the debug mode" ON)
option(MDECPP_USE_EXCEPTION "Enable the exceptions" ON)
option(MDECPP_USE_GTEST "Enable the GoogleTest library" ON)
option(MDECPP_USE_EIGEN "Enable the Eigen library" OFF)
option(MDECPP_USE_MKL "Enable the MKL library" OFF)
option(MDECPP_USE_OPENMP "Enable the OpenMP backend" OFF)
option(MDECPP_USE_MPI "Enable the MPI backend" OFF)
option(MDECPP_USE_CUDA "Enable the CUDA backend" OFF)

# Allow a user to disable testing and examples. 
option(MDECPP_USE_TESTING "Enable the ctest framework for testing" ON)
option(MDECPP_USE_EXAMPLES "Build all of the examples" ON)
option(MDECPP_USE_MINIAPPS "Build all of the miniapps" ON)
option(MDECPP_USE_BENCHMARKS "Build all of the benchmarks" OFF)

# Set the target CUDA architecture
set(CUDA_ARCH "sm_86" CACHE STRING "Target CUDA architecture.")

set(MDECPP_DIR ${CMAKE_CURRENT_SOURCE_DIR})
