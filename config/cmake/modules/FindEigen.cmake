# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences. 
# All rights reserved. See files LICENSE for details.
# 
# File: modules/FindEigen.cmake
# Author: Yi Cai
# ============================================================================

include(MdeCmakeUtilities)
mde_find_package(
    "Eigen"                 # Package name
    "EIGEN"                 # Prefix
    "EIGEN3_INCLUDE_DIR"    # Include directory
    ""                      # Include suffixes
    "Eigen/Dense"           # Header
    ""                      # Library suffixes
    ""                      # Library
    "Eigen header files"    # Include docstring
    ""                      # Library docstring
)

# Include the found Eigen headers, if successful
if (EIGEN_FOUND)
    include_directories(${EIGEN_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "Eigen not found. Please install Eigen or specify EIGEN3_INCLUDE_DIR.")
endif()