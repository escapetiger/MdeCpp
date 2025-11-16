# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: config/user.cmake
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

# Uncomment any of the following lines to manually override automatic detection:
set(MDECPP_USE_GTEST ON)  # Force enable GTest
# set(MDECPP_USE_GTEST OFF) # Force disable GTest
set(MDECPP_USE_EIGEN ON)  # Force enable Eigen
# set(MDECPP_USE_EIGEN OFF) # Force disable Eigen
# set(MDECPP_USE_MKL ON)    # Force enable MKL
# set(MDECPP_USE_MKL OFF)   # Force disable MKL
# set(MDECPP_USE_CUDA ON)   # Force enable CUDA
# set(MDECPP_USE_CUDA OFF)  # Force disable CUDA
# set(CUDA_ARCH "sm_86" CACHE STRING "CUDA architecture")

set(MDECPP_USE_TESTING ON)
set(MDECPP_USE_EXAMPLES OFF)
set(MDECPP_USE_MINIAPPS OFF)