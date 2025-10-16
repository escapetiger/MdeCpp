# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences. 
# All rights reserved. See files LICENSE for details.
#
# File: config/config.mk.in
# Author: Yi Cai
# ============================================================================

# Variables corresponding to defines in config.hpp (YES, NO, or value)
MDE_VERSION          = 10000
MDE_VERSION_STRING   = 1.0.0
MDE_SOURCE_DIR       = /home/yicai/repo/develop/MdeCpp
MDE_INSTALL_DIR      = /usr/local
MDE_GIT_STRING       = (unknown)
MDE_USE_DOUBLE       = YES
MDE_USE_SINGLE       = NO
MDE_DEBUG            = YES
MDE_USE_EXCEPTIONS   = YES
MDE_USE_GTEST        = NO
MDE_USE_EIGEN        = NO
MDE_USE_MKL          = NO
MDE_USE_OPENMP       = NO
MDE_USE_MPI          = NO
MDE_USE_CUDA         = YES

# Compiler, compile options, and link options
MDE_CXX       = /usr/bin/c++
MDE_HOST_CXX  = /usr/bin/c++
MDE_CPPFLAGS  = 
MDE_CXXFLAGS  = -std=c++20 -O3 -DNDEBUG
MDE_TPLFLAGS  = 
MDE_INCFLAGS  = -I$(MDE_INC_DIR) $(MDE_TPLFLAGS)
MDE_PICFLAG   = 
MDE_FLAGS     = $(MDE_CPPFLAGS) $(MDE_CXXFLAGS) $(MDE_INCFLAGS)
MDE_EXT_LIBS  = 
MDE_LIBS      = -L$(MDE_LIB_DIR) -lmde $(MDE_EXT_LIBS)
MDE_LIB_FILE  = $(MDE_LIB_DIR)/libmde.a
MDE_STATIC    = YES
MDE_SHARED    = NO
MDE_BUILD_TAG = Linux-6.6.87.2-microsoft-standard-WSL2
MDE_PREFIX    = /usr/local
MDE_INC_DIR   = /home/yicai/repo/develop/MdeCpp/build
MDE_LIB_DIR   = /home/yicai/repo/develop/MdeCpp/build

# Location of test.mk
MDE_TEST_MK = /home/yicai/repo/develop/MdeCpp/config/test.mk

# Command used to launch MPI jobs
MDE_MPIEXEC    = mpirun
MDE_MPIEXEC_NP = -np
MDE_MPI_NP     = 

# The NVCC compiler cannot link with -x=cu
MDE_LINK_FLAGS := $(filter-out -x=cu -xhip, $(MDE_FLAGS))

# Optional extra configuration
MDE_BUILD_DIR ?= /home/yicai/repo/develop/MdeCpp/build
