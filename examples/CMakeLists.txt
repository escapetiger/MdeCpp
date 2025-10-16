# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences. 
# All rights reserved. See files LICENSE for details.
# 
# File: examples/CMakeLists.txt
# Author: Yi Cai
# Date: 2025-11-09
# ============================================================================

list(APPEND ALL_EXE_SRCS 
)
if (MDE_USE_CUDA)
list(APPEND ALL_EXE_SRCS 
    ex0p.cu
    ex1p.cu
    ex2p.cu
)
endif()

# Include the source directory where mde.h is.
include_directories(BEFORE ${PROJECT_BINARY_DIR})

# Add one executable per .cc file
add_mde_examples(ALL_EXE_SRCS)

