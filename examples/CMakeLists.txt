# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: examples/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

list(APPEND ALL_EXE_SRCS 
)
if (MDECPP_USE_CUDA)
list(APPEND ALL_EXE_SRCS 
    ex0p.cu
    ex1p.cu
    ex2p.cu
)
endif()

# Include the source directory where mdecpp.h is.
include_directories(BEFORE ${PROJECT_BINARY_DIR})

# Add one executable per .cc file
add_mdecpp_examples(ALL_EXE_SRCS)

