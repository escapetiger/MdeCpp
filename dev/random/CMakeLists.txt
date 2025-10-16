# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
# All rights reserved. See files LICENSE for details.
#
# File: random/CMakeLists.txt
# Author: Yi Cai
# Date: 2025-11-10
# ============================================================================

list(APPEND HDRS 
    prime.h
    permutation.h
    generator.h
    sampler.h
)

convert_filenames_to_full_paths(HDRS)

set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)