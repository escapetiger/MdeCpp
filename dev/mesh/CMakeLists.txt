# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
# All rights reserved. See files LICENSE for details.
#
# File: mesh/CMakeLists.txt
# Author: Yi Cai
# Date: 2025-07-05
# ============================================================================

list(APPEND HDRS 
    grid.h
)

convert_filenames_to_full_paths(HDRS)

set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)