# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
# All rights reserved. See files LICENSE for details.
#
# File: geometry/CMakeLists.txt
# Author: Yi Cai
# Date: 2025-07-05
# ============================================================================

list(APPEND SRCS 
    hypersphere.cc
    orthotope.cc
)

list(APPEND HDRS 
    geometry.h
    hypersphere.h
    orthotope.h
)

convert_filenames_to_full_paths(SRCS)
convert_filenames_to_full_paths(HDRS)

set(SOURCES ${SOURCES} ${SRCS} PARENT_SCOPE)
set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)
