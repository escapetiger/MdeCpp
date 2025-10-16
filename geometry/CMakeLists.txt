# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
# All rights reserved. See files LICENSE for details.
#
# File: geometry/CMakeLists.txt
# Author: Yi Cai
# ============================================================================

list(APPEND SRCS
    # Add .cc files here as they are implemented
)

list(APPEND HDRS
    # Add .h files here as they are implemented
)

convert_filenames_to_full_paths(SRCS)
convert_filenames_to_full_paths(HDRS)

set(SOURCES ${SOURCES} ${SRCS} PARENT_SCOPE)
set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)
