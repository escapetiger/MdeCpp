# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
# All rights reserved. See files LICENSE for details.
#
# File: fem/CMakeLists.txt
# Author: Yi Cai
# Date: 2025-11-11
# ============================================================================

list(APPEND HDRS 
    basis.h
    finite_element.h
)

convert_filenames_to_full_paths(HDRS)

set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)