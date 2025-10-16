# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
# All rights reserved. See files LICENSE for details.
#
# File: integrate/CMakeLists.txt
# Author: Yi Cai
# Date: 2025-11-10
# ============================================================================

list(APPEND HDRS 
    orthotope.h 
    sphere.h
    transform.h
    intrule.h
    quadrature.h
    lebedev.h
)

convert_filenames_to_full_paths(HDRS)

set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)