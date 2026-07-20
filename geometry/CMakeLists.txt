# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: geometry/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

list(APPEND SRCS
)

list(APPEND HDRS
    gobject.h
    polytope.h
    ball.h
    sphere.h
    simplex.h
    orthotope.h
    intersector.h
)

convert_filenames_to_full_paths(SRCS)
convert_filenames_to_full_paths(HDRS)

set(SOURCES ${SOURCES} ${SRCS} PARENT_SCOPE)
set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)
