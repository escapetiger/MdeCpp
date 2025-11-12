# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: generic/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

list(APPEND SRCS
    globals.cc
    error.cc
    casts.cc
    optparser.cc
    timer.cc
    cuda.cc
    memory.cc
    device.cc
    uarray.cc
    marray.cc
)

list(APPEND HDRS
    globals.h
    error.h
    casts.h
    numeric.h
    optparser.h
    timer.h
    cuda.h
    memory.h
    device.h
    forall.h
    uarray.h
    carray.h
    mspan.h
    mindex.h
    marray.h
)

convert_filenames_to_full_paths(SRCS)
convert_filenames_to_full_paths(HDRS)

set(SOURCES ${SOURCES} ${SRCS} PARENT_SCOPE)
set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)
