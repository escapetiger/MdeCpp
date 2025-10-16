# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences. 
# All rights reserved. See files LICENSE for details.
# 
# File: core/CMakeLists.txt
# Author: Yi Cai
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
)

list(APPEND HDRS 
    globals.h
    error.h 
    casts.h
    optparser.h
    timer.h
    cuda.h
    memory.h
    device.h
    forall.h
    uarray.h
    carray.h
)

convert_filenames_to_full_paths(SRCS)
convert_filenames_to_full_paths(HDRS)

set(SOURCES ${SOURCES} ${SRCS} PARENT_SCOPE)
set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)
