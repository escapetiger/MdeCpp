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
    device.cc
    memory.cc
    uarray.cc
    dsmarray.cc
)

list(APPEND HDRS
    globals.h
    error.h
    casts.h
    concepts.h
    typedefs.h
    operators.h
    carray.h
    optparser.h
    timer.h
    numeric.h
    cuda.h
    device.h
    forall.h
    memory.h
    uarray.h
    mshape.h
    mlayout.h
    mindex.h
    miterator.h
    mobject.h
    mobject_impl.h
    dsmarray.h
    dsmarray_impl.h
    spmarray.h
    spmarray_impl.h
    expr.h
)

convert_filenames_to_full_paths(SRCS)
convert_filenames_to_full_paths(HDRS)

set(SOURCES ${SOURCES} ${SRCS} PARENT_SCOPE)
set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)
