# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: generic/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

# Core sources and headers
list(APPEND SRCS
    core/globals.cc
    core/error.cc
    core/casts.cc
    core/numeric.cc
)

list(APPEND HDRS
    core/globals.h
    core/error.h
    core/casts.h
    core/string.h
    core/operators.h
    core/numeric.h
)

# Device sources and headers
list(APPEND SRCS
    device/cuda.cc
    device/device.cc
    device/memory.cc
)

list(APPEND HDRS
    device/cuda.h
    device/device.h
    device/forall.h
    device/memory.h
    device/memory_impl.h
)

# Array sources and headers
list(APPEND SRCS
    array/uarray.cc
    array/dsmarray.cc
)

list(APPEND HDRS
    array/carray.h
    array/uarray.h
    array/forwards.h
    array/concepts.h
    array/mshape.h
    array/mlayout.h
    array/mindex.h
    array/miterator.h
    array/mobject.h
    array/mobject_impl.h
    array/dsmarray.h
    array/dsmarray_impl.h
    array/spmarray.h
    array/spmarray_impl.h
    array/spmlayout.h
    array/spmindex.h
    array/spmiterator.h
    array/expr.h
    array/marray.h
)

# Utility sources and headers
list(APPEND SRCS
    utility/config.cc
    utility/optparser.cc
    utility/timer.cc
)

list(APPEND HDRS
    utility/config.h
    utility/optparser.h
    utility/timer.h
)

convert_filenames_to_full_paths(SRCS)
convert_filenames_to_full_paths(HDRS)

set(SOURCES ${SOURCES} ${SRCS} PARENT_SCOPE)
set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)
