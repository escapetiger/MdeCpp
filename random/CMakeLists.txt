# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: random/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

list(APPEND SRCS
    permutation.cc
    sobol.cc
)

list(APPEND HDRS
    generator.h
    permutation.h
    sampler.h
    pseudo.h
    latin.h
    halton.h
    hammersley.h
    sobol.h
    normal.h
    spherical.h
)

convert_filenames_to_full_paths(SRCS)
convert_filenames_to_full_paths(HDRS)

set(SOURCES ${SOURCES} ${SRCS} PARENT_SCOPE)
set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)
