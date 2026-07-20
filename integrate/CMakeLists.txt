# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: integrate/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

list(APPEND SRCS
)

list(APPEND HDRS
    integration_rule.h
    quadrature.h
    orthotope_rule.h
    sphere_rule.h
    monte_carlo_rule.h
    lebedev_tables.h
    lebedev_rule.h
    integrator.h
    multi_level_integrator.h
    integrate.h
)

convert_filenames_to_full_paths(SRCS)
convert_filenames_to_full_paths(HDRS)

set(SOURCES ${SOURCES} ${SRCS} PARENT_SCOPE)
set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)
