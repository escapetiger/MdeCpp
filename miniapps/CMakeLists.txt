# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: miniapps/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

# Include the source directory where mdecpp.h is. 
include_directories(BEFORE ${PROJECT_BINARY_DIR})

set(MINIAPPS_COMMON_SOURCES "")
set(MINIAPPS_COMMON_HEADERS "")

add_subdirectory(vpfp)