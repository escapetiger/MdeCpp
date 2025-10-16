# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
# All rights reserved. See files LICENSE for details.
#
# File: mde/miniapps/CMakeLists.txt
# Author: Yi Cai
# Date: 2025-07-05
# ============================================================================

# Include the source directory where mde.h is. 
include_directories(BEFORE ${PROJECT_BINARY_DIR})

set(MINIAPPS_COMMON_SOURCES "")
set(MINIAPPS_COMMON_HEADERS "")

# add_subdirectory(lrte)