# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences. 
# All rights reserved. See files LICENSE for details.
# 
# File: config/CMakeLists.txt
# Author: Yi Cai
# ============================================================================

set(HDRS config.h)

convert_filenames_to_full_paths(HDRS)

set(HEADERS ${HEADERS} ${HDRS} PARENT_SCOPE)