# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
# All rights reserved. See files LICENSE for details.
#
# File: lrte/CMakeLists.txt
# Author: Yi Cai
# Date: 2025-07-05
# ============================================================================

add_mde_miniapp(lrte
    MAIN main.cc config.cc
    LIBRARIES mde)
