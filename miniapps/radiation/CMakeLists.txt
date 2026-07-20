# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: miniapps/radiation/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

add_mdecpp_miniapp(radiation1d
  MAIN radiation1d.cc
  EXTRA_HEADERS ../physics_common.h
  LIBRARIES mdecpp)
