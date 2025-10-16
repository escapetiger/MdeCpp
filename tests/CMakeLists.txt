# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences. 
# All rights reserved. See files LICENSE for details.
# 
# File: unit/CMakeLists.txt
# Author: Yi Cai
# Date: 2025-11-09
# ============================================================================

project(mde_unit_tests NONE)

set(UNIT_TESTS_SRCS

)

add_executable(unit_tests unit_tests_main.cc ${UNIT_TESTS_SRCS})

target_link_libraries(unit_tests mde)

add_dependencies(${MDE_ALL_TESTS_TARGET_NAME} unit_tests)

# Create a test called 'unit_tests' that runs the 'unit_tests' executable.
# The unit tests can be built and run separately from the rest of the tests:
#   make unit_testt
#   ctest -R unit_tests [-V]
add_test(NAME unit_tests COMMAND unit_tests)