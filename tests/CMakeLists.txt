# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: tests/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

project(mdecpp_unit_tests NONE)

# Include the source directory for the unit tests
include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR})

set(TESTS_ROOT "${CMAKE_CURRENT_LIST_DIR}")

# =============================================================================
# Build Tests
# =============================================================================

# =============================================================================
# CPU Tests (C++)
# =============================================================================

# Group CPU test files by top-level directory
mdecpp_group_files_by_dir("${TESTS_ROOT}" "unit_test_*.cc" CPU_TEST_DIRS CPU_TEST_SOURCES)

# Build one CPU test executable per directory group
foreach(DIR ${CPU_TEST_DIRS})
  string(MAKE_C_IDENTIFIER "${DIR}" DIR_ID)

  add_mdecpp_unit_test(
    "unit_test_${DIR}"                  # Target name
    "unit_test_main.cc"                 # CPU main file
    "${CPU_TEST_SOURCES_${DIR_ID}}"     # CPU test source files
    "${DIR}."                           # CTest prefix
    ${MDECPP_USE_CUDA}                  # Use CUDA if enabled
    "${TESTS_ROOT}"                     # Tests root directory
  )
endforeach()

# =============================================================================
# GPU Tests (CUDA)
# =============================================================================
if(MDECPP_USE_CUDA)
  # Group GPU-specific test files by top-level directory
  mdecpp_group_files_by_dir("${TESTS_ROOT}" "gpu_unit_test_*.cc" GPU_TEST_DIRS GPU_TEST_SOURCES)

  # Build one GPU test executable per directory group
  foreach(DIR ${GPU_TEST_DIRS})
    string(MAKE_C_IDENTIFIER "${DIR}" DIR_ID)

    add_mdecpp_unit_test(
      "gpu_unit_test_${DIR}"              # Target name
      "gpu_unit_test_main.cc"             # GPU main file
      "${GPU_TEST_SOURCES_${DIR_ID}}"     # GPU test source files
      "${DIR}.gpu."                       # CTest prefix
      ${MDECPP_USE_CUDA}                  # Use CUDA if enabled
      "${TESTS_ROOT}"                     # Tests root directory
    )
  endforeach()
endif()
