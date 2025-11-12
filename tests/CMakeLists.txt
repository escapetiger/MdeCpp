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
#
# Test files follow the naming convention: unit_test_*.cc
# - Each unit_test_*.cc file contains tests that run on both CPU and GPU
#   using GoogleTest's typed test framework (TYPED_TEST_SUITE)
# - Tests are automatically parameterized over CPUMemory and GPUMemory types
# - When CUDA is disabled, tests run only on CPU
#
# Example test structure:
#   template <typename MemType>
#   using MyTest = MemoryTestFixture<MemType>;
#   TYPED_TEST_SUITE(MyTest, AllMemoryTypes);
#   TYPED_TEST(MyTest, TestName) { ... }
#
# This generates:
#   - MyTest/CPUMemory.TestName (always)
#   - MyTest/GPUMemory.TestName (only when CUDA is enabled)
# =============================================================================

# Group test files by top-level directory
mdecpp_group_files_by_dir("${TESTS_ROOT}" "unit_test_*.cc" TEST_DIRS TEST_SOURCES)

# Build one test executable per directory group
foreach(DIR ${TEST_DIRS})
  string(MAKE_C_IDENTIFIER "${DIR}" DIR_ID)

  add_mdecpp_unit_test(
    "unit_test_${DIR}"                  # Target name
    "unit_test_main.cc"                 # Test main file
    "${TEST_SOURCES_${DIR_ID}}"         # Test source files
    "${DIR}."                           # CTest prefix
    ${MDECPP_USE_CUDA}                  # Use CUDA if enabled
    "${TESTS_ROOT}"                     # Tests root directory
  )
endforeach()
