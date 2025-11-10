# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: tests/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

project(mdecpp_unit_tests NONE)

set(TESTS_ROOT "${CMAKE_CURRENT_LIST_DIR}")

# Find recursively (relative paths to TESTS_ROOT)
file(GLOB_RECURSE _FOUND_UNIT_TESTS
     RELATIVE "${TESTS_ROOT}"
     "${TESTS_ROOT}/**/unit_test_*.cc")

# Merge with any pre-declared manual list from your original file
set(UNIT_TESTSSRCOURCES ${UNIT_TESTSSRCOURCES} ${_FOUND_UNIT_TESTS})
list(REMOVE_DUPLICATES UNIT_TESTSSRCOURCES)

set(TOP_DIRS)
foreach(SRC ${UNIT_TESTSSRCOURCES})
  # Extract top-level folder name of the relative path
  string(REGEX MATCH "^[^/\\]+" TOP "${SRC}")
  if(NOT TOP)
    # File is directly under tests/ (no subfolder); group name "root"
    set(TOP "root")
  endif()

  # Collect unique groups
  list(FIND TOP_DIRS "${TOP}" IDX)
  if(IDX EQUAL -1)
    list(APPEND TOP_DIRS "${TOP}")
  endif()

  # Make a safe identifier for the variable name
  string(MAKE_C_IDENTIFIER "${TOP}" TOP_ID)
  set(SOURCES_${TOP_ID} ${SOURCES_${TOP_ID}} "${SRC}")
endforeach()

foreach(TOP ${TOP_DIRS})
  string(MAKE_C_IDENTIFIER "${TOP}" TOP_ID)
  set(TEST_TARGET "unit_test_${TOP}")

  # Prefix collected sources with absolute paths
  set(GROUP_SOURCES)
  foreach(S ${SOURCES_${TOP_ID}})
    list(APPEND GROUP_SOURCES "${TESTS_ROOT}/${S}")
  endforeach()
  message("${GROUP_SOURCES}")

  # Build the executable with main + test file
  mdecpp_add_executable(${TEST_TARGET} unit_test_main.cc ${GROUP_SOURCES})

  # Link GoogleTest using old-style variables set by custom FindGTest.cmake
  if (GTEST_FOUND)
    target_link_libraries(${TEST_TARGET} mdecpp ${GTEST_LIBRARIES})
    target_include_directories(${TEST_TARGET} PRIVATE ${GTEST_INCLUDE_DIRS})
  else()
    target_link_libraries(${TEST_TARGET} mdecpp)
    message(WARNING "GoogleTest not found for ${TEST_TARGET}. Configure with -DMDECPP_USE_GTEST=ON and set GTEST_ROOT if needed.")
  endif()

  # Add to the all tests target
  add_dependencies(${MDECPP_ALL_TESTS_TARGET_NAME} ${TEST_TARGET})

  if(GTEST_FOUND)
    include(GoogleTest)
    gtest_discover_tests(${TEST_TARGET}
      DISCOVERY_MODE PRE_TEST
      TEST_PREFIX "${TOP}."
    )
  else()
    # Fallback: run the binary as a single test
    add_test(NAME "${TOP}" COMMAND ${TEST_TARGET})
  endif()
endforeach()
