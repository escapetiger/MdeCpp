# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: modules/FindGTest.cmake
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================


# Main directories and suffixes to search for GTest
set(GTest_DIR_VAR "GTEST_ROOT")  # Environment variable, typically GTEST_ROOT
set(GTest_IncSuffixes "include" "include/gtest" "include/googletest")
set(GTest_LibSuffixes "lib" "lib64")

# gtest header
set(GTest_Header "gtest/gtest.h")

# Define the generic gtest library to locate
set(GTest_Lib "gtest")

# Documentation strings for the library
set(GTest_LibDoc "GoogleTest library")

include(MdeCppCmakeUtilities)
mdecpp_find_package(
    "GTest"                 # Package name
    "GTEST"                 # Prefix
    "${GTest_DIR_VAR}"      # Include directory
    "${GTest_IncSuffixes}"  # Include suffixes
    "${GTest_Header}"       # Header
    "${GTest_LibSuffixes}"  # Library suffixes
    "${GTest_Lib}"          # Library
    "GoogleTest headers"    # Include docstring
    "GoogleTest library"    # Library docstring
)

# Include the found GTes headers, if successful
if (GTEST_FOUND)
    include_directories(${GTEST_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "GoogleTest not found. Please install GoogleTest or specify GTEST_ROOT.")
endif()