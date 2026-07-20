# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: MdeCpp/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
#
# Modified from https://github.com/mfem/mfem/blob/master/CMakeLists.txt
# ============================================================================

cmake_minimum_required(VERSION 3.25.2)
message(STATUS "CMake version: ${CMAKE_VERSION}")
set(USER_CONFIG "${CMAKE_CURRENT_SOURCE_DIR}/config/user.cmake" CACHE PATH "Path to optional user configuration file.")

# Require C++20 and disable compiler-specific extensions
set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard to use.")
set(CMAKE_CXX_STANDARD_REQUIRED ON CACHE BOOL "Force the use of the chosen C++ standard.")
set(CMAKE_CXX_EXTENSIONS OFF CACHE BOOL "Enable C++ standard extensions.")

# Load user settings after the defaults
include("${CMAKE_CURRENT_SOURCE_DIR}/config/defaults.cmake")
include("${USER_CONFIG}" OPTIONAL RESULT_VARIABLE USER_CONFIG_LOADED)
if (USER_CONFIG_LOADED)
    set(USER_CONFIG_LOADED "LOADED")
endif()
message(STATUS "Loading USER_CONFIG = ${USER_CONFIG} (${USER_CONFIG_LOADED})")

# User configuration files often set options as regular variables, e.g.
# `set(MDECPP_USE_CUDA ON)`. Mirror those values back into the cache so CMake's
# reported options, generated config headers, and build logic stay consistent.
function(mdecpp_sync_bool_cache name doc)
  if (DEFINED ${name})
    set(${name} "${${name}}" CACHE BOOL "${doc}" FORCE)
  endif()
endfunction()

mdecpp_sync_bool_cache(BUILD_SHARED_LIBS
  "Enable shared library build of MDECPP")
mdecpp_sync_bool_cache(MDECPP_DEBUG "Enable the debug mode")
mdecpp_sync_bool_cache(MDECPP_USE_EXCEPTION "Enable the exceptions")
mdecpp_sync_bool_cache(MDECPP_USE_GTEST "Enable the GoogleTest library")
mdecpp_sync_bool_cache(MDECPP_USE_EIGEN "Enable the Eigen library")
mdecpp_sync_bool_cache(MDECPP_USE_MKL "Enable the MKL library")
mdecpp_sync_bool_cache(MDECPP_USE_OPENMP "Enable the OpenMP backend")
mdecpp_sync_bool_cache(MDECPP_USE_MPI "Enable the MPI backend")
mdecpp_sync_bool_cache(MDECPP_USE_CUDA "Enable the CUDA backend")
mdecpp_sync_bool_cache(MDECPP_USE_TESTING "Enable the ctest framework for testing")
mdecpp_sync_bool_cache(MDECPP_USE_EXAMPLES "Build all of the examples")
mdecpp_sync_bool_cache(MDECPP_USE_MINIAPPS "Build all of the miniapps")
mdecpp_sync_bool_cache(MDECPP_USE_BENCHMARKS "Build all of the benchmarks")

# Allow overwriting of the compiler by setting CXX/MPICXX on the command line or
# in user.cmake.
if (NOT CMAKE_CXX_COMPILER)
  if (CXX)
    set(CMAKE_CXX_COMPILER ${CXX})
    # Avoid some issues when CXX is defined
    unset(CXX)
    unset(CXX CACHE)
  endif()
  if (MDECPP_USE_MPI AND MPICXX)
    # In parallel MPICXX takes precedence, if defined.
    set(CMAKE_CXX_COMPILER ${MPICXX})
    # Setting the variables below circumvents autodetection, see FindMPI.cmake.
    set(MPI_CXX_INCLUDE_PATH "")
    set(MPI_CXX_LIBRARIES "")
  endif()
endif()

#-------------------------------------------------------------------------------
# Project name and version
#-------------------------------------------------------------------------------
project(mdecpp NONE)
# Current version of MDECPP, see also `makefile`.
#   MDECPP_VERSION = (string)
#   MDECPP_VERSION = (int)   [automatically derived from MDECPP_VERSION]
set(${PROJECT_NAME}_VERSION 1.0.0)

# Prohibit in-source build
if (${PROJECT_SOURCE_DIR} STREQUAL ${PROJECT_BINARY_DIR})
    message(FATAL_ERROR "MDECPP does not support in-source CMake builds at this time.")
endif()

# Enable languages.
enable_language(CXX)
if (MINGW)
   # MinGW GCC does not expose the functions jn/_jn, yn/_yn (used in Example
   # 25/25p) unless we use '-std=gnu++11':
   set(CMAKE_CXX_EXTENSIONS ON
      CACHE BOOL "Enable C++ standard extensions." FORCE)
endif()

# CMake needs to know where to find things
set(MDECPP_CMAKE_PATH ${PROJECT_SOURCE_DIR}/config)
set(CMAKE_MODULE_PATH ${MDECPP_CMAKE_PATH}/cmake/modules)

# Load MDECPP CMake utilities.
include(MdeCppCmakeUtilities)

if (MDECPP_USE_CUDA)
   # CUDAToolkit was added in CMake 3.17, so we require at least CMake 3.17 when
   # CUDA is enabled:
   if (CMAKE_VERSION VERSION_LESS 3.17.0)
      message(FATAL_ERROR "CUDA support requires CMake >= 3.17")
   endif()
   # Use ${CMAKE_CXX_COMPILER} as the cuda host compiler.
   if (NOT CMAKE_CUDA_HOST_COMPILER)
      set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
   endif()
   if (CMAKE_VERSION VERSION_LESS 3.18.0)
      set(CUDA_FLAGS "-arch=${CUDA_ARCH} ${CUDA_FLAGS}")
   elseif (NOT CMAKE_CUDA_ARCHITECTURES)
      string(REGEX REPLACE "^sm_" "" ARCH_NUMBER "${CUDA_ARCH}")
      if ("${CUDA_ARCH}" STREQUAL "sm_${ARCH_NUMBER}")
         set(CMAKE_CUDA_ARCHITECTURES "${ARCH_NUMBER}")
      else()
         message(FATAL_ERROR "Unknown CUDA_ARCH: ${CUDA_ARCH}")
      endif()
   else()
      set(CUDA_ARCH "CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")
   endif()
   message(STATUS "Using CUDA architecture: ${CUDA_ARCH}")
   enable_language(CUDA)
   if (CMAKE_VERSION VERSION_LESS 3.18.0)
     # backup try to detect if this is clang or nvcc
     if(CMAKE_CUDA_COMPILER MATCHES "nvcc$")
       # nvcc
       set(MDECPP_CUDA_COMPILER_IS_NVCC ON)
       set(CUDA_FLAGS "${CUDA_FLAGS} --expt-extended-lambda --expt-relaxed-constexpr")
     endif()
   else()
     if (CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
       # nvcc
       set(MDECPP_CUDA_COMPILER_IS_NVCC ON)
       set(CUDA_FLAGS "${CUDA_FLAGS} --expt-extended-lambda --expt-relaxed-constexpr")
     endif()
   endif()
   set(CMAKE_CUDA_STANDARD ${CMAKE_CXX_STANDARD} CACHE STRING
      "CUDA standard to use.")
   set(CMAKE_CUDA_STANDARD_REQUIRED ON CACHE BOOL
      "Force the use of the chosen CUDA standard.")
   set(CMAKE_CUDA_EXTENSIONS OFF CACHE BOOL "Enable CUDA standard extensions.")
   set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${CUDA_FLAGS}")
   find_package(CUDAToolkit REQUIRED)
   set(CUSPARSE_FOUND TRUE)
   set(CUBLAS_FOUND TRUE)
   # Initialize CUSPARSE_LIBRARIES and CUBLAS_LIBRARIES:
   mdecpp_culib_set_libraries(CUSPARSE cusparse)
   mdecpp_culib_set_libraries(CUBLAS cublas)
   if (MDECPP_USE_EIGEN)
      # Suppress Eigen warnings about unsupported CUDA versions
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -diag-suppress=20012,20014")
   endif()
endif()

string(TOUPPER "${PROJECT_NAME}" PROJECT_NAME_UC)
mdecpp_version_to_int(${${PROJECT_NAME}_VERSION} ${PROJECT_NAME_UC}_VERSION)
set(${PROJECT_NAME_UC}_VERSION_STRING ${${PROJECT_NAME}_VERSION})
if (EXISTS ${PROJECT_SOURCE_DIR}/.git)
   execute_process(
     COMMAND git describe --all --long --abbrev=40 --dirty --always
     WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
     OUTPUT_VARIABLE ${PROJECT_NAME_UC}_GIT_STRING
     ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
if (NOT ${PROJECT_NAME_UC}_GIT_STRING)
   set(${PROJECT_NAME_UC}_GIT_STRING "(unknown)")
endif()

#-------------------------------------------------------------------------------
# Process configuration options
#-------------------------------------------------------------------------------

# MDECPP_PRECISION -> MDECPP_USE_SINGLE, MDECPP_USE_DOUBLE
if (MDECPP_PRECISION MATCHES "^(double|Double|DOUBLE)$")
  set(MDECPP_USE_SINGLE OFF)
  set(MDECPP_USE_DOUBLE ON)
elseif (MDECPP_PRECISION MATCHES "^(single|Single|SINGLE)$")
  set(MDECPP_USE_SINGLE ON)
  set(MDECPP_USE_DOUBLE OFF)
else()
  message(FATAL_ERROR " *** Invalid floating-point precision: "
    "MDECPP_PRECISION = ${MDECPP_PRECISION}")
endif()
message(STATUS "Floating-point precision: MDECPP_PRECISION = ${MDECPP_PRECISION}")

# Debugging mode
if (CMAKE_BUILD_TYPE MATCHES "Debug|debug|DEBUG")
  # set(CMAKE_CXX_FLAGS_DEBUG "-g")
endif()

# Shared build on Windows
if (WIN32 AND BUILD_SHARED_LIBS)
  # CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS works only with MSVC?
  set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON CACHE BOOL
      "Automatically export symbols for shared Windows DLL build")
  # Place all .dll and .exe files in the same sub-directory, 'bin/<config>', of
  # the build directory, so that the .exe files can find the .dll files at
  # runtime:
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
  # Note: CMake tests are run from the build-tree sub-directory where the test
  # is defined, e.g. <build-dir>/tests/unit, so hard coded paths to meshes still
  # work fine.
  # Not strictly necessary:
  # set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
  # set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()

# OpenMP
if (MDECPP_USE_OPENMP)
  find_package(OpenMP REQUIRED)
  set(OPENMP_LIBRARIES ${OpenMP_CXX_LIBRARIES})
  if(APPLE)
    # On macOS, the compiler needs additional help to find the <omp.h> header.
    # See issue #2642 for more information.
    set(OPENMP_INCLUDE_DIRS ${OpenMP_CXX_INCLUDE_DIRS})
  endif(APPLE)
  if (OPENMP_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
  endif()
endif()

# Eigen
if (MDECPP_USE_EIGEN)
  find_package(Eigen REQUIRED)
endif()

# MKL
if (MDECPP_USE_MKL)
  set(BLA_DEFINITIONS)
  if ("$ENV{MKLROOT}" STREQUAL "")
      message(FATAL_ERROR "MKLROOT is not set. Please source the Intel MKL mklvars.sh file.")
  endif()
  option(MKL_USE_parallel "Use MKL parallel" True)
  option(MKL_USE_sdl "Single Dynamic Library or static/dynamic" False)
  set(MKL_USE_interface "lp64" CACHE STRING "for Intel(R)64 compatible arch: ilp64/lp64 or for ia32 arch: cdecl/stdcall")
  if (BLA_VENDOR MATCHES "_seq")
      set(MKL_USE_parallel OFF)
  else()
      set(MKL_USE_parallel ON)
  endif()
  find_package(MKL REQUIRED)
  if (MKL_FOUND)
      message(STATUS "MKL found")
      list(APPEND INCLUDE_DIRS ${MKL_INCLUDE_DIR})
      list(APPEND LIBRARY_DIRS ${MKL_LIBRARIES})
      if (EIGEN_FOUND)
          add_definitions(-DUSE_EIGEN_MKL)
      endif()
      if (MKL_USE_parallel)
          add_definitions(-DUSE_EIGEN_MKL_PARDISO)
      endif()
      set(BLA_INCLUDE_DIR ${MKL_INCLUDE_DIR})
      set(BLAS_LIBRARIES ${MKL_LIBRARIES})
      set(BLA_DEFINITIONS USE_MKL)
      message(STATUS "BLAS Libraries: ${BLAS_LIBRARIES}")
  else()
      message(STATUS "MKL not found")
  endif()
endif()

# GoogleTest
if (MDECPP_USE_GTEST)
  find_package(GTest REQUIRED)
endif()

# List all possible libraries in order of dependencies.
set(MDECPP_TPLS OPENMP EIGEN MKL GTEST)

# Add all *_FOUND libraries in the variable TPL_LIBRARIES.
set(TPL_LIBRARIES "")
set(TPL_INCLUDE_DIRS "")
foreach(TPL IN LISTS MDECPP_TPLS)
  if (${TPL}_FOUND)
    message(STATUS "MDECPP: using package ${TPL}")
    list(APPEND TPL_LIBRARIES ${${TPL}_LIBRARIES})
    list(APPEND TPL_INCLUDE_DIRS ${${TPL}_INCLUDE_DIRS})
  endif()
endforeach(TPL)
list(REVERSE TPL_LIBRARIES)
list(REMOVE_DUPLICATES TPL_LIBRARIES)
list(REVERSE TPL_LIBRARIES)
list(REMOVE_DUPLICATES TPL_INCLUDE_DIRS)
# message(STATUS "TPL_INCLUDE_DIRS = ${TPL_INCLUDE_DIRS}")

message(STATUS "MDECPP shared library: BUILD_SHARED_LIBS = ${BUILD_SHARED_LIBS}")
message(STATUS "MDECPP build type: CMAKE_BUILD_TYPE = ${CMAKE_BUILD_TYPE}")
message(STATUS "MDECPP version: v${MDECPP_VERSION_STRING}")
message(STATUS "MDECPP git string: ${MDECPP_GIT_STRING}")

#-------------------------------------------------------------------------------
# Define and configure the MDECPP library
#-------------------------------------------------------------------------------

# Headers and sources
set(SOURCES "")
set(HEADERS "")
set(MDECPP_SOURCE_DIRS generic random algebra functional geometry integrate mesh fem odeint analyze visualize simulate)

foreach(DIR IN LISTS MDECPP_SOURCE_DIRS)
  add_subdirectory(${DIR})
endforeach()

if (MDECPP_USE_CUDA)
  set_source_files_properties(${SOURCES} PROPERTIES LANGUAGE CUDA)
endif()

add_subdirectory(config)
set(MASTER_HEADERS ${PROJECT_SOURCE_DIR}/mdecpp.h)

set(_lib_path "${CMAKE_INSTALL_PREFIX}/lib")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON CACHE BOOL "")
set(CMAKE_INSTALL_RPATH "${_lib_path}" CACHE PATH "")
set(CMAKE_INSTALL_NAME_DIR "${_lib_path}" CACHE PATH "")

set(MDECPP_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR} CACHE PATH
    "The MDECPP source directory" FORCE)
set(MDECPP_INSTALL_DIR ${CMAKE_INSTALL_PREFIX} CACHE PATH
    "The MDECPP install directory" FORCE)

# Declaring the library
mdecpp_add_library(mdecpp ${SOURCES} ${HEADERS} ${MASTER_HEADERS})
# message(STATUS "TPL_LIBRARIES = ${TPL_LIBRARIES}")
target_link_libraries(mdecpp PUBLIC ${TPL_LIBRARIES})
if (MINGW)
  target_link_libraries(mdecpp PRIVATE ws2_32)
endif()
if (MSVC)
  target_compile_options(mdecpp PUBLIC "/wd4819")
endif()
message(STATUS "TPL_INCLUDE_DIRS = ${TPL_INCLUDE_DIRS}")
target_include_directories(mdecpp
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    # The INSTALL_INTERFACE is handled below
    ${TPL_INCLUDE_DIRS})

set_target_properties(mdecpp PROPERTIES VERSION "${MDECPP_VERSION}")
set_target_properties(mdecpp PROPERTIES SOVERSION "${MDECPP_VERSION}")

# If building out-of-source, define MDECPP_CONFIG_FILE to point to the config file
# inside the build directory.
if (NOT ("${PROJECT_SOURCE_DIR}" STREQUAL "${PROJECT_BINARY_DIR}"))
  target_compile_definitions(mdecpp PRIVATE
    "MDECPP_CONFIG_FILE=\"${PROJECT_BINARY_DIR}/config/_config.h\"")
endif()

# Generate configuration file in the build directory: config/_config.h.
set(MDECPP_SHARED_BUILD ${BUILD_SHARED_LIBS})
configure_file(
  "${PROJECT_SOURCE_DIR}/config/cmake/config.h.in"
  "${PROJECT_BINARY_DIR}/config/_config.h")

# Create substitute mdecpp.h in the build directory,
# if it is different from the source directory.
if (NOT ("${PROJECT_SOURCE_DIR}" STREQUAL "${PROJECT_BINARY_DIR}"))
  foreach(Header mdecpp.h)
    message(STATUS
      "Writing substitute header --> \"${Header}\"")
    file(WRITE "${PROJECT_BINARY_DIR}/${Header}.tmp"
"// Auto-generated file.
#define MDECPP_CONFIG_FILE \"${PROJECT_BINARY_DIR}/config/_config.h\"
#include \"${PROJECT_SOURCE_DIR}/${Header}\"
")

    execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${PROJECT_BINARY_DIR}/${Header}.tmp"
      "${PROJECT_BINARY_DIR}/${Header}"
    )
    execute_process(COMMAND ${CMAKE_COMMAND} -E remove
      "${PROJECT_BINARY_DIR}/${Header}.tmp"
    )

    # This version will be installed in the top include directory:
    file(WRITE "${PROJECT_BINARY_DIR}/InstallHeaders/${Header}.tmp"
"// Auto-generated file.
#include \"mdecpp/${Header}\"
")

    execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${PROJECT_BINARY_DIR}/InstallHeaders/${Header}.tmp"
      "${PROJECT_BINARY_DIR}/InstallHeaders/${Header}"
    )
    execute_process(COMMAND ${CMAKE_COMMAND} -E remove
      "${PROJECT_BINARY_DIR}/InstallHeaders/${Header}.tmp"
    )

  endforeach()
endif()

set(MDECPP_CUSTOM_TARGET_PREFIX CACHE STRING "")

#-------------------------------------------------------------------------------
# Examples, miniapps and unit tests
#-------------------------------------------------------------------------------

# Enable testing if required
if (MDECPP_USE_TESTING)
  enable_testing()
  set(MDECPP_ALL_TESTS_TARGET_NAME tests)
  add_mdecpp_target(${MDECPP_ALL_TESTS_TARGET_NAME} ON)
  add_subdirectory(tests EXCLUDE_FROM_ALL)
endif()

# Define a target that all examples and miniapps will depend on.
set(MDECPP_EXEC_PREREQUISITES_TARGET_NAME exec_prerequisites)
add_custom_target(${MDECPP_EXEC_PREREQUISITES_TARGET_NAME})

# Create a target for all examples and, optionally, enable it.
set(MDECPP_ALL_EXAMPLES_TARGET_NAME examples)
add_mdecpp_target(${MDECPP_ALL_EXAMPLES_TARGET_NAME} ${MDECPP_USE_EXAMPLES})
if (MDECPP_USE_EXAMPLES)
  add_subdirectory(examples) #install examples if enabled
else()
  add_subdirectory(examples EXCLUDE_FROM_ALL)
endif()

# Create a target for all miniapps and, optionally, enable it.
set(MDECPP_ALL_MINIAPPS_TARGET_NAME miniapps)
add_mdecpp_target(${MDECPP_ALL_MINIAPPS_TARGET_NAME} ${MDECPP_USE_MINIAPPS})
if (MDECPP_USE_MINIAPPS)
  add_subdirectory(miniapps) #install miniapps if enabled
else()
  add_subdirectory(miniapps EXCLUDE_FROM_ALL)
endif()

# Create a target for benchmarks. They are excluded from the default build unless
# MDECPP_USE_BENCHMARKS is enabled.
set(MDECPP_ALL_BENCHMARKS_TARGET_NAME benchmarks)
add_mdecpp_target(${MDECPP_ALL_BENCHMARKS_TARGET_NAME} ${MDECPP_USE_BENCHMARKS})
if (MDECPP_USE_BENCHMARKS)
  add_subdirectory(benchmarks)
else()
  add_subdirectory(benchmarks EXCLUDE_FROM_ALL)
endif()

# Target to build all executables, i.e. everything.
add_custom_target(exec)
add_dependencies(exec
  ${MDECPP_ALL_TESTS_TARGET_NAME}
  ${MDECPP_ALL_EXAMPLES_TARGET_NAME}
  ${MDECPP_ALL_MINIAPPS_TARGET_NAME}
  ${MDECPP_ALL_BENCHMARKS_TARGET_NAME})
# Here, we want to "add_dependencies(test exec)". However, dependencies for
# 'test' (and other built-in targets) can not be added with add_dependencies():
#  - https://gitlab.kitware.com/cmake/cmake/issues/8438
#  - https://cmake.org/Bug/view.php?id=8438

#-------------------------------------------------------------------------------
# Documentation
#-------------------------------------------------------------------------------
# add_subdirectory(docs)

#-------------------------------------------------------------------------------
# Installation
#-------------------------------------------------------------------------------

message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")
set(INSTALL_INCLUDE_DIR include
  CACHE PATH "Relative path for installing header files.")
set(INSTALL_BIN_DIR bin
  CACHE PATH "Relative path for installing the binaries.")
set(INSTALL_LIB_DIR lib
  CACHE PATH "Relative path for installing the library.")
# other options: "share/mdecpp/cmake", "lib/mdecpp/cmake"
set(INSTALL_CMAKE_DIR lib/cmake/mdecpp
  CACHE PATH "Relative path for installing cmake config files.")

target_include_directories(mdecpp BEFORE
  PUBLIC
    $<INSTALL_INTERFACE:${INSTALL_INCLUDE_DIR}>)

# The 'install' target will not depend on 'all'.
# set(CMAKE_SKIP_INSTALL_ALL_DEPENDENCY TRUE)

set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME Development)

# Install the library
install(TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME_UC}Targets
  RUNTIME DESTINATION ${INSTALL_BIN_DIR}
  LIBRARY DESTINATION ${INSTALL_LIB_DIR}
  ARCHIVE DESTINATION ${INSTALL_LIB_DIR})

# Install the master headers
foreach(Header mdecpp.h)
  install(FILES ${PROJECT_BINARY_DIR}/InstallHeaders/${Header}
    DESTINATION ${INSTALL_INCLUDE_DIR})
endforeach()
install(FILES ${MASTER_HEADERS} DESTINATION ${INSTALL_INCLUDE_DIR}/mdecpp)

# Install the headers; currently, the miniapps headers are excluded
install(DIRECTORY ${MDECPP_SOURCE_DIRS}
  DESTINATION ${INSTALL_INCLUDE_DIR}/mdecpp
  FILES_MATCHING PATTERN "*.h")

# Install ${HEADERS}
# ---
# foreach (HDR ${HEADERS})
#   file(RELATIVE_PATH REL_HDR ${PROJECT_SOURCE_DIR} ${HDR})
#   get_filename_component(DIR ${REL_HDR} PATH)
#   install(FILES ${REL_HDR} DESTINATION ${INSTALL_INCLUDE_DIR}/${DIR})
# endforeach()

# Install the configuration header files
install(FILES ${PROJECT_BINARY_DIR}/config/_config.h
  ${PROJECT_SOURCE_DIR}/config/config.h
  DESTINATION ${INSTALL_INCLUDE_DIR}/mdecpp/config)

# Package the whole thing up nicely
include(CMakePackageConfigHelpers)

# Add all targets to the build-tree export set
export(TARGETS ${PROJECT_NAME}
  FILE "${PROJECT_BINARY_DIR}/MDECPPTargets.cmake")

# Export the package for use from the build-tree (this registers the build-tree
# with the CMake user package registry.)
# TODO: How do we register the install-tree? Replacing the build-tree?
export(PACKAGE ${PROJECT_NAME})

# This is the build-tree version
set(INCLUDE_INSTALL_DIRS ${PROJECT_BINARY_DIR} ${TPL_INCLUDE_DIRS})
set(LIB_INSTALL_DIR ${PROJECT_BINARY_DIR})
configure_package_config_file(config/cmake/MdeCppConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/MdeCppConfig.cmake
  INSTALL_DESTINATION ${CMAKE_CURRENT_BINARY_DIR}
  PATH_VARS INCLUDE_INSTALL_DIRS LIB_INSTALL_DIR)

# This is the version that will be installed
set(INCLUDE_INSTALL_DIRS ${INSTALL_INCLUDE_DIR}  ${TPL_INCLUDE_DIRS})
set(LIB_INSTALL_DIR ${INSTALL_LIB_DIR})
configure_package_config_file(config/cmake/MdeCppConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/MdeCppConfig.cmake
  INSTALL_DESTINATION ${INSTALL_CMAKE_DIR}
  PATH_VARS INCLUDE_INSTALL_DIRS LIB_INSTALL_DIR)

# Write the version file (same for build and install tree)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/MdeCppConfigVersion.cmake
  VERSION ${${PROJECT_NAME}_VERSION}
  COMPATIBILITY SameMajorVersion )

# Install the config files
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/MdeCppConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/MdeCppConfigVersion.cmake
  DESTINATION ${INSTALL_CMAKE_DIR})

# Install the export set for use with the install-tree
install(EXPORT ${PROJECT_NAME_UC}Targets
    DESTINATION ${INSTALL_CMAKE_DIR})

#-------------------------------------------------------------------------------
# Create 'config.mk' from 'config.mk.in' for the build and install locations and
# define install rules for 'config.mk' and 'test.mk'
#-------------------------------------------------------------------------------
mdecpp_export_mk_files()
