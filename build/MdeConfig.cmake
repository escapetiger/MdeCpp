# ============================================================================
# Copyright (C) 2025, Xiamen University, School of Mathematical Sciences. 
# All rights reserved. See files LICENSE for details.
# 
# File: cmake/MdeConfig.cmake.in
# Author: Yi Cai
# ============================================================================

include(${CMAKE_CURRENT_LIST_DIR}/MDEConfigVersion.cmake)

set(MDE_VERSION ${PACKAGE_VERSION})
set(MDE_VERSION_INT 10000)

set(MDE_USE_DOUBLE ON)
set(MDE_USE_SINGLE OFF)
set(MDE_GIT_STRING (unknown))
set(MDE_DEBUG ON)
set(MDE_USE_EXCEPTIONS ON)
set(MDE_USE_GTEST OFF)
set(MDE_USE_EIGEN OFF)
set(MDE_USE_MKL OFF)
set(MDE_USE_OPENMP OFF)
set(MDE_USE_MPI OFF)
set(MDE_USE_CUDA ON)

set(MDE_CXX_COMPILER "/usr/bin/c++")
set(MDE_CXX_FLAGS "")


####### Expanded from @PACKAGE_INIT@ by configure_package_config_file() #######
####### Any changes to this file will be overwritten by the next CMake run ####
####### The input file was MdeConfig.cmake.in                            ########

get_filename_component(PACKAGE_PREFIX_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../../../usr/local" ABSOLUTE)

macro(set_and_check _var _file)
  set(${_var} "${_file}")
  if(NOT EXISTS "${_file}")
    message(FATAL_ERROR "File or directory ${_file} referenced by variable ${_var} does not exist !")
  endif()
endmacro()

macro(check_required_components _NAME)
  foreach(comp ${${_NAME}_FIND_COMPONENTS})
    if(NOT ${_NAME}_${comp}_FOUND)
      if(${_NAME}_FIND_REQUIRED_${comp})
        set(${_NAME}_FOUND FALSE)
      endif()
    endif()
  endforeach()
endmacro()

####################################################################################

set(MDE_INCLUDE_DIRS "/home/yicai/repo/develop/MdeCpp/build")
foreach (dir ${MDE_INCLUDE_DIRS})
  set_and_check(MDE_INCLUDE_DIR "${dir}")
endforeach (dir "${MDE_INCLUDE_DIRS}")

set_and_check(MDE_LIBRARY_DIR "/home/yicai/repo/develop/MdeCpp/build")

check_required_components(MDE)

if (NOT TARGET mde)
  include(${CMAKE_CURRENT_LIST_DIR}/MDETargets.cmake)
endif (NOT TARGET mde)

set(MDE_LIBRARIES mde)
