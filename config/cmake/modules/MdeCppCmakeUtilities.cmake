# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: modules/FindGTest.cmake
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
#
# Modified from 
# https://github.com/mfem/mfem/blob/master/config/cmake/modules/MfemCmakeUtilities.cmake
# ============================================================================

# Function that converts a version string of the form 'major[.minor[.patch]]' to
# the integer ((major * 100) + minor) * 100 + patch.
function(mdecpp_version_to_int VersionString VersionIntVar)
  if ("${VersionString}" MATCHES "^([0-9]+)(.*)$")
    set(Major "${CMAKE_MATCH_1}")
    set(MinorPatchString "${CMAKE_MATCH_2}")
  else()
    set(Major 0)
  endif()
  if ("${MinorPatchString}" MATCHES "^\\.([0-9]+)(.*)$")
    set(Minor "${CMAKE_MATCH_1}")
    set(PatchString "${CMAKE_MATCH_2}")
  else()
    set(Minor 0)
  endif()
  if ("${PatchString}" MATCHES "^\\.([0-9]+)(.*)$")
    set(Patch "${CMAKE_MATCH_1}")
  else()
    set(Patch 0)
  endif()
  math(EXPR VersionInt "(${Major}*100+${Minor})*100+${Patch}")
  set(${VersionIntVar} ${VersionInt} PARENT_SCOPE)
endfunction()

# A handy function to add the current source directory to a local
# filename. To be used for creating a list of sources.
function(convert_filenames_to_full_paths NAMES)
  unset(tmp_names)
  foreach(name ${${NAMES}})
    list(APPEND tmp_names ${CMAKE_CURRENT_SOURCE_DIR}/${name})
  endforeach()
  set(${NAMES} ${tmp_names} PARENT_SCOPE)
endfunction()

# Wrapper for add_executable
macro(mdecpp_add_executable NAME)
  add_executable(${NAME} ${ARGN})
  if (MDECPP_USE_CUDA)
    set_target_properties(${NAME} PROPERTIES
      CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  endif()
endmacro()

# Wrapper for add_library
macro(mdecpp_add_library NAME)
  add_library(${NAME} ${ARGN})
endmacro()

# Simple shortcut to add_custom_target() with option to add the target to the
# main target.
function(add_mdecpp_target TARGET_NAME ADD_TO_ALL)
  if (ADD_TO_ALL)
    # add TARGET_NAME to the main target
    add_custom_target(${TARGET_NAME} ALL)
  else()
    # do not add TARGET_NAME to the main target
    add_custom_target(${TARGET_NAME})
  endif()
endfunction()

# Add mdecpp examples
macro(add_mdecpp_examples EXE_SRCS)
  set(EXE_PREFIX "")
  set(EXE_PREREQUISITE "")
  set(EXE_NEEDED_BY "")
  if (${ARGC} GREATER 1)
    set(EXE_PREFIX "${ARGV1}")
    if (${ARGC} GREATER 2)
      set(EXE_PREREQUISITE "${ARGV2}")
      if (${ARGC} GREATER 3)
        set(EXE_NEEDED_BY "${ARGV3}")
      endif()
    endif()
  endif()
  foreach(SRC_FILE IN LISTS ${EXE_SRCS})
    # If CUDA is enabled, tag source files to be compiled with nvcc.
    if (MDECPP_USE_CUDA)
      set_source_files_properties(${SRC_FILE} PROPERTIES LANGUAGE CUDA)
    endif()
    get_filename_component(SRC_FILENAME ${SRC_FILE} NAME)

    string(REPLACE ".cc" "" EXE_NAME "${EXE_PREFIX}${SRC_FILENAME}")
    mdecpp_add_executable(${EXE_NAME} ${SRC_FILE})
    install(TARGETS ${EXE_NAME}
            RUNTIME DESTINATION examples)
    add_dependencies(${MDECPP_ALL_EXAMPLES_TARGET_NAME} ${EXE_NAME})
    if (EXE_NEEDED_BY)
      add_dependencies(${EXE_NEEDED_BY} ${EXE_NAME})
    endif()
    add_dependencies(${EXE_NAME}
      ${MDECPP_EXEC_PREREQUISITES_TARGET_NAME} ${EXE_PREREQUISITE})

    target_link_libraries(${EXE_NAME} mdecpp)
  endforeach(SRC_FILE)
endmacro()

# A slightly more versatile function for adding miniapps to MDECPP
macro(add_mdecpp_miniapp MDECPP_EXE_NAME)
  # Parse the input arguments looking for the things we need
  set(POSSIBLE_ARGS "MAIN" "EXTRA_SOURCES" "EXTRA_HEADERS" "EXTRA_OPTIONS" "EXTRA_DEFINES" "LIBRARIES")
  set(CURRENT_ARG)
  foreach(arg ${ARGN})
    list(FIND POSSIBLE_ARGS ${arg} is_arg_name)
    if (${is_arg_name} GREATER -1)
      set(CURRENT_ARG ${arg})
      set(${CURRENT_ARG}_LIST)
    else()
      list(APPEND ${CURRENT_ARG}_LIST ${arg})
    endif()
  endforeach()

  # If CUDA is enabled, tag source files to be compiled with nvcc.
  if (MDECPP_USE_CUDA)
    set_source_files_properties(${MAIN_LIST} ${EXTRA_SOURCES_LIST} PROPERTIES LANGUAGE CUDA)
    if (CMAKE_VERSION VERSION_GREATER_EQUAL 3.12.0)
      list(TRANSFORM EXTRA_OPTIONS_LIST PREPEND "-Xcompiler=")
    else()
      set(LIST_)
      foreach(item IN LISTS EXTRA_OPTIONS_LIST)
        list(APPEND LIST_ "-Xcompiler=${item}")
      endforeach()
      set(EXTRA_OPTIONS_LIST ${LIST_})
    endif()
  endif()

  # Actually add the executable
  mdecpp_add_executable(${MDECPP_EXE_NAME} ${MAIN_LIST}
      ${EXTRA_SOURCES_LIST} ${EXTRA_HEADERS_LIST})
  add_dependencies(${MDECPP_ALL_MINIAPPS_TARGET_NAME} ${MDECPP_EXE_NAME})
  add_dependencies(${MDECPP_EXE_NAME} ${MDECPP_EXEC_PREREQUISITES_TARGET_NAME})

  # Append the additional libraries and options
  if (LIBRARIES_LIST)
    target_link_libraries(${MDECPP_EXE_NAME} PRIVATE ${LIBRARIES_LIST})
  endif()
  if (EXTRA_OPTIONS_LIST)
    string(REPLACE ";" " " EXTRA_OPTIONS_STRING "${EXTRA_OPTIONS_LIST}")
    message(STATUS "${MDECPP_EXE_NAME}: add flags \"${EXTRA_OPTIONS_STRING}\"")
    target_compile_options(${MDECPP_EXE_NAME} PRIVATE ${EXTRA_OPTIONS_LIST})
  endif()
  if (EXTRA_DEFINES_LIST)
    target_compile_definitions(${MDECPP_EXE_NAME} PRIVATE ${EXTRA_DEFINES_LIST})
  endif()
endmacro()

# Macro for setting variables like '<culib>_LIBRARIES' where <culib> is a CUDA
# library like cublas. This macro assumes that the CUDAToolkit module was loaded
# successfully. Example usage:
#   mdecpp_culib_set_libraries(CUBLAS cublas)
macro(mdecpp_culib_set_libraries _CULIB _culib)
  # The following command does not work with older CMake versions, e.g. 3.20:
  #   get_target_property(${_CULIB}_LIBRARIES CUDA::${_culib} LOCATION)
  # Therefore, we use the respective internal variable:
  set(${_CULIB}_LIBRARIES ${CUDA_${_culib}_LIBRARY})
  if (NOT ${_CULIB}_LIBRARIES)
    message(FATAL_ERROR
      "Error setting ${_CULIB}_LIBRARIES: ${${_CULIB}_LIBRARIES}")
  endif()
endmacro()

# Auxiliary function, used in mdecpp_find_package().
function(mdecpp_find_component Prefix DirVar IncSuffixes Header LibSuffixes Lib
         IncDoc LibDoc)

  if (Lib)
    if (${DirVar} OR EnvDirVar)
      find_library(${Prefix}_LIBRARY ${Lib}
        HINTS ${${DirVar}} ENV ${DirVar}
        PATH_SUFFIXES ${LibSuffixes}
        NO_DEFAULT_PATH
        DOC "${LibDoc}")
    endif()
    find_library(${Prefix}_LIBRARY ${Lib}
      PATH_SUFFIXES ${LibSuffixes}
      DOC "${LibDoc}")
  endif()

  if (Header)
    if (${DirVar} OR EnvDirVar)
      find_path(${Prefix}_INCLUDE_DIR ${Header}
        HINTS ${${DirVar}} ENV ${DirVar}
        PATH_SUFFIXES ${IncSuffixes}
        NO_DEFAULT_PATH
        DOC "${IncDoc}")
    endif()
    find_path(${Prefix}_INCLUDE_DIR ${Header}
      PATH_SUFFIXES ${IncSuffixes}
      DOC "${IncDoc}")
  endif()

endfunction(mdecpp_find_component)

#   MDECPP version of find_package that searches for header/library and if
#   successful, optionally checks building (compile + link) one or more given
#   code snippets. Additionally, a list of required/optional/alternative
#   packages (given by ${Name}_REQUIRED_PACKAGES) are searched for and added to
#   the ${Prefix}_INCLUDE_DIRS and ${Prefix}_LIBRARIES lists. The variable
#   ${Name}_REQUIRED_LIBRARIES can be set to specify any additional libraries
#   that are needed. This function defines the following CACHE variables:
#
#      ${Prefix}_FOUND
#      ${Prefix}_INCLUDE_DIRS
#      ${Prefix}_LIBRARIES
#
#   If ${Name}_SKIP_LOOKING_MSG is true, skip the initial "Looking ..." message.
#
#   This function is intended to be called from the script Find${Name}.cmake
#
function(mdecpp_find_package Name Prefix DirVar IncSuffixes Header LibSuffixes
         Lib IncDoc LibDoc)

  # If we have the TPL_ versions of _INCLUDE_DIRS and _LIBRARIES then set the
  # standard ${Prefix} versions
  if (TPL_${Prefix}_INCLUDE_DIRS)
    set(${Prefix}_INCLUDE_DIRS ${TPL_${Prefix}_INCLUDE_DIRS} CACHE STRING
      "TPL_${Prefix}_INCLUDE_DIRS was found." FORCE)
  endif()
  if (TPL_${Prefix}_LIBRARIES)
    set(${Prefix}_LIBRARIES ${TPL_${Prefix}_LIBRARIES} CACHE STRING
      "TPL_${Prefix}_LIBRARIES was found." FORCE)
  endif()

  # Quick return
  if (${Prefix}_FOUND)
    return()
  elseif (${Prefix}_INCLUDE_DIRS OR ${Prefix}_LIBRARIES)
    # If ${Prefix}_INCLUDE_DIRS or ${Prefix}_LIBRARIES are defined, accept them
    # silently.
    set(${Prefix}_FOUND TRUE CACHE BOOL "${Name} was found." FORCE)
    return()
  endif()

  set(EnvDirVar "$ENV{${DirVar}}")
  if (NOT ${Name}_FIND_QUIETLY)
    if (NOT ${Name}_SKIP_LOOKING_MSG)
      message(STATUS "Looking for ${Name} ...")
    endif()
    if (${DirVar})
      message(STATUS "   in ${DirVar} = ${${DirVar}}")
    endif()
    if (EnvDirVar)
      message(STATUS "   in ENV{${DirVar}} = ${EnvDirVar}")
    endif()
  endif()

  mdecpp_find_component("${Prefix}" "${DirVar}" "${IncSuffixes}" "${Header}"
    "${LibSuffixes}" "${Lib}" "${IncDoc}" "${LibDoc}")

  if (((NOT Lib) OR ${Prefix}_LIBRARY) AND
      ((NOT Header) OR ${Prefix}_INCLUDE_DIR))
    set(Found TRUE)
  else()
    set(Found FALSE)
  endif()
  set(${Prefix}_LIBRARIES ${${Prefix}_LIBRARY})
  set(${Prefix}_INCLUDE_DIRS ${${Prefix}_INCLUDE_DIR})

  set(ReqVars "")

  # Check for optional "ADD_COMPONENT" arguments.
  set(I 9) # 9 is the number of required arguments
  while(I LESS ARGC)
    if ("${ARGV${I}}" STREQUAL "CHECK_BUILD")
      # "CHECK_BUILD" has 3 arguments, handled below
      math(EXPR I "${I}+3")
    elseif ("${ARGV${I}}" STREQUAL "ADD_COMPONENT")
      # "ADD_COMPONENT" has 5 arguments:
      # CompPrefix CompIncSuffixes CompHeader CompLibSuffixes CompLib
      math(EXPR I "${I}+1")
      set(CompPrefix "${ARGV${I}}")
      math(EXPR I "${I}+1")
      set(CompIncSuffixes "${ARGV${I}}")
      math(EXPR I "${I}+1")
      set(CompHeader "${ARGV${I}}")
      math(EXPR I "${I}+1")
      set(CompLibSuffixes "${ARGV${I}}")
      math(EXPR I "${I}+1")
      set(CompLib "${ARGV${I}}")
      # Determine if the component is requested.
      list(FIND ${Name}_FIND_COMPONENTS ${CompPrefix} CompIdx)
      if (CompIdx GREATER -1)
        set(CompRequested TRUE)
      else()
        set(CompRequested FALSE)
      endif()
      # Determine if the component is optional or required.
      set(CompRequired ${${Name}_FIND_REQUIRED_${CompPrefix}})
      if (CompRequested)
        set(FullPrefix "${Prefix}_${CompPrefix}")
        mdecpp_find_component("${FullPrefix}" "${DirVar}"
          "${CompIncSuffixes}" "${CompHeader}"
          "${CompLibSuffixes}" "${CompLib}" "" "")
        if (CompRequired)
          if (CompLib)
            list(APPEND ReqVars ${FullPrefix}_LIBRARY)
          endif()
          if (CompHeader)
            list(APPEND ReqVars ${FullPrefix}_INCLUDE_DIR)
          endif()
        endif(CompRequired)
        if (((NOT CompLib) OR ${FullPrefix}_LIBRARY) AND
            ((NOT CompHeader) OR ${FullPrefix}_INCLUDE_DIR))
          # Component found
          list(APPEND ${Prefix}_LIBRARIES ${${FullPrefix}_LIBRARY})
          list(APPEND ${Prefix}_INCLUDE_DIRS ${${FullPrefix}_INCLUDE_DIR})
          if (NOT ${Name}_FIND_QUIETLY)
            message(STATUS
              "${Name}: ${CompPrefix}: ${${FullPrefix}_LIBRARY}")
            # message(STATUS
            #   "${Name}: ${CompPrefix}: ${${FullPrefix}_INCLUDE_DIR}")
          endif()
        else()
          # Let FindPackageHandleStandardArgs() handle errors
          if (NOT ${Name}_FIND_QUIETLY)
            message(STATUS "${Name}: ${CompPrefix}: *** NOT FOUND ***")
          endif()
        endif()
      endif(CompRequested)
    else()
      message(FATAL_ERROR "Unknown argument: ${ARGV${I}}")
    endif()
    math(EXPR I "${I}+1")
  endwhile()

  # Add required / optional / alternative packages.
  set(Required "REQUIRED")
  set(Quiet "")
  if (${Name}_FIND_QUIETLY)
    set(Quiet "QUIET")
  endif()
  set(Alternative FALSE)
  foreach(ReqPack IN LISTS ${Name}_REQUIRED_PACKAGES)
    # Parse the pattern: <PackName>[/<CompName>]...
    string(REPLACE "/" ";" PackComps "${ReqPack}")
    list(GET PackComps 0 PackName)
    list(REMOVE_AT PackComps 0)
    set(ReqPack "${PackName}")
    set(ReqPackM "${ReqPack}")
    if (NOT ("${PackComps}" STREQUAL ""))
       set(ReqPackM "${ReqPackM}, COMPONENTS: ${PackComps}")
    endif()
    if (Quiet)
      set(ReqPackM "${ReqPackM} (quiet)")
    endif()
    if ("${ReqPack}" STREQUAL "REQUIRED:")
      set(Required "REQUIRED")
    elseif ("${ReqPack}" STREQUAL "OPTIONAL:")
      set(Required "")
    elseif ("${ReqPack}" STREQUAL "QUIET:")
      set(Quiet "QUIET")
    elseif ("${ReqPack}" STREQUAL "VERBOSE:")
      set(Quiet "")
      if (${Name}_FIND_QUIETLY)
        set(Quiet "QUIET")
      endif()
    elseif ("${ReqPack}" STREQUAL "ALT:")
      set(Alternative TRUE)
    elseif ((NOT Found) AND Alternative)
      set(Alternative FALSE)
      if (NOT ${Name}_FIND_QUIETLY)
        message(STATUS "${Name}: trying alternative package: ${ReqPackM}")
      endif()
      # Do not add ${Required} here, since that will prevent other potential
      # alternative packages from being found.
      find_package(${ReqPack} ${Quiet} COMPONENTS ${PackComps})
      string(TOUPPER ${ReqPack} ReqPACK)
      if (${ReqPack}_FOUND)
        set(Found TRUE)
        set(${Prefix}_LIBRARIES ${${ReqPack}_LIBRARIES})
        set(${Prefix}_INCLUDE_DIRS ${${ReqPack}_INCLUDE_DIRS})
      elseif (${ReqPACK}_FOUND)
        set(Found TRUE)
        set(${Prefix}_LIBRARIES ${${ReqPACK}_LIBRARIES})
        set(${Prefix}_INCLUDE_DIRS ${${ReqPACK}_INCLUDE_DIRS})
      endif()
    elseif (Alternative)
      set(Alternative FALSE)
    elseif (Found)
      if (NOT ${Name}_FIND_QUIETLY)
        if (Required)
          message(STATUS "${Name}: looking for required package: ${ReqPackM}")
        else()
          message(STATUS "${Name}: looking for optional package: ${ReqPackM}")
        endif()
      endif()
      string(TOUPPER ${ReqPack} ReqPACK)
      if (NOT (${ReqPack}_FOUND OR ${ReqPACK}_FOUND))
        if (NOT ${ReqPack}_TARGET_NAMES)
          find_package(${ReqPack} ${Required} ${Quiet} COMPONENTS ${PackComps})
        else()
          foreach(_target ${ReqPack} ${${ReqPack}_TARGET_NAMES})
            # Do not use ${Required} here:
            find_package(${_target} NAMES ${_target} ${ReqPack} ${Quiet}
              COMPONENTS ${PackComps})
            string(TOUPPER ${_target} _TARGET)
            if (${_target}_FOUND OR ${_TARGET}_FOUND)
              set(${ReqPack}_FOUND TRUE)
              break()
            endif()
          endforeach()
          if (Required AND NOT ${ReqPack}_FOUND)
            message(FATAL_ERROR " *** Required package ${ReqPack} not found."
              " Checked target names: ${ReqPack} ${${ReqPack}_TARGET_NAMES}")
          endif()
        endif()
      endif()
      if (Required AND NOT (${ReqPack}_FOUND OR ${ReqPACK}_FOUND))
        message(FATAL_ERROR " --------- INTERNAL ERROR")
      endif()
      if ("${ReqPack}" STREQUAL "MPI" AND MPI_CXX_FOUND)
        list(APPEND ${Prefix}_LIBRARIES ${MPI_CXX_LIBRARIES})
        list(APPEND ${Prefix}_INCLUDE_DIRS ${MPI_CXX_INCLUDE_PATH})
      elseif (${ReqPack}_FOUND OR ${ReqPACK}_FOUND)
        if (${ReqPack}_FOUND)
          set(_Pack ${ReqPack})
        else()
          set(_Pack ${ReqPACK})
        endif()
        set(_Pack_LIBS)
        set(_Pack_INCS)
        # - ${_Pack}_CONFIG is defined by find_package() when a config file was
        #   loaded
        # - If ${ReqPack}_TARGET_NAMES is defined, use target mode
        if (NOT ((DEFINED ${_Pack}_CONFIG) OR
                 (DEFINED ${ReqPack}_TARGET_NAMES)))
          # Defined variables expected:
          # - ${ReqPack}_LIB_VARS, optional, default: ${_Pack}_LIBRARIES
          # - ${ReqPack}_INCLUDE_VARS, optional, default: ${_Pack}_INCLUDE_DIRS
          set(_lib_vars ${${ReqPack}_LIB_VARS})
          if (NOT _lib_vars)
            set(_lib_vars ${_Pack}_LIBRARIES)
          endif()
          foreach (_var ${_lib_vars})
            if (${_var})
              list(APPEND _Pack_LIBS ${${_var}})
            endif()
          endforeach()
          # Includes
          set(_inc_vars ${${ReqPack}_INCLUDE_VARS})
          if (NOT _inc_vars)
            set(_inc_vars ${_Pack}_INCLUDE_DIRS)
          endif()
          foreach (_include ${_inc_vars})
            # message(STATUS "${Name}: ${ReqPack}: ${_include}")
            if (${_include})
              list(APPEND _Pack_INCS ${${_include}})
            endif()
          endforeach()
        else()
          # Target mode: check for a valid target:
          # - an entry in the variable ${ReqPack}_TARGET_NAMES (optional)
          # - ${_Pack}
          # Other optional variables:
          # - ${ReqPack}_IMPORT_CONFIG, default value: "RELEASE"
          # - ${ReqPack}_TARGET_FORCE, default value: "FALSE"
          set(TargetName)
          foreach (_target ${${ReqPack}_TARGET_NAMES} ${_Pack})
            if (TARGET ${_target})
              set(TargetName ${_target})
              break()
            endif()
          endforeach()
          if ("${TargetName}" STREQUAL "")
            message(FATAL_ERROR " *** ${ReqPack}: unknown target. "
              "Please set ${ReqPack}_TARGET_NAMES.")
          endif()
          get_target_property(IsImported ${TargetName} IMPORTED)
          if (IsImported)
            get_target_property(ImpConfigs ${TargetName} IMPORTED_CONFIGURATIONS)
            # message(STATUS "${ReqPack} imported configs: ${ImpConfigs}")
            set(ImportConfig ${${ReqPack}_IMPORT_CONFIG})
            if (NOT ImportConfig)
              set(ImportConfig RELEASE)
              list(FIND ImpConfigs ${ImportConfig} _Index)
              if (_Index EQUAL -1)
                list(GET ImpConfigs 0 ImportConfig)
              endif()
            endif()
            set(ImportConfigSuffix "_${ImportConfig}")
            if ((NOT ImportConfig) OR ("${ImportConfig}" STREQUAL "NO_CONFIG"))
              set(ImportConfig "NO_CONFIG")
              set(ImportConfigSuffix "")
              # message(FATAL_ERROR " *** ${ReqPack}: configuration "
              #   "${ImportConfig} not found. Set ${ReqPack}_IMPORT_CONFIG "
              #   "from the list: ${ImpConfigs}.")
            endif()
          endif()
          # Set _Pack_LIBS
          if (NOT IsImported OR ${ReqPack}_TARGET_FORCE)
            # Set _Pack_LIBS to be the target itself
            set(_Pack_LIBS ${TargetName})
            if (NOT ${Name}_FIND_QUIETLY)
              message(STATUS "Found ${ReqPack}: ${_Pack_LIBS} (target)")
            endif()
          else()
            # Set _Pack_LIBS from the target properties for ImportConfig
            foreach (_prop IMPORTED_LOCATION${ImportConfigSuffix}
                IMPORTED_LINK_INTERFACE_LIBRARIES${ImportConfigSuffix}
                INTERFACE_LINK_LIBRARIES)
              get_target_property(_value ${TargetName} ${_prop})
              if (_value)
                list(APPEND _Pack_LIBS ${_value})
              endif()
            endforeach()
            if (NOT ${Name}_FIND_QUIETLY)
              message(STATUS
                "Imported ${ReqPack}[${ImportConfig}]: ${_Pack_LIBS}")
            endif()
          endif()
          # Set _Pack_INCS
          foreach (_prop INCLUDE_DIRECTORIES INTERFACE_INCLUDE_DIRECTORIES)
            get_target_property(_value ${TargetName} ${_prop})
            if (_value)
              list(APPEND _Pack_INCS ${_value})
            endif()
          endforeach()
        endif()
        # _Pack_LIBS and _Pack_INCS should be fully defined here
        list(APPEND ${Prefix}_LIBRARIES ${_Pack_LIBS})
        list(APPEND ${Prefix}_INCLUDE_DIRS ${_Pack_INCS})
      endif()
    endif()
  endforeach()

  if (Found AND ${Name}_REQUIRED_LIBRARIES)
    list(APPEND ${Prefix}_LIBRARIES ${${Name}_REQUIRED_LIBRARIES})
  endif()

  if (NOT ("${${Prefix}_INCLUDE_DIRS}" STREQUAL ""))
    list(INSERT ReqVars 0 ${Prefix}_INCLUDE_DIRS)
    set(ReqHeaders 1)
  endif()
  if (NOT ("${${Prefix}_LIBRARIES}" STREQUAL ""))
    list(INSERT ReqVars 0 ${Prefix}_LIBRARIES)
    set(ReqLibs 1)
  endif()

  if (Found)
    if (ReqLibs)
      list(REMOVE_DUPLICATES ${Prefix}_LIBRARIES)
    endif()
    if (ReqHeaders)
      list(REMOVE_DUPLICATES ${Prefix}_INCLUDE_DIRS)
    endif()

    # Check for optional "CHECK_BUILD" arguments.
    set(I 9) # 9 is the number of required arguments
    while(I LESS ARGC)
      if ("${ARGV${I}}" STREQUAL "CHECK_BUILD")
        math(EXPR I "${I}+1")
        set(TestVar "${ARGV${I}}")
        math(EXPR I "${I}+1")
        set(TestReq "${ARGV${I}}")
        math(EXPR I "${I}+1")
        set(TestSrc "${ARGV${I}}")
        include(CheckCXXSourceCompiles)
        set(CMAKE_REQUIRED_INCLUDES ${${Prefix}_INCLUDE_DIRS})
        set(CMAKE_REQUIRED_LIBRARIES ${${Prefix}_LIBRARIES})
        set(CMAKE_REQUIRED_QUIET ${${Name}_FIND_QUIETLY})
        check_cxx_source_compiles("${TestSrc}" ${TestVar})
        if (TestReq)
          if (NOT ${TestVar})
            set(Found FALSE)
            unset(${TestVar} CACHE)
          endif()
          list(APPEND ReqVars ${TestVar})
        endif()
      elseif("${ARGV${I}}" STREQUAL "ADD_COMPONENT")
        # "ADD_COMPONENT" has 5 arguments, handled above
        math(EXPR I "${I}+5")
      else()
        message(FATAL_ERROR "Unknown argument: ${ARGV${I}}")
      endif()
      math(EXPR I "${I}+1")
    endwhile()
  endif()
  if ("_x_${ReqVars}" STREQUAL "_x_")
    set(${Prefix}_FOUND ${Found})
    set(ReqVars ${Prefix}_FOUND)
  endif()
  # foreach(ReqVar ${ReqVars})
  #   message(STATUS " *** ${ReqVar}=${${ReqVar}}")
  #   get_property(IsCached CACHE ${ReqVar} PROPERTY "VALUE" SET)
  #   if (IsCached)
  #     get_property(CachedVal CACHE ${ReqVar} PROPERTY "VALUE")
  #     message(STATUS " *** ${ReqVar}[cached]=${CachedVal}")
  #   endif()
  # endforeach()

  include(FindPackageHandleStandardArgs)
  find_package_handle_standard_args(${Name}
    " *** ${Name} not found. Please set ${DirVar}." ${ReqVars})

  string(TOUPPER ${Name} UName)
  if (${UName}_FOUND)
    # Write the ${Prefix}_* variables to the cache.
    set(${Prefix}_LIBRARIES ${${Prefix}_LIBRARIES} CACHE STRING
        "${LibDoc}" FORCE)
    set(${Prefix}_INCLUDE_DIRS ${${Prefix}_INCLUDE_DIRS} CACHE STRING
        "${IncDoc}" FORCE)
    set(${Prefix}_FOUND TRUE CACHE BOOL "${Name} was found." FORCE)
    if (ReqHeaders AND (NOT ${Name}_FIND_QUIETLY))
      message(STATUS "${Prefix}_INCLUDE_DIRS=${${Prefix}_INCLUDE_DIRS}")
    endif()
  endif()

endfunction(mdecpp_find_package)

#
#   Function checking if the code snippet CheckSrc compiles and links using the
#   C++ compiler default include and link paths, searching for a particular
#   library, or no library at all, to link with.
#
#   Checks if the code snippet CheckSrc works with:
#      a) one of the libraries listed in ${Prefix}_LIBRARIES, if any,
#      b) without any library, just standard C/C++, or
#      c) with one of the libraries listed in Lib, if any.
#
#   Defines the variables:
#      ${Prefix}_FOUND
#      ${Prefix}_LIBRARIES (empty if no library is needed)
#
#   If ${Name}_SKIP_STANDARD is true, then check (b) above is skipped.
#
#   If ${Name}_SKIP_FPHSA is true and the package was not found, skip the call
#   to the function find_package_handle_standard_args(...).
#
#   This function is intended to be called from the script Find${Name}.cmake
#
function(mdecpp_find_library Name Prefix Lib LibDoc CheckVar CheckSrc)

  # Quick return
  if (${Prefix}_FOUND)
    return()
  endif()

  if (NOT ${Name}_FIND_QUIETLY)
    message(STATUS "Looking for ${Name} ...")
  endif()

  include(CheckCXXSourceCompiles)
  foreach(CMAKE_REQUIRED_LIBRARIES ${${Prefix}_LIBRARIES} "" ${Lib})
    unset(${CheckVar} CACHE)
    if (CMAKE_REQUIRED_LIBRARIES OR (NOT ${Name}_SKIP_STANDARD))
      if (NOT ${Name}_FIND_QUIETLY)
        if (CMAKE_REQUIRED_LIBRARIES)
          message(STATUS "   checking library: ${CMAKE_REQUIRED_LIBRARIES}")
        else()
          message(STATUS "   checking library: <standard c/c++>")
        endif()
      endif()
      if ("${CMAKE_REQUIRED_LIBRARIES}" STREQUAL "")
        set(ReqVars ${Prefix}_FOUND)
      else()
        set(ReqVars ${Prefix}_LIBRARIES)
      endif()
      #   CMAKE_REQUIRED_FLAGS = string of compile command line flags
      #   CMAKE_REQUIRED_DEFINITIONS = list of macros to define (-DFOO=bar)
      #   CMAKE_REQUIRED_INCLUDES = list of include directories
      #   CMAKE_REQUIRED_LIBRARIES = list of libraries to link
      #   CMAKE_REQUIRED_QUIET = execute quietly without messages
      set(CMAKE_REQUIRED_QUIET ${Name}_FIND_QUIETLY)
      check_cxx_source_compiles("${CheckSrc}" ${CheckVar})
      if (${CheckVar})
        set(${Prefix}_LIBRARIES ${CMAKE_REQUIRED_LIBRARIES} CACHE STRING
            "${LibDoc}" FORCE)
        break()
      endif()
    endif()
  endforeach()

  if (${CheckVar})
    set(${Prefix}_FOUND TRUE CACHE BOOL "${Name} was found." FORCE)
  else()
    set(${Prefix}_FOUND FALSE CACHE BOOL "${Name} was not found." FORCE)
  endif()

  if (${Prefix}_FOUND OR (NOT ${Name}_SKIP_FPHSA))
    # Handle REQUIRED etc
    include(FindPackageHandleStandardArgs)
    find_package_handle_standard_args(${Name}
      " *** ${Name} not found." ${ReqVars})
  endif()

endfunction(mdecpp_find_library)

#
# Extract compile and link options needed by the given target.
#
function(mdecpp_get_target_options Target CompileOptsVar LinkOptsVar)

  if (NOT TARGET ${Target})
    return()
  endif()

  # CMAKE_SHARED_LIBRARY_RUNTIME_C_FLAG -> '-Wl,-rpath,'
  set(shared_link_flag ${CMAKE_SHARED_LIBRARY_RUNTIME_C_FLAG})
  if (NOT shared_link_flag)
    set(shared_link_flag "-Wl,-rpath,")
  endif()

  set(tgt "${Target}")
  unset(CompileOpts)
  unset(LinkOpts)
  get_target_property(IsImported ${tgt} IMPORTED)
  # message(STATUS "${tgt}[IMPORTED]: ${IsImported}")
  # Generally, the possible target types are: STATIC_LIBRARY, MODULE_LIBRARY,
  # SHARED_LIBRARY, INTERFACE_LIBRARY, EXECUTABLE.
  get_target_property(type ${tgt} TYPE)
  # message(STATUS "${tgt}[TYPE]: ${type}")
  unset(ImportConfig)
  get_target_property(ImportConfigs ${tgt} IMPORTED_CONFIGURATIONS)
  if (ImportConfigs)
    list(GET ImportConfigs 0 ImportConfig)
  endif()
  if (NOT ImportConfig)
    set(ImportConfig RELEASE)
  endif()
  # message(STATUS "${tgt}[ImportConfig]: ${ImportConfig}")
  # List all properties with: cmake --help-property-list
  get_target_property(Defs ${tgt} INTERFACE_COMPILE_DEFINITIONS)
  if (Defs)
    list(REMOVE_DUPLICATES Defs)
    foreach(Def ${Defs})
      list(APPEND CompileOpts "-D${Def}")
    endforeach()
  endif()
  get_target_property(Opts ${tgt} INTERFACE_COMPILE_OPTIONS)
  if (Opts)
    foreach(Opt ${Opts})
      list(APPEND CompileOpts "${Opt}")
    endforeach()
  endif()
  get_target_property(Dirs ${tgt} INTERFACE_INCLUDE_DIRECTORIES)
  if (Dirs)
    list(REMOVE_DUPLICATES Dirs)
    foreach(Dir ${Dirs})
      list(APPEND CompileOpts "-I\"${Dir}\"")
    endforeach()
  endif()
  get_target_property(SysDirs ${tgt} INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)
  if (SysDirs)
    list(REMOVE_DUPLICATES SysDirs)
    foreach(SysDir ${SysDirs})
      list(APPEND CompileOpts "-isystem \"${SysDir}\"")
    endforeach()
  endif()
  set(AddInterfaceLinkLibs TRUE)
  if ("${type}" STREQUAL "STATIC_LIBRARY")
    get_target_property(Location ${tgt} LOCATION)
    if (Location)
      list(APPEND LinkOpts "\"${Location}\"")
    else()
      message(STATUS " *** Warning: [${tgt}] LOCATION not defined!")
    endif()
  elseif ("${type}" STREQUAL "SHARED_LIBRARY")
    get_target_property(Location ${tgt} LOCATION)
    if (Location)
      get_filename_component(Dir ${Location} DIRECTORY)
      get_filename_component(NameWE ${Location} NAME_WE)
      string(REGEX REPLACE "^lib" "" LibName ${NameWE})
      list(APPEND LinkOpts
        "-L\"${Dir}\""
        "${shared_link_flag}\"${Dir}\""
        "-l${LibName}")
    else()
      message(STATUS " *** Warning: [${tgt}] LOCATION not defined!")
    endif()
  elseif ("${type}" STREQUAL "INTERFACE_LIBRARY")
    # The INTERFACE_LINK_LIBRARIES property is handled below.
    # Other properties we may need to handle:
    # INTERFACE_LINK_DEPENDS
    # INTERFACE_LINK_DIRECTORIES
    # INTERFACE_LINK_OPTIONS
  else()
    message(STATUS " *** Warning: [${tgt}] uses target type '${type}'"
      " which is not supported!")
    set(AddInterfaceLinkLibs FALSE)
  endif()
  if (AddInterfaceLinkLibs)
    get_target_property(Libs ${tgt} INTERFACE_LINK_LIBRARIES)
    # message(STATUS "${tgt}[INTERFACE_LINK_LIBRARIES]: ${Libs}")
    if (Libs)
      foreach(Lib ${Libs})
        if (NOT (TARGET ${Lib}))
          # message(STATUS "Lib = ${Lib}")
          # Filter-out generator expressions
          if (NOT ("${Lib}" MATCHES "^\\$"))
            list(APPEND LinkOpts "${Lib}")
          endif()
        else()
          mdecpp_get_target_options(${Lib} COpts LOpts)
          list(APPEND CompileOpts ${COpts})
          list(APPEND LinkOpts ${LOpts})
        endif()
      endforeach()
    endif()
  endif()

  # Other potentially relevant properties:
  # - For all target types:
  # IMPORTED_LIBNAME
  # IMPORTED_LIBNAME_${ImportConfig}
  # INTERFACE_AUTOUIC_OPTIONS
  # INTERFACE_COMPILE_FEATURES
  # INTERFACE_POSITION_INDEPENDENT_CODE
  # INTERFACE_SOURCES
  # INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)
  # - For non-"INTERFACE_LIBRARY" target types only:
  # IMPORTED_LOCATION
  # IMPORTED_LOCATION_${ImportConfig}
  # IMPORTED_LINK_INTERFACE_LIBRARIES
  # IMPORTED_LINK_INTERFACE_LIBRARIES_${ImportConfig}
  # LINK_FLAGS
  # LINK_FLAGS_${ImportConfig}
  # LOCATION_${ImportConfig})

  set(${CompileOptsVar} "${CompileOpts}" PARENT_SCOPE)
  set(${LinkOptsVar} "${LinkOpts}" PARENT_SCOPE)

  # message(STATUS "${tgt}[CompileOpts]: ${CompileOpts}")
  # message(STATUS "${tgt}[LinkOpts]: ${LinkOpts}")

endfunction(mdecpp_get_target_options)

#
#   Function that creates 'config.mk' from 'config.mk.in' for the both the
#   build- and the install-locations and define install rules for 'config.mk'
#   and 'test.mk'.
#
function(mdecpp_export_mk_files)

  # Define a few auxiliary variables (not written to 'config.mk')
  string(TOUPPER "${CMAKE_BUILD_TYPE}" BUILD_TYPE)
  # CMAKE_SHARED_LIBRARY_RUNTIME_C_FLAG -> '-Wl,-rpath,'
  set(shared_link_flag ${CMAKE_SHARED_LIBRARY_RUNTIME_C_FLAG})
  if (NOT shared_link_flag)
    set(shared_link_flag "-Wl,-rpath,")
  endif()

  # Convert Boolean vars to YES/NO without writing the values to cache
  set(CONFIG_MK_BOOL_VARS MDECPP_USE_SINGLE MDECPP_USE_DOUBLE MDECPP_DEBUG MDECPP_USE_EXCEPTION 
      MDECPP_USE_GTEST MDECPP_USE_OPENMP MDECPP_USE_MPI MDECPP_USE_CUDA MDECPP_USE_EIGEN MDECPP_USE_MKL)
  foreach(var ${CONFIG_MK_BOOL_VARS})
    if (${var})
      set(${var} YES)
    else()
      set(${var} NO)
    endif()
  endforeach()
  # TODO: Add support for MDECPP_USE_CUDA=YES
  set(MDECPP_CXX ${CMAKE_CXX_COMPILER})
  set(MDECPP_HOST_CXX ${MDECPP_CXX})
  set(MDECPP_CPPFLAGS "")
  get_target_property(cxx_std mdecpp CXX_STANDARD)
  # For now, we ignore the setting of the CXX_EXTENSIONS property. If this
  # property is set, then we need to use a variable like:
  #    CMAKE_CXX11_EXTENSION_COMPILE_OPTION
  set(cxx_std_flag ${CMAKE_CXX${cxx_std}_STANDARD_COMPILE_OPTION})
  string(STRIP
         "${cxx_std_flag} ${CMAKE_CXX_FLAGS_${BUILD_TYPE}} ${CMAKE_CXX_FLAGS}"
         MDECPP_CXXFLAGS)
  set(MDECPP_TPLFLAGS "")
  foreach(dir ${TPL_INCLUDE_DIRS})
    set(MDECPP_TPLFLAGS "${MDECPP_TPLFLAGS} -I${dir}")
  endforeach()
  # TODO: MDECPP_TPLFLAGS: add other TPL flags, in addition to the -I flags.
  set(MDECPP_INCFLAGS "-I\$(MDECPP_INC_DIR) \$(MDECPP_TPLFLAGS)")
  set(MDECPP_PICFLAG "")
  if (BUILD_SHARED_LIBS)
    set(MDECPP_PICFLAG "${CMAKE_SHARED_LIBRARY_CXX_FLAGS}")
  endif()
  set(MDECPP_FLAGS "\$(MDECPP_CPPFLAGS) \$(MDECPP_CXXFLAGS) \$(MDECPP_INCFLAGS)")
  # TPL link flags: set below
  set(MDECPP_EXT_LIBS "")
  if (BUILD_SHARED_LIBS)
    set(MDECPP_LIBS "${shared_link_flag}\$(MDECPP_LIB_DIR) -L\$(MDECPP_LIB_DIR)")
    set(MDECPP_LIBS "${MDECPP_LIBS} -lmdecpp \$(MDECPP_EXT_LIBS)")
    if (APPLE)
      set(SO_VER ".${mdecpp_VERSION}${CMAKE_SHARED_LIBRARY_SUFFIX}")
    else()
      set(SO_VER "${CMAKE_SHARED_LIBRARY_SUFFIX}.${mdecpp_VERSION}")
    endif()
    set(MDECPP_LIB_FILE "\$(MDECPP_LIB_DIR)/libmdecpp${SO_VER}")
    set(MDECPP_SHARED YES)
    set(MDECPP_STATIC NO)
  else()
    set(MDECPP_LIBS "-L\$(MDECPP_LIB_DIR) -lmdecpp \$(MDECPP_EXT_LIBS)")
    set(MDECPP_LIB_FILE "\$(MDECPP_LIB_DIR)/libmdecpp.a")
    set(MDECPP_SHARED NO)
    set(MDECPP_STATIC YES)
  endif()
  set(MDECPP_BUILD_TAG "${CMAKE_SYSTEM}")
  set(MDECPP_PREFIX "${CMAKE_INSTALL_PREFIX}")
  # For the next 4 variable, these are the values for the build-tree version of
  # 'config.mk'
  set(MDECPP_INC_DIR "${PROJECT_BINARY_DIR}")
  set(MDECPP_LIB_DIR "${PROJECT_BINARY_DIR}")
  set(MDECPP_TEST_MK "${PROJECT_SOURCE_DIR}/config/test.mk")
  set(MDECPP_CONFIG_EXTRA "MDECPP_BUILD_DIR ?= ${PROJECT_BINARY_DIR}")
  set(MDECPP_MPIEXEC ${MPIEXEC})
  if (NOT MDECPP_MPIEXEC)
    set(MDECPP_MPIEXEC "mpirun")
  endif()
  set(MDECPP_MPIEXEC_NP ${MPIEXEC_NUMPROC_FLAG})
  if (NOT MDECPP_MPIEXEC_NP)
    set(MDECPP_MPIEXEC_NP "-np")
  endif()
  # MDECPP_MPI_NP is already set
  # Define the variable 'MDECPP_EXT_LIBS': handle PUMI libs
  if ("${MDECPP_USE_PUMI}" STREQUAL "YES")
    message(STATUS "simmodsuite_dir = '${SIMMODSUITE_DIR}'")
    get_target_property(liblist ${PUMI_LIBRARIES} INTERFACE_LINK_LIBRARIES)
    set(pumi_dep_libs "${liblist}")
    foreach(pumilib ${liblist})
      get_target_property(libdeps ${pumilib} INTERFACE_LINK_LIBRARIES)
      if (NOT "${libdeps}" MATCHES "libdeps-NOTFOUND")
        list(APPEND pumi_dep_libs ${libdeps})
      endif()
    endforeach()
    list(REMOVE_DUPLICATES pumi_dep_libs)
    foreach(pumilib ${pumi_dep_libs})
      unset(lib CACHE)
      string(REGEX REPLACE "^SCOREC::" "" libname ${pumilib})
      string(FIND "${pumilib}" ".a" staticlib)
      string(FIND "${pumilib}" ".so" sharedlib)
      string(FIND "${pumilib}" ".dylib" dynamiclib)
      find_library(lib ${libname} PATHS ${PUMI_DIR}/lib NO_DEFAULT_PATH)
      if (NOT "${sharedlib}" MATCHES "-1" OR
          NOT "${staticlib}" MATCHES "-1" OR
          NOT "${dynamiclib}" MATCHES "-1"  )
        set(MDECPP_EXT_LIBS "${pumilib} ${MDECPP_EXT_LIBS}")
      elseif (NOT "${lib}" MATCHES "lib-NOTFOUND")
        set(MDECPP_EXT_LIBS "${lib} ${MDECPP_EXT_LIBS}")
      elseif ("${lib}" MATCHES "lib-NOTFOUND" AND
              NOT "${libname}" MATCHES "can" AND
              NOT "${libname}" MATCHES "pthread")
        message(FATAL_ERROR "SCOREC lib ${libname} not found")
      endif()
    endforeach()
  endif()
  # Define the variable 'MDECPP_EXT_LIBS': handle other (not PUMI) libs
  foreach(lib ${TPL_LIBRARIES})
    get_filename_component(suffix ${lib} EXT)
    # handle interfaces (e.g., SCOREC::apf)
    if ("${lib}" MATCHES "SCOREC::.*" OR "${lib}" MATCHES "Ginkgo::.*" OR "${lib}" MATCHES "ParMoonolith::.*")
    elseif (TARGET "${lib}")
      mdecpp_get_target_options(${lib} CompileOpts LinkOpts)
      # Removing duplicates may lead to issues:
      # list(REMOVE_DUPLICATES CompileOpts)
      # list(REMOVE_DUPLICATES LinkOpts)
      string(REPLACE ";" " " COpts "${CompileOpts}")
      string(REPLACE ";" " " LOpts "${LinkOpts}")
      # message(STATUS "${lib}[COpts]: '${COpts}'")
      # message(STATUS "${lib}[LOpts]: '${LOpts}'")
      set(MDECPP_TPLFLAGS "${MDECPP_TPLFLAGS} ${COpts}")
      set(MDECPP_EXT_LIBS "${MDECPP_EXT_LIBS} ${LOpts}")
      # message(FATAL_ERROR "***** interface lib found ... exiting *****")
      # handle static and shared libs
    elseif ("${suffix}" STREQUAL "${CMAKE_SHARED_LIBRARY_SUFFIX}")
      get_filename_component(dir ${lib} DIRECTORY)
      get_filename_component(fullLibName ${lib} NAME_WE)
      string(REGEX REPLACE "^lib" "" libname ${fullLibName})
      set(MDECPP_EXT_LIBS
          "${MDECPP_EXT_LIBS} ${shared_link_flag}${dir} -L${dir} -l${libname}")
    else()
      set(MDECPP_EXT_LIBS "${MDECPP_EXT_LIBS} ${lib}")
    endif()
  endforeach()

  # Create the build-tree version of 'config.mk'
  configure_file(
    "${PROJECT_SOURCE_DIR}/config/config.mk.in"
    "${PROJECT_BINARY_DIR}/config/config.mk")
  # Copy 'test.mk' from the source-tree to the build-tree
  configure_file(
    "${PROJECT_SOURCE_DIR}/config/test.mk"
    "${PROJECT_BINARY_DIR}/config/test.mk" COPYONLY)

  # Update variables for the install-tree version of 'config.mk'
  set(MDECPP_INC_DIR "${CMAKE_INSTALL_PREFIX}/include")
  set(MDECPP_LIB_DIR "${CMAKE_INSTALL_PREFIX}/lib")
  set(MDECPP_TEST_MK "${CMAKE_INSTALL_PREFIX}/share/mdecpp/test.mk")
  set(MDECPP_CONFIG_EXTRA "")

  # Create the install-tree version of 'config.mk'
  configure_file(
    "${PROJECT_SOURCE_DIR}/config/config.mk.in"
    "${PROJECT_BINARY_DIR}/config/config-install.mk")

  # Install rules for 'config.mk' and 'test.mk'
  install(FILES ${PROJECT_SOURCE_DIR}/config/test.mk
    DESTINATION ${CMAKE_INSTALL_PREFIX}/share/mdecpp/)
  install(FILES ${PROJECT_BINARY_DIR}/config/config-install.mk
    DESTINATION ${CMAKE_INSTALL_PREFIX}/share/mdecpp/ RENAME config.mk)

endfunction()

# =============================================================================
# Unit Testing Utilities
# =============================================================================

# Generic function to find files matching a pattern and group them by top-level directory
# Arguments:
#   SEARCH_ROOT - root directory to search from
#   PATTERN - glob pattern to match files (e.g., "unit_test_*.cc", "*.cpp")
#   OUT_DIRS - output variable name for list of top-level directories found
#   OUT_PREFIX - variable prefix for grouped files (creates ${OUT_PREFIX}_${dir} for each directory)
#
# Example:
#   mdecpp_group_files_by_dir("${CMAKE_SOURCE_DIR}/tests" "unit_test_*.cc" DIRS SOURCES)
#   # Creates: DIRS = list of directories, SOURCES_generic, SOURCES_algebra, etc.
function(mdecpp_group_files_by_dir SEARCH_ROOT PATTERN OUT_DIRS OUT_PREFIX)
  # Find files recursively
  file(GLOB_RECURSE FOUND_FILES
       RELATIVE "${SEARCH_ROOT}"
       "${SEARCH_ROOT}/*/${PATTERN}")

  # Group by top-level directory
  set(DIR_LIST)
  foreach(FILE_PATH ${FOUND_FILES})
    # Extract top-level directory name
    string(REGEX MATCH "^[^/\\]+" DIR_NAME "${FILE_PATH}")
    if(NOT DIR_NAME)
      set(DIR_NAME "root")
    endif()

    # Collect unique directories
    list(FIND DIR_LIST "${DIR_NAME}" IDX)
    if(IDX EQUAL -1)
      list(APPEND DIR_LIST "${DIR_NAME}")
    endif()

    # Make safe variable identifier and append file to group (locally first)
    string(MAKE_C_IDENTIFIER "${DIR_NAME}" DIR_ID)
    list(APPEND ${OUT_PREFIX}_${DIR_ID} "${FILE_PATH}")
  endforeach()

  # Return the list of directories
  set(${OUT_DIRS} ${DIR_LIST} PARENT_SCOPE)

  # Export all grouped files to parent scope
  foreach(DIR_NAME ${DIR_LIST})
    string(MAKE_C_IDENTIFIER "${DIR_NAME}" DIR_ID)
    set(${OUT_PREFIX}_${DIR_ID} ${${OUT_PREFIX}_${DIR_ID}} PARENT_SCOPE)
  endforeach()
endfunction()

# Function to add a unit test target
# Arguments:
#   TARGET_NAME - name of the test executable
#   MAIN_FILE - main file (e.g., "unit_test_main.cc" or "gpu_unit_test_main.cc")
#   SOURCES - list of test source files for this target
#   TEST_PREFIX - prefix for test names (e.g., "generic." or "generic.gpu.")
#   USE_CUDA - whether to compile with CUDA (ON/OFF)
#   TESTS_ROOT - root directory of tests (e.g., "${CMAKE_SOURCE_DIR}/tests")
#
# Example:
#   add_mdecpp_unit_test("unit_test_generic" "unit_test_main.cc" 
#                        "${TEST_SOURCES}" "generic." OFF "${CMAKE_SOURCE_DIR}/tests")
function(add_mdecpp_unit_test TARGET_NAME MAIN_FILE SOURCES TEST_PREFIX USE_CUDA TESTS_ROOT)
  # Convert relative paths to absolute
  set(ABS_SOURCES)
  foreach(S ${SOURCES})
    list(APPEND ABS_SOURCES "${TESTS_ROOT}/${S}")
  endforeach()

  # Mark sources as CUDA if needed
  if(USE_CUDA)
    set_source_files_properties(${MAIN_FILE} ${ABS_SOURCES} PROPERTIES LANGUAGE CUDA)
  endif()

  # Build the executable
  mdecpp_add_executable(${TARGET_NAME} ${MAIN_FILE} ${ABS_SOURCES})

  # Link GoogleTest
  if(GTEST_FOUND)
    target_link_libraries(${TARGET_NAME} mdecpp ${GTEST_LIBRARIES})
    target_include_directories(${TARGET_NAME} PRIVATE ${GTEST_INCLUDE_DIRS})
  else()
    target_link_libraries(${TARGET_NAME} mdecpp)
    message(WARNING "GoogleTest not found for ${TARGET_NAME}. Configure with -DMDECPP_USE_GTEST=ON and set GTEST_ROOT if needed.")
  endif()

  # Add to all tests target
  add_dependencies(${MDECPP_ALL_TESTS_TARGET_NAME} ${TARGET_NAME})

  # Register tests with CTest
  if(GTEST_FOUND)
    include(GoogleTest)
    gtest_discover_tests(${TARGET_NAME}
      DISCOVERY_MODE PRE_TEST
      TEST_PREFIX "${TEST_PREFIX}"
    )
  else()
    # Fallback: run the binary as a single test
    add_test(NAME "${TEST_PREFIX}" COMMAND ${TARGET_NAME})
  endif()
endfunction()
