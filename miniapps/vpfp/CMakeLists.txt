# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: vpfp/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

list(APPEND VPFP_COMMON_SOURCES
  dghs.cc
)

list(APPEND VPFP_COMMON_HEADERS
  common.h
	dghs.h
)

convert_filenames_to_full_paths(VPFP_COMMON_SOURCES)
convert_filenames_to_full_paths(VPFP_COMMON_HEADERS)

set(VPFP_COMMON_FILES
	EXTRA_SOURCES ${VPFP_COMMON_SOURCES}
	EXTRA_HEADERS ${VPFP_COMMON_HEADERS})

add_mdecpp_miniapp(vpfp1d
  MAIN vpfp1d.cc
  ${VPFP_COMMON_FILES}
  LIBRARIES mdecpp)

if (WIN32)
  # Symlinks need dev mode/admin on Windows; copy is the safe default
  add_custom_command(TARGET vpfp1d POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:vpfp1d>"
            "${CMAKE_CURRENT_SOURCE_DIR}/vpfp1d.exe"
    COMMENT "Copying vpfp1d.exe to source miniapp dir for quick run")
else()
  # POSIX: make/update a symlink named 'vpfp' next to sources
  add_custom_command(TARGET vpfp1d POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E remove -f "${CMAKE_CURRENT_SOURCE_DIR}/vpfp1d"
    COMMAND ${CMAKE_COMMAND} -E create_symlink
            "$<TARGET_FILE:vpfp1d>"
            "${CMAKE_CURRENT_SOURCE_DIR}/vpfp1d"
    COMMENT "Symlinking vpfp1d -> built binary in source miniapp dir")
endif()