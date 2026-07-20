# ============================================================================
# Copyright (C) 2025, MdeCpp team.
# All rights reserved. See files LICENSE for details.
#
# File: benchmarks/CMakeLists.txt
# Author: Yi Cai
# E-mail: yicaim@stu.xmu.edu.cn
# ============================================================================

include_directories(BEFORE ${PROJECT_BINARY_DIR})

set(BENCHMARK_SRCS
  benchmark_random_sequences.cc
)

foreach(SRC_FILE IN LISTS BENCHMARK_SRCS)
  if (MDECPP_USE_CUDA)
    set_source_files_properties(${SRC_FILE} PROPERTIES LANGUAGE CUDA)
  endif()

  string(REPLACE ".cc" "" EXE_NAME "${SRC_FILE}")
  mdecpp_add_executable(${EXE_NAME} ${SRC_FILE})
  add_dependencies(${MDECPP_ALL_BENCHMARKS_TARGET_NAME} ${EXE_NAME})
  target_link_libraries(${EXE_NAME} mdecpp)
endforeach()
