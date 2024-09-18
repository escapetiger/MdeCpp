# mde/geometry/CMakeLists.txt
set(INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND INCLUDE_DIRS ${MDE_ROOT_DIR})

add_library(geometry INTERFACE)
target_include_directories(geometry INTERFACE ${INCLUDE_DIRS})

add_subdirectory(test)
