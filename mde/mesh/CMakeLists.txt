# mde/mesh/CMakeLists.txt
set(INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND INCLUDE_DIRS ${MDE_ROOT_DIR})

add_library(mesh INTERFACE)
target_include_directories(mesh INTERFACE ${INCLUDE_DIRS})

add_subdirectory(test)

