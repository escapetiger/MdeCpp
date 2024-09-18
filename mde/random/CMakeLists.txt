# mde/random/CMakeLists.txt

set(INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND INCLUDE_DIRS ${MDE_ROOT_DIR})

add_library(random INTERFACE)
target_include_directories(random INTERFACE ${INCLUDE_DIRS})

add_subdirectory(test)
