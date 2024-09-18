# mde/integrate/CMakeLists.txt
set(INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR})
set(LIBRARY_DIRS)
list(APPEND INCLUDE_DIRS ${MDE_ROOT_DIR})
list(APPEND INCLUDE_DIRS random)

add_library(integrate INTERFACE)
target_include_directories(integrate INTERFACE ${INCLUDE_DIRS})
target_link_libraries(integrate PUBLIC ${LIBRARY_DIRS})

add_subdirectory(test)
