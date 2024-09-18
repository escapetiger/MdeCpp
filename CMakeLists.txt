# CMakeLists.txt

cmake_minimum_required(VERSION 3.10)

# Set the project name
project(mde VERSION 1.0 LANGUAGES CXX)

# Set root path
string(REGEX REPLACE "/$" "" MDE_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# Set the C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Specify output directories for binaries and libraries
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

add_subdirectory(mde)

enable_testing()
add_test(NAME test_utils COMMAND test_utils)
add_test(NAME test_linalg COMMAND test_linalg)
add_test(NAME test_geometry COMMAND test_geometry)
add_test(NAME test_mesh COMMAND test_mesh)
add_test(NAME test_random COMMAND test_random)
add_test(NAME test_integrate COMMAND test_integrate)
add_test(NAME test_fem COMMAND test_fem)