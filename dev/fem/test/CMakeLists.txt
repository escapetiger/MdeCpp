# mde/fem/test/CMakeLists.txt

# Glob all .cc files in the test directory
file(GLOB test_src "*.cc")

# Add the executable for unit tests of utilities module
add_executable(test_fem ${test_src})

# Include the root directory for mde headers
set(INCLUDE_DIRS ${MDE_ROOT_DIR})

# Link directories for mde and GTest
set(LIBRARY_DIRS mde)

# Google test
find_package(GTest REQUIRED)
if (GTest_FOUND)
    message(STATUS "GTest found")
    list(APPEND LIBRARY_DIRS GTest::gtest_main)
else()
    message(STATUS "GTest not found")
endif()

target_include_directories(test_fem PUBLIC ${INCLUDE_DIRS})
target_link_libraries(test_fem PUBLIC ${LIBRARY_DIRS})

include(GoogleTest)
gtest_discover_tests(test_fem)


