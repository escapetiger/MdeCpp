# mde/mesh/test/CMakeLists.txt

file(GLOB test_src "*.cc")
add_executable(test_mesh ${test_src})
set(INCLUDE_DIRS)
set(LIBRARY_DIRS mesh)
list(APPEND INCLUDE_DIRS ${MDE_ROOT_DIR})

# Google test
find_package(GTest REQUIRED)
if (GTest_FOUND)
    message(STATUS "GTest found")
    list(APPEND LIBRARY_DIRS GTest::gtest_main)
else()
    message(STATUS "GTest not found")
endif()

target_include_directories(test_mesh PUBLIC ${INCLUDE_DIRS})
target_link_libraries(test_mesh PUBLIC ${LIBRARY_DIRS})

include(GoogleTest)
gtest_discover_tests(test_mesh)


