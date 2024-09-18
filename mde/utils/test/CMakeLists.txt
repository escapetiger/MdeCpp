# mde/utils/test/CMakeLists.txt

file(GLOB test_src "*.cc")
add_executable(test_utils ${test_src})
set(INCLUDE_DIRS ${MDE_ROOT_DIR})
set(LIBRARY_DIRS utils)

# Google test
find_package(GTest REQUIRED)
if (GTest_FOUND)
    message(STATUS "GTest found")
    list(APPEND LIBRARY_DIRS GTest::gtest_main)
else()
    message(STATUS "GTest not found")
endif()


target_include_directories(test_utils PUBLIC ${INCLUDE_DIRS})
target_link_libraries(test_utils PUBLIC ${LIBRARY_DIRS})

include(GoogleTest)
gtest_discover_tests(test_utils)


