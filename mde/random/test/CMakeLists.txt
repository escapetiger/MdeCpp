# mde/random/test/CMakeLists.txt

file(GLOB test_src "*.cc")
add_executable(test_random ${test_src})
set(INCLUDE_DIRS)
set(LIBRARY_DIRS random)
list(APPEND INCLUDE_DIRS ${MDE_ROOT_DIR})

# Google test
find_package(GTest REQUIRED)
if (GTest_FOUND)
    message(STATUS "GTest found")
    list(APPEND LIBRARY_DIRS GTest::gtest_main)
else()
    message(STATUS "GTest not found")
endif()

target_include_directories(test_random PUBLIC ${INCLUDE_DIRS})
target_link_libraries(test_random PUBLIC ${LIBRARY_DIRS})

include(GoogleTest)
gtest_discover_tests(test_random)


