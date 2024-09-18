# mde/integrate/test/CMakeLists.txt
file(GLOB test_src "*.cc")
add_executable(test_integrate ${test_src})
# add_executable(test_integrate
#     main.cc test_orthotope.cc test_hypersphere.cc)
set(INCLUDE_DIRS)
set(LIBRARY_DIRS integrate linalg random)
list(APPEND INCLUDE_DIRS ${MDE_ROOT_DIR})

# Google test
find_package(GTest REQUIRED)
if (GTest_FOUND)
    message(STATUS "GTest found")
    list(APPEND LIBRARY_DIRS GTest::gtest_main)
else()
    message(STATUS "GTest not found")
endif()

target_include_directories(test_integrate PUBLIC ${INCLUDE_DIRS})
target_link_libraries(test_integrate PUBLIC ${LIBRARY_DIRS})

include(GoogleTest)
gtest_discover_tests(test_integrate)


