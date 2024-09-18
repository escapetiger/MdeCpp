# mde/linalg/test/CMakeLists.txt

file(GLOB test_src "*.cc")
add_executable(test_linalg ${test_src})
set(INCLUDE_DIRS)
set(LIBRARY_DIRS linalg)

# Google test
find_package(GTest REQUIRED)
if (GTest_FOUND)
    message(STATUS "GTest found")
    list(APPEND LIBRARY_DIRS GTest::gtest_main)
else()
    message(STATUS "GTest not found")
endif()

# Eigen
find_package (Eigen3 3.3 REQUIRED NO_MODULE)
if (Eigen3_FOUND)
    message(STATUS "Eigen3 found")
    list(APPEND INCLUDE_DIRS ${EIGEN3_INCLUDE_DIR})
    list(APPEND LIBRARY_DIRS Eigen3::Eigen)
    add_definitions(-DUSE_EIGEN)
else()
    message(STATUS "Eigen3 not found")
endif()

target_include_directories(test_linalg PUBLIC ${INCLUDE_DIRS})
target_link_libraries(test_linalg PUBLIC ${LIBRARY_DIRS})

include(GoogleTest)
gtest_discover_tests(test_linalg)


