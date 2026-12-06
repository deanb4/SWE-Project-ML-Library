cmake_minimum_required(VERSION 3.18)
project(mllib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Linux: mllib is linked into the cnn_api shared library, which needs position-independent code
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

file(GLOB_RECURSE MLLIB_SOURCES CONFIGURE_DEPENDS src/*.cpp)
add_library(mllib ${MLLIB_SOURCES})
target_include_directories(mllib PUBLIC include)

# Tests (GoogleTest is downloaded automatically at configure time)
include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)  # use the same MSVC runtime as mllib
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(test_function tests/test_function.cpp tests/test_autograd.cpp tests/test_nn.cpp)
target_link_libraries(test_function PRIVATE mllib GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(test_function)


# Example programs
add_executable(xor examples/xor.cpp)
target_link_libraries(xor PRIVATE mllib)

add_executable(mnist_mlp examples/mnist_mlp.cpp)
target_link_libraries(mnist_mlp PRIVATE mllib)

add_executable(mnist_cnn examples/mnist_cnn.cpp)
target_link_libraries(mnist_cnn PRIVATE mllib)

# The CNN as a DLL the Python web server loads with ctypes (see app/)
add_library(cnn_api SHARED app/cnn_api.cpp)
target_include_directories(cnn_api PRIVATE examples) # for mnist_cnn_model.h
target_link_libraries(cnn_api PRIVATE mllib)