# Builds fc4_check against an XNNPACK source tree, on an arm64 machine.
cmake_minimum_required(VERSION 3.20)
project(fc4_check C CXX ASM)
set(CMAKE_CXX_STANDARD 20)

add_subdirectory(${XNNPACK_SOURCE_DIR} xnnpack)

add_executable(fc4_check fc4_check.cc)
target_include_directories(fc4_check PRIVATE ${XNNPACK_SOURCE_DIR})
target_link_libraries(fc4_check PRIVATE XNNPACK pthreadpool)
