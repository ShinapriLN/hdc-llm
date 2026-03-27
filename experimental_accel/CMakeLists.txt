cmake_minimum_required(VERSION 3.10)
project(experimental_accel)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(OpenCL REQUIRED)
include_directories(${OpenCL_INCLUDE_DIRS})

include_directories(src)

add_library(custom_acc_core SHARED 
    src/tensor.cpp 
    src/bindings.cpp
)

target_link_libraries(custom_acc_core ${OpenCL_LIBRARIES})
