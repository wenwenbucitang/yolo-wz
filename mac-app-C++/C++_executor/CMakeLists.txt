cmake_minimum_required(VERSION 3.20)
project(yolo_mac_cpp_executor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN YES)

add_library(yolo_mac_cpp_executor SHARED library.cpp)
set_target_properties(yolo_mac_cpp_executor PROPERTIES
    OUTPUT_NAME "yolo_mac_cpp_executor"
)
target_link_libraries(yolo_mac_cpp_executor PRIVATE "-framework ApplicationServices")
