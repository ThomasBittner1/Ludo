cmake_minimum_required(VERSION 3.18)
project(ludo_piece_symmetry LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Build for the game's environment unless an interpreter was selected explicitly.
if(NOT DEFINED Python_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/bin/python")
  set(Python_EXECUTABLE "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/bin/python")
endif()
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
set(PYBIND11_FINDPYTHON ON)
# Prefer the selected interpreter's headers; Ubuntu 24.04's pybind11 2.11
# predates NumPy 2 support.
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE PYBIND11_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
find_package(pybind11 2.12 CONFIG REQUIRED HINTS "${PYBIND11_CMAKE_DIR}")
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc)

pybind11_add_module(_piece_symmetry piece_symmetry.cpp)
target_compile_features(_piece_symmetry PRIVATE cxx_std_17)
target_compile_options(_piece_symmetry PRIVATE -Wall -Wextra -Wpedantic)
# Keep nearest-neighbor coordinate rounding consistent on x86 and ARM builds.
target_compile_options(_piece_symmetry PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off>)
target_include_directories(_piece_symmetry PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(_piece_symmetry PRIVATE ${OpenCV_LIBS})
# Keep the Python import independent of the build directory and ROS environment.
set_target_properties(_piece_symmetry PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
