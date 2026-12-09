cmake_minimum_required(VERSION 3.20)
project(psmt2d_fwd CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT DEFINED MKL_ROOT)
  if(DEFINED ENV{MKLROOT} AND NOT "$ENV{MKLROOT}" STREQUAL "")
    set(_MKL_DEFAULT "$ENV{MKLROOT}")
  elseif(DEFINED ENV{CONDA_PREFIX} AND NOT "$ENV{CONDA_PREFIX}" STREQUAL "")
    set(_MKL_DEFAULT "$ENV{CONDA_PREFIX}")
  else()
    set(_MKL_DEFAULT "/opt/miniconda3")
  endif()
  set(MKL_ROOT "${_MKL_DEFAULT}" CACHE PATH "Prefix containing Intel MKL (mkl_rt)")
endif()

if(NOT EIGEN_INCLUDE_DIR)
  find_package(Eigen3 QUIET NO_MODULE)
  if(Eigen3_FOUND AND TARGET Eigen3::Eigen)
    get_target_property(_EIGEN3_INC Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
    list(GET _EIGEN3_INC 0 EIGEN_INCLUDE_DIR)
  else()
    find_path(EIGEN_INCLUDE_DIR Eigen/Sparse
      HINTS /opt/homebrew/include/eigen3 /usr/local/include/eigen3 /usr/include/eigen3
            "${MKL_ROOT}/include/eigen3" "${MKL_ROOT}/Library/include/eigen3"
            "$ENV{CONDA_PREFIX}/include/eigen3" "$ENV{CONDA_PREFIX}/Library/include/eigen3"
      REQUIRED)
  endif()
endif()

find_library(MKL_RT_LIB NAMES mkl_rt mkl_rt.2
  HINTS "${MKL_ROOT}/lib" "${MKL_ROOT}/lib/intel64" "${MKL_ROOT}/Library/lib"
        /opt/intel/oneapi/mkl/latest/lib/intel64 /opt/intel/oneapi/mkl/latest/lib
        /usr/lib/x86_64-linux-gnu /opt/miniconda3/lib /usr/local/lib
  REQUIRED)
get_filename_component(_MKL_LIB_DIR "${MKL_RT_LIB}" DIRECTORY)

find_package(Threads REQUIRED)

add_library(psmt2d_fwd SHARED
  src/mesh_and_material.cpp
  src/forward_solve.cpp
  src/adjoint_tangent.cpp
  src/c_api.cpp)

target_include_directories(psmt2d_fwd
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${EIGEN_INCLUDE_DIR}")

target_link_libraries(psmt2d_fwd PRIVATE "${MKL_RT_LIB}" Threads::Threads)

if(MSVC)
  message(FATAL_ERROR "psmt2d_fwd requires a POSIX environment (Linux, macOS, or WSL2); native Windows MSVC is not supported.")
else()
  target_compile_options(psmt2d_fwd PRIVATE $<$<NOT:$<CONFIG:Debug>>:-O3> -Wall -Wextra)
  target_compile_definitions(psmt2d_fwd PRIVATE $<$<NOT:$<CONFIG:Debug>>:NDEBUG> $<$<NOT:$<CONFIG:Debug>>:EIGEN_NO_DEBUG>)
  set_target_properties(psmt2d_fwd PROPERTIES
    BUILD_RPATH "${_MKL_LIB_DIR}"
    INSTALL_RPATH "${_MKL_LIB_DIR}")
endif()

include(GNUInstallDirs)
install(TARGETS psmt2d_fwd LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES include/psmt2d/psmt2d_c_api.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/psmt2d")
