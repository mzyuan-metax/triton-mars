cmake_minimum_required(VERSION 3.12)

find_package(
  Python3
  COMPONENTS Interpreter Development
  REQUIRED)
find_program(PYTHON_EXECUTABLE NAMES python3 python)
find_package(pybind11 CONFIG REQUIRED HINTS "${Python3_SITELIB}")

# find HPCC_PATH
if(DEFINED ENV{HPCC_PATH})
    set(HPCC_PATH $ENV{HPCC_PATH})
    message(STATUS "Using hpcc path from environment")
else()
    message(STATUS "Using default hpcc path")
endif()
message(STATUS "Using HPCC_PATH: ${HPCC_PATH}")

find_path(HPCC_INCLUDE_DIR
    NAMES hcr/hc_runtime.h hcr/hc_runtime.h
    HINTS ${HPCC_PATH}/include
    PATHS /opt/hpcc/include
)
if(HPCC_INCLUDE_DIR MATCHES "/hcr$")
    get_filename_component(HPCC_INCLUDE_DIR ${HPCC_INCLUDE_DIR} DIRECTORY)
endif()

find_path(HPCC_LIBRARY_DIR
    NAMES libhcruntime.so
    HINTS ${HPCC_PATH}/lib
    PATHS /opt/hpcc/lib
)

message(STATUS "Found HPCC_INCLUDE_DIR: ${HPCC_INCLUDE_DIR}")
message(STATUS "Found HPCC_LIBRARY_DIR: ${HPCC_LIBRARY_DIR}")

# ${HPCC_PATH}/include/
# ${HPCC_PATH}/include/hcr
include_directories(${HPCC_INCLUDE_DIR})
include_directories(${HPCC_INCLUDE_DIR}/hcr/)

# get pybind11 lib suffix
execute_process(
  COMMAND
    "${PYTHON_EXECUTABLE}" "-c"
    "import sys, importlib; s = importlib.import_module('distutils.sysconfig' if sys.version_info < (3, 10) else 'sysconfig'); print(s.get_config_var('EXT_SUFFIX') or s.get_config_var('SO'))"
  OUTPUT_VARIABLE PYTHON_MODULE_EXTENSION
  ERROR_VARIABLE PYTHON_MODULE_EXTENSION_ERR
  OUTPUT_STRIP_TRAILING_WHITESPACE)

file(GLOB LIB_FILES "pybind.cc")
message(STATUS "lib files: ${LIB_FILES}")

add_library(hpcc SHARED ${LIB_FILES})
set_target_properties(hpcc PROPERTIES PREFIX "" SUFFIX "${PYTHON_MODULE_EXTENSION}")
target_link_libraries(hpcc PUBLIC Python3::Module pybind11::headers ${HPCC_LIBRARY_DIR}/libhcruntime.so)
