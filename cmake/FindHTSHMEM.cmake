set(HTSHMEM_PATH "")

# Add user defined HTSHMEM_HOME to HTSHMEM_PATH
if(DEFINED ENV{HTSHMEM_HOME})
  list(APPEND HTSHMEM_PATH "$ENV{HTSHMEM_HOME}")
endif()

# Add user defined HPCC_PATH to HTSHMEM_PATH
if(DEFINED ENV{HPCC_PATH})
    list(APPEND HTSHMEM_PATH "$ENV{HPCC_PATH}/")
else()
    list(APPEND HTSHMEM_PATH "/opt/hpcc/")
endif()

message(STATUS "HTSHMEM search path: ${HTSHMEM_PATH}")

find_path(HTSHMEM_INCLUDE_DIR
    NAMES htshmem.h
    HINTS ${HTSHMEM_PATH}
    PATH_SUFFIXES include include/htshmem src/include
    NO_DEFAULT_PATH
)

find_library(HTSHMEM_HOST_LIBRARY
    NAMES htshmem_host
    HINTS ${HTSHMEM_PATH}
    PATH_SUFFIXES lib build/src
    NO_DEFAULT_PATH
)

find_library(HTSHMEM_DEVICE_LIBRARY
    NAMES htshmem_device
    HINTS ${HTSHMEM_PATH}
    PATH_SUFFIXES lib build/src
    NO_DEFAULT_PATH
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(HTSHMEM
    REQUIRED_VARS HTSHMEM_HOST_LIBRARY HTSHMEM_DEVICE_LIBRARY HTSHMEM_INCLUDE_DIR
    FAIL_MESSAGE "HTSHMEM not Found, please set 'HTSHMEM_HOME' to htshmem source code directory OR set 'HPCC_PATH' which has htshmem under it"
)

if(HTSHMEM_FOUND)
    message(STATUS "Found HTSHMEM lib: ${HTSHMEM_HOST_LIBRARY} ${HTSHMEM_DEVICE_LIBRARY}")
    set(HTSHMEM_INCLUDE_DIRS ${HTSHMEM_INCLUDE_DIR})

    if(NOT TARGET HTSHMEM::htshmem_host)
        add_library(HTSHMEM::htshmem_host SHARED IMPORTED)
        set_target_properties(HTSHMEM::htshmem_host PROPERTIES
            IMPORTED_LOCATION "${HTSHMEM_HOST_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${HTSHMEM_INCLUDE_DIR}"
        )
    endif()

    if(NOT TARGET HTSHMEM::htshmem_device)
        add_library(HTSHMEM::htshmem_device STATIC IMPORTED)
        set_target_properties(HTSHMEM::htshmem_device PROPERTIES
            IMPORTED_LOCATION "${HTSHMEM_DEVICE_LIBRARY}"
        )
    endif()
endif()
