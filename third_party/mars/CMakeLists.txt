include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
# The HPCC backend guards its pass declarations (Passes.h / HPCCCommon.h) and
# several semantic branches with USE_HPCC. In the 3.6 tree this was injected by
# the top-level CMake via -DUSE_HPCC; keep it self-contained here so the mars
# backend compiles the same way regardless of the host CMake wiring.
add_compile_definitions(USE_HPCC)
# MLIR 24-git deprecates OpBuilder::create in favor of Op::create; the backend
# keeps the 3.6-era call style, so silence the (non-fatal) deprecation warning
# instead of rewriting hundreds of call sites during the port.
add_compile_options(-Wno-deprecated-declarations)
add_subdirectory(include)
add_subdirectory(lib)
if(TRITON_BUILD_PYTHON_MODULE)
  add_triton_plugin(TritonMars ${CMAKE_CURRENT_SOURCE_DIR}/triton_mars.cc LINK_LIBS TritonMarsGPUToLLVM MLIRHPCCDialect)
  target_link_libraries(TritonMars PRIVATE Python3::Module nanobind-static)
endif()
