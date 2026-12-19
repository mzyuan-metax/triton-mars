# HPCC dialect library: compiles the regenerated tablegen output (HPCCOps.cpp
# + include/mlir/Dialect/LLVMIR/*.inc, generated from HPCCOps.td) against the
# LLVM/MLIR configured via LLVM_SYSPATH.
add_triton_library(MLIRHPCCDialect
  HPCCOps.cpp

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  LLVMSupport
)