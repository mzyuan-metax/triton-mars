if(TRITON_USE_HPCC)
    add_triton_library(TritonDistributedToLLVM
        MARS/DistributedOpToLLVM.cpp
        MARS/ConvertMARSDistributedToLLVM.cpp

        DEPENDS
        TritonDistributedToLLVMConversionPassIncGen

        LINK_LIBS PUBLIC
        TritonGPUToLLVM
        DistributedIR
        TritonMarsGPUToLLVM
        TritonMarsGPUTransforms
    )
else()
    add_triton_library(TritonDistributedToLLVM
        NVIDIA/ConvertTritonDistributedToLLVM.cpp
        NVIDIA/DistributedOpToLLVM.cpp
        SIMTOpToLLVM.cpp
        AMD/LibDeviceToLLVM.cpp
        AMD/DistributedOpToLLVM.cpp
        AMD/ConvertAMDDistributedToLLVM.cpp

        DEPENDS
        TritonDistributedToLLVMConversionPassIncGen
        NVGPUAttrDefsIncGen

        LINK_LIBS PUBLIC
        TritonGPUToLLVM
        TritonProtonToLLVM
        DistributedIR
        SIMTIR
        TritonAMDGPUIR
        TritonAMDGPUToLLVM
        TritonAMDGPUDialectToLLVM
        TritonAMDGPUTransforms
        TritonAMDUtils
        TritonAMDAnalysis
    )
endif()
