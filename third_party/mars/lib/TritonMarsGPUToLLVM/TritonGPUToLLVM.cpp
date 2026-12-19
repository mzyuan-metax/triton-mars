#include "TritonMarsGPUToLLVM/Passes.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/LLVMCommon/VectorPattern.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/HPCCDialect.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Membar.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "PatternTritonGPUOpToLLVM.h"
#include "Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_CONVERTTRITONGPUTOHPCC
#include "TritonMarsGPUToLLVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton::MARS;

namespace {

// pass ws related named attrs.
static void addAttrs(Operation *op, ArrayRef<mlir::NamedAttribute> attrs) {
  for (const NamedAttribute attr : attrs)
    op->setAttr(attr.getName(), attr.getValue());
}

class TritonLLVMFunctionConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMFunctionConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<index::IndexDialect>();
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<HPCC::HPCCDialect>();
    addLegalDialect<mlir::gpu::GPUDialect>();
    addLegalDialect<mlir::scf::SCFDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
  }
};

class TritonLLVMConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<HPCC::HPCCDialect>();
    // The gpu dialect must be lowered to HPCC ops inside this pass (see
    // GpuOpToLLVM.cpp): leaving gpu.block_id/thread_id etc. alive keeps
    // `index`-typed values around while the type converter maps index ->
    // i32, and the driver then emits unrealized_conversion_cast bridges
    // that mlir-translate cannot handle.
    addIllegalDialect<mlir::gpu::GPUDialect>();
    addIllegalDialect<triton::TritonDialect>();
    addIllegalDialect<triton::gpu::TritonGPUDialect>();
    addLegalDialect<mlir::scf::SCFDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
  }
};

struct ConvertTritonGPUToHpcc
    : public triton::impl::ConvertTritonGPUToHpccBase<ConvertTritonGPUToHpcc> {
  using ConvertTritonGPUToHpccBase::ConvertTritonGPUToHpccBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, HPCC::HPCCDialect>();
  }

  ConvertTritonGPUToHpcc(int32_t computeCapability)
      : ConvertTritonGPUToHpccBase({computeCapability}) {}

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
    TargetInfo targetInfo(computeCapability, 0);

    mlir::LowerToLLVMOptions option(context);
    option.overrideIndexBitwidth(32);
    TritonGPUToLLVMTypeConverter typeConverter(context, option, targetInfo);
    TritonLLVMConversionTarget convTarget(*context);

    // Allocate shared memory and set barrier
    ModuleAllocation allocation(mod);
    ModuleMembarAnalysis membarPass(allocation);
    membarPass.run();

    // Lower functions
    {
      mlir::LowerToLLVMOptions option(context);
      TritonGPUToLLVMTypeConverter typeConverter(context, option, targetInfo);
      TritonLLVMFunctionConversionTarget funcTarget(*context);
      RewritePatternSet funcPatterns(context);
      mlir::triton::populateFuncOpConversionPattern(
          typeConverter, funcPatterns, targetInfo, patternBenefitDefault);
      mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                            funcPatterns);
      if (failed(
              applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
        return signalPassFailure();
    }

    // initSharedMemory is run before the conversion of call and ret ops,
    // because the call op has to know the shared memory base address of each
    // function
    initSharedMemory(typeConverter);
    ModuleAxisInfoAnalysis axisInfoAnalysis(mod);
    OpBuilder::InsertPoint indexInsertPoint;

    RewritePatternSet patterns(context);
    int benefit = patternBenefitPrioritizeOverLLVMConversions;
    mlir::triton::MARS::populateViewOpToLLVMPatterns(typeConverter, patterns,
                                                      benefit);
    mlir::triton::MARS::populateConvertLayoutOpToLLVMPatterns(
        typeConverter, targetInfo, patterns,
        patternBenefitConvertLayoutOptimizedPattern);
    populateDotOpToLLVMPatterns(typeConverter, patterns, benefit);
    mlir::triton::MARS::populateSyncOpToLLVMPatterns(typeConverter, targetInfo,
                                                      patterns, benefit);
    populateElementwiseOpToLLVMPatterns(typeConverter, patterns,
                                        axisInfoAnalysis, computeCapability,
                                        targetInfo, benefit);
    populateLoadStoreOpToLLVMPatterns(typeConverter, targetInfo, patterns,
                                      axisInfoAnalysis, benefit);
    mlir::triton::MARS::populateReduceOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, benefit);
    mlir::triton::MARS::populateScanOpToLLVMPatterns(typeConverter, targetInfo,
                                                      patterns, benefit);
    mlir::triton::populateGatherOpToLLVMPatterns(typeConverter, patterns,
                                                 targetInfo, benefit);
    populateBarrierOpToLLVMPatterns(typeConverter, patterns, benefit);
    populateTensorPtrOpsToLLVMPatterns(typeConverter, patterns, benefit);
    mlir::triton::MARS::populateHistogramOpToLLVMPatterns(
        typeConverter, patterns, targetInfo, benefit);
    mlir::triton::populatePrintOpToLLVMPattern(typeConverter, patterns,
                                               targetInfo, benefit);
    mlir::triton::populateControlFlowOpToLLVMPattern(typeConverter, patterns,
                                                     targetInfo, benefit);
    mlir::triton::MARS::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                                     benefit);
    mlir::triton::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                              targetInfo, benefit);
    // 3.9 core utilities emit ttg.warp_id (see getLaneAndWarpId); lower it
    // for the HPCC/Mars target.
    mlir::triton::MARS::populateWarpIdOpToLLVMPattern(typeConverter, patterns,
                                                      benefit);
    // gpu.block_id/thread_id/grid_dim/block_dim/barrier -> HPCC dialect ops
    // (the 3.9 MLIR no longer ships the GPUToHPCC conversion used by 3.6).
    mlir::triton::MARS::populateGpuOpToLLVMPatterns(typeConverter, patterns,
                                                    benefit);
    // TODO(thomas): this should probably be done in a separate step to not
    // interfere with our own lowering of arith ops. Add arith/math's patterns
    // to help convert scalar expression to LLVM.
    mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
    mlir::populateMathToLLVMConversionPatterns(typeConverter, patterns);
    mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                          patterns);
    mlir::triton::populateViewOpToLLVMPatterns(typeConverter, patterns,
                                               benefit);
    mlir::triton::populateAssertOpToLLVMPattern(typeConverter, patterns,
                                                targetInfo, benefit);
    mlir::triton::MARS::populateMemoryOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, axisInfoAnalysis, benefit);
    mlir::triton::populateMakeRangeOpToLLVMPattern(typeConverter, targetInfo,
                                                   patterns, benefit);
    mlir::triton::MARS::populateFp4ToFpScaledToLLVMPatterns(typeConverter,
                                                             patterns, benefit);
    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();

    // The core FuncOp conversion marks kernel entries with NVIDIA attributes
    // (nvvm.kernel, nvvm.reqntid = 32 * numWarps). The HPCC toolchain
    // consumes hpcc.kernel + hpcc.maxntid instead (64-thread warps), matching
    // the 3.6 backend behavior.
    attachHpccKernelAttributes(mod);
  }

private:
  /// Rewrite the NVIDIA kernel-entry attributes attached by the core FuncOp
  /// conversion into their HPCC equivalents:
  ///   nvvm.kernel = 1, nvvm.reqntid = [32 * numWarps]
  ///   ->
  ///   hpcc.kernel, hpcc.maxntid = [64 * numWarps]
  /// HPCC warps have 64 threads, so the thread count per CTA is doubled
  /// relative to the NVIDIA default.
  void attachHpccKernelAttributes(ModuleOp mod) {
    MLIRContext *ctx = mod.getContext();
    OpBuilder b(mod.getBodyRegion());
    mod.walk([&](LLVM::LLVMFuncOp funcOp) {
      if (!funcOp->getAttrOfType<IntegerAttr>("nvvm.kernel"))
        return;
      int numWarps = triton::gpu::lookupNumWarps(funcOp);
      if (auto totalNumWarps = funcOp->getParentOp()->getAttrOfType<
              IntegerAttr>("ttg.total-num-warps"))
        numWarps = totalNumWarps.getInt();
      funcOp->removeAttr("nvvm.kernel");
      funcOp->removeAttr("nvvm.reqntid");
      funcOp->setAttr("hpcc.kernel", UnitAttr::get(ctx));
      funcOp->setAttr(HPCC::HPCCDialect::getMaxntidAttrName(),
                      b.getI32ArrayAttr({64 * numWarps}));
    });
  }

  void initSharedMemory(LLVMTypeConverter &typeConverter) {
    ModuleOp mod = getOperation();
    OpBuilder b(mod.getBodyRegion());
    auto ctx = mod.getContext();
    auto loc = mod.getLoc();
    auto elemTy = typeConverter.convertType(b.getIntegerType(8));
    // Set array size 0 and external linkage indicates that we use dynamic
    // shared allocation to allow a larger shared memory size for each kernel.
    //
    // Ask for 16B alignment on global_smem because that's the largest we should
    // ever need (4xi32).
    auto arrayTy = LLVM::LLVMArrayType::get(elemTy, 0);

    auto global = b.create<LLVM::GlobalOp>(
        loc, arrayTy, /*isConstant=*/false, LLVM::Linkage::External,
        "global_smem", /*value=*/Attribute(), /*alignment=*/16,
        static_cast<unsigned>(HPCC::HPCCMemorySpace::kSharedMemorySpace));
  }

  static Value promoteOperand(OpBuilder &builder, Location loc, Value operand,
                              Type promotedType) {
    Type tensorPromotedType = cast<RankedTensorType>(operand.getType())
                                  .cloneWith(std::nullopt, promotedType);
    return builder.create<triton::FpToFpOp>(loc, tensorPromotedType, operand);
  }
};

} // anonymous namespace

namespace mlir {
namespace triton {
namespace MARS {

std::unique_ptr<OperationPass<ModuleOp>> createConvertTritonGPUToLLVMPass() {
  return std::make_unique<ConvertTritonGPUToHpcc>();
}
std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonGPUToLLVMPass(int32_t computeCapability) {
  return std::make_unique<ConvertTritonGPUToHpcc>(computeCapability);
}
} // namespace MARS
} // namespace triton
} // namespace mlir
