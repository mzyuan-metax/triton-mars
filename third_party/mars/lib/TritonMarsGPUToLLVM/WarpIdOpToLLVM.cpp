#include "PatternTritonGPUOpToLLVM.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

using namespace mlir;
using namespace mlir::triton;

namespace {

// Lower ttg.warp_id to thread-id arithmetic.
//
// Since 3.9 the core lowering utilities (getLaneAndWarpId, used by
// emitIndices / emitRedundantThreadPredicate / MakeRange lowering) emit a
// ttg.warp_id op instead of computing the warp id arithmetically. The NVIDIA
// backend keeps the op legal in ConvertTritonGPUToLLVM and lowers it in a
// later NVGPUToLLVM pass; the AMD backend lowers it with a dedicated
// pattern. The HPCC/Mars target has no hardware warp-id register, and the
// op's omitUniformHint only affects NVIDIA shuffle-based uniformity hints,
// so lower the op back to the arithmetic form used before 3.9:
//
//   warpId = threadId / threadsPerWarp
//
// getThreadId() already handles the warp-group thread-id offset
// (AttrWarpIdOffsetName) and masks the result to numWarps * threadsPerWarp,
// so no extra offset handling is needed here.
class WarpIdOpPattern : public ConvertOpToLLVMPattern<triton::gpu::WarpIdOp> {
public:
  WarpIdOpPattern(LLVMTypeConverter &typeConverter, PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::gpu::WarpIdOp>(typeConverter, benefit) {}

  LogicalResult
  matchAndRewrite(triton::gpu::WarpIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // If there is only one warp, the warp ID is always 0.
    if (triton::gpu::lookupNumWarps(op) == 1) {
      rewriter.replaceOp(op, b.i32_val(0));
      return success();
    }

    int threadsPerWarp = triton::gpu::lookupThreadsPerWarp(rewriter);
    Value tid = getThreadId(rewriter, loc);
    Value warpId = b.udiv(tid, b.i32_val(threadsPerWarp));
    rewriter.replaceOp(op, warpId);
    return success();
  }
};

} // namespace

void mlir::triton::MARS::populateWarpIdOpToLLVMPattern(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<WarpIdOpPattern>(typeConverter, benefit);
}