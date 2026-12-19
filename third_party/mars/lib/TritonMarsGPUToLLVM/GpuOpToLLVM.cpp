// Lower mlir::gpu special-register / barrier ops to HPCC dialect ops.
//
// The 3.6 mars backend relied on the HPCC-flavored MLIR's
// mlir/Conversion/GPUToHPCC (populateGpuToHPCCConversionPatterns) and marked
// the gpu dialect illegal inside ConvertTritonGPUToLLVM. The MLIR shipped
// with the 3.9 toolchain no longer provides a GPUToHPCC conversion, so the
// patterns needed by the mars backend are implemented here.
//
// Without these patterns the gpu ops survive the conversion with their
// `index` result type while the type converter maps index -> i32, which
// makes the driver insert builtin.unrealized_conversion_cast bridges that
// later break `mlir-translate -mlir-to-llvmir`.

#include "PatternTritonGPUOpToLLVM.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/HPCCDialect.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace {

// gpu.block_id -> hpcc.block.id.{x,y,z}
struct BlockIdOpConversion
    : public ConvertOpToLLVMPattern<mlir::gpu::BlockIdOp> {
  using ConvertOpToLLVMPattern<
      mlir::gpu::BlockIdOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mlir::gpu::BlockIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resTy = getTypeConverter()->convertType(op.getResult().getType());
    Location loc = op.getLoc();
    Value newId;
    switch (op.getDimension()) {
    case mlir::gpu::Dimension::x:
      newId = rewriter.create<HPCC::BlockIdXOp>(loc, resTy);
      break;
    case mlir::gpu::Dimension::y:
      newId = rewriter.create<HPCC::BlockIdYOp>(loc, resTy);
      break;
    case mlir::gpu::Dimension::z:
      newId = rewriter.create<HPCC::BlockIdZOp>(loc, resTy);
      break;
    }
    rewriter.replaceOp(op, newId);
    return success();
  }
};

// gpu.thread_id -> hpcc.thread.id.{x,y,z}
struct ThreadIdOpConversion
    : public ConvertOpToLLVMPattern<mlir::gpu::ThreadIdOp> {
  using ConvertOpToLLVMPattern<
      mlir::gpu::ThreadIdOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mlir::gpu::ThreadIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resTy = getTypeConverter()->convertType(op.getResult().getType());
    Location loc = op.getLoc();
    Value newId;
    switch (op.getDimension()) {
    case mlir::gpu::Dimension::x:
      newId = rewriter.create<HPCC::ThreadIdXOp>(loc, resTy);
      break;
    case mlir::gpu::Dimension::y:
      newId = rewriter.create<HPCC::ThreadIdYOp>(loc, resTy);
      break;
    case mlir::gpu::Dimension::z:
      newId = rewriter.create<HPCC::ThreadIdZOp>(loc, resTy);
      break;
    }
    rewriter.replaceOp(op, newId);
    return success();
  }
};

// gpu.grid_dim -> hpcc.grid.dim.{x,y,z}
struct GridDimOpConversion
    : public ConvertOpToLLVMPattern<mlir::gpu::GridDimOp> {
  using ConvertOpToLLVMPattern<
      mlir::gpu::GridDimOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mlir::gpu::GridDimOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resTy = getTypeConverter()->convertType(op.getResult().getType());
    Location loc = op.getLoc();
    Value dim;
    switch (op.getDimension()) {
    case mlir::gpu::Dimension::x:
      dim = rewriter.create<HPCC::GridDimXOp>(loc, resTy);
      break;
    case mlir::gpu::Dimension::y:
      dim = rewriter.create<HPCC::GridDimYOp>(loc, resTy);
      break;
    case mlir::gpu::Dimension::z:
      dim = rewriter.create<HPCC::GridDimZOp>(loc, resTy);
      break;
    }
    rewriter.replaceOp(op, dim);
    return success();
  }
};

// gpu.block_dim -> hpcc.block.dim.{x,y,z}
struct BlockDimOpConversion
    : public ConvertOpToLLVMPattern<mlir::gpu::BlockDimOp> {
  using ConvertOpToLLVMPattern<
      mlir::gpu::BlockDimOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mlir::gpu::BlockDimOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resTy = getTypeConverter()->convertType(op.getResult().getType());
    Location loc = op.getLoc();
    Value dim;
    switch (op.getDimension()) {
    case mlir::gpu::Dimension::x:
      dim = rewriter.create<HPCC::BlockDimXOp>(loc, resTy);
      break;
    case mlir::gpu::Dimension::y:
      dim = rewriter.create<HPCC::BlockDimYOp>(loc, resTy);
      break;
    case mlir::gpu::Dimension::z:
      dim = rewriter.create<HPCC::BlockDimZOp>(loc, resTy);
      break;
    }
    rewriter.replaceOp(op, dim);
    return success();
  }
};

// gpu.barrier -> hpcc.barrier
struct GpuBarrierOpConversion
    : public ConvertOpToLLVMPattern<mlir::gpu::BarrierOp> {
  using ConvertOpToLLVMPattern<
      mlir::gpu::BarrierOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mlir::gpu::BarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.create<HPCC::BarrierOp>(op.getLoc());
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void mlir::triton::MARS::populateGpuOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<BlockIdOpConversion, ThreadIdOpConversion, GridDimOpConversion,
               BlockDimOpConversion, GpuBarrierOpConversion>(typeConverter,
                                                             benefit);
}