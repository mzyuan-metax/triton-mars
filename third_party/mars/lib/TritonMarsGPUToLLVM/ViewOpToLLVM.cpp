/*
 * 2026 - Modified by Mars Integrated Circuits (Shanghai) Co., Ltd. All Rights
 * Reserved.
 */
#include "TargetInfo.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "TritonMarsGPUTransforms/HPCCCommon.h"

#include "PatternTritonGPUOpToLLVM.h"

#include "Utility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using ::mlir::LLVM::getSharedMemoryObjectFromStruct;
using triton::gpu::SwizzledSharedEncodingAttr;

// --------------------------------------------------------------------------
// Ported from the 3.6-era core (triton/Dialect/Triton/IR/Utility.h and
// triton/Conversion/TritonGPUToLLVM/Utility.h, both under USE_HPCC guards).
// The 3.9 core no longer provides these mars-specific helpers; their only
// consumers are the ttg.extract_tensor / ttg.insert_tensor lowerings below.
// --------------------------------------------------------------------------
namespace mlir::triton {

// Delinearize supposing order is [0, 1, .., n]
template <typename T>
llvm::SmallVector<T> getSubMultiDimIndexImpl(T linearIndex,
                                             llvm::ArrayRef<T> shape) {
  // shape: {a, b, c, d}  ->  accMul: {1, a, a*b, a*b*c}
  size_t rank = shape.size();
  T accMul = product(shape.drop_back());
  T linearRemain = linearIndex;
  llvm::SmallVector<T> multiDimIndex(rank);
  for (int i = rank - 1; i >= 0; --i) {
    multiDimIndex[i] = linearRemain / accMul;
    linearRemain = linearRemain % accMul;
    if (i != 0) {
      accMul = accMul / shape[i - 1];
    }
  }
  return multiDimIndex;
}

template <typename T>
llvm::SmallVector<T> getSubMultiDimIndex(T linearIndex, llvm::ArrayRef<T> shape,
                                         llvm::ArrayRef<unsigned> order) {
  size_t rank = shape.size();
  assert(rank == order.size());
  auto reordered = applyPermutation(shape, order);
  auto reorderedMultiDim = getSubMultiDimIndexImpl<T>(linearIndex, reordered);
  llvm::SmallVector<T> multiDim(rank);
  for (unsigned i = 0; i < rank; ++i) {
    multiDim[order[i]] = reorderedMultiDim[i];
  }
  return multiDim;
}

} // namespace mlir::triton

namespace mlir::LLVM {
using namespace mlir::triton;

inline SmallVector<unsigned> emitSubOffsetForBlockedAndDotLayout(
    const Attribute &DistributedLayout, RankedTensorType type,
    ArrayRef<int64_t> ctaIdx, ArrayRef<int64_t> elemIdx) {
  auto srcLayout = type.getEncoding();
  assert(isa<triton::gpu::BlockedEncodingAttr>(srcLayout) ||
         isa<triton::gpu::DotOperandEncodingAttr>(srcLayout));
  llvm::SmallVector<unsigned> sizePerThread;
  if (isa<triton::gpu::BlockedEncodingAttr>(srcLayout)) {
    auto blockSrcLayout = dyn_cast<triton::gpu::BlockedEncodingAttr>(srcLayout);
    sizePerThread = llvm::to_vector(blockSrcLayout.getSizePerThread());
  } else if (isa<mlir::triton::gpu::DotOperandEncodingAttr>(srcLayout)) {
    auto dotLayout =
        dyn_cast<mlir::triton::gpu::DotOperandEncodingAttr>(srcLayout);
    auto mmaLayout =
        dyn_cast<mlir::triton::gpu::HPCCMmaEncodingAttr>(dotLayout.getParent());
    auto elemsMnk = mmaLayout.getElementsMNK();
    auto opIdx = dotLayout.getOpIdx();
    if (opIdx == 0) {
      sizePerThread = {elemsMnk[0], elemsMnk[2]};
    } else {
      sizePerThread = {elemsMnk[2], elemsMnk[1]};
    }
  } else {
    auto dotLinearEnc = dyn_cast<triton::gpu::LinearEncodingAttr>(srcLayout);
    if (!dotLinearEnc) {
      assert(false);
    }
    sizePerThread = llvm::to_vector(dotLinearEnc.getSizePerThread());
  }

  unsigned totalSizePerThreadPerCTA = 1;
  for (int i = 0; i < sizePerThread.size(); i++) {
    totalSizePerThreadPerCTA *= sizePerThread[i];
  }
  SmallVector<unsigned> linearIdx;
  for (int i = 0; i < ctaIdx.size(); i++) {
    for (int j = 0; j < elemIdx.size(); j++) {
      linearIdx.push_back(ctaIdx[i] * totalSizePerThreadPerCTA + elemIdx[j]);
    }
  }
  // sort sudIdx to match subElems for InsertTensor
  std::sort(linearIdx.begin(), linearIdx.end());
  return linearIdx;
}

inline SmallVector<unsigned> emitSubOffsetForMmaLayoutHPCC(
    const mlir::triton::gpu::HPCCMmaEncodingAttr &mmaLayout,
    RankedTensorType type, ArrayRef<int64_t> ctaIdx,
    ArrayRef<int64_t> elemIdx) {
  // 3.6 called triton::gpu::getShapePerCTATile here; the helper now lives in
  // the mars backend (hpcc::getShapePerCTATile).
  auto shapePerCTA = ::hpcc::getShapePerCTATile(type);
  // elemM*16*warp, elemN*16*warp
  auto srcEncodingLinear = triton::gpu::toLinearEncoding(type);
  auto threadsPerWarp = srcEncodingLinear.getThreadsPerWarp();
  auto warpsPerCTA = srcEncodingLinear.getWarpsPerCTA();

  auto elemsM = mmaLayout.getElementsMNK()[0];
  auto elemsN = mmaLayout.getElementsMNK()[1];
  SmallVector<unsigned> elemMN = {elemsM, elemsN};
  unsigned RepM = type.getShape()[0] / shapePerCTA[0];
  unsigned RepN = type.getShape()[1] / shapePerCTA[1];
  SmallVector<unsigned> numReplica = {RepM, RepN};

  SmallVector<unsigned> order;
  if (mmaLayout.getColMajor()) {
    order = {0, 1};
  } else {
    order = {1, 0};
  }
  SmallVector<unsigned> repMVec, repNVec, elemMVec, elemNVec;

  for (int i = 0; i < ctaIdx.size(); i++) {
    SmallVector<unsigned> multiCtaId =
        getSubMultiDimIndex<unsigned>(ctaIdx[i], numReplica, order);
    repMVec.push_back(multiCtaId[0]);
    repNVec.push_back(multiCtaId[1]);
  }
  for (int i = 0; i < elemIdx.size(); i++) {
    SmallVector<unsigned> multiElemId =
        getSubMultiDimIndex<unsigned>(elemIdx[i], elemMN, order);
    elemMVec.push_back(multiElemId[0]);
    elemNVec.push_back(multiElemId[1]);
  }
  SmallVector<unsigned> linearIdx;

  // rowMajor:
  // {elemsN, elemsM, 4, RepN, RepM}
  // {1, elemsN, elemsN * elemsM, elemsN * elemsM * 4, elemsN * elemsM * 4 *
  // RepN} tn + tm * elemsN + depth * elemsN * elemsM + repn * elemsN * elemsM *
  // 4 + repm * elemsN * elemsM * 4 * RepN

  // colMajor:
  // {elemsN, 4, repN, elemsM, repM}
  // {1, elemsN, 4*elemsN, 4*elemsN*repN, 4*elemsN*repN*elemsM}
  unsigned linear;
  for (int i = 0; i < repMVec.size(); i++) {
    for (int j = 0; j < elemMVec.size(); j++) {
      for (int d = 0; d < 4; d++) {
        if (!mmaLayout.getColMajor()) {
          linear = elemNVec[j] + elemMVec[j] * elemsN + d * elemsN * elemsM +
                   repNVec[i] * elemsN * elemsM * 4 +
                   repMVec[i] * elemsN * elemsM * 4 * RepN;
        } else {
          linear = elemNVec[j] + d * elemsN + repNVec[i] * 4 * elemsN +
                   elemMVec[j] * 4 * elemsN * RepN +
                   repMVec[i] * 4 * elemsN * RepN * elemsM;
        }
        linearIdx.push_back(linear);
      }
    }
  }
  // sort sudIdx to match subElems for InsertTensor
  std::sort(linearIdx.begin(), linearIdx.end());
  return linearIdx;
}

inline SmallVector<unsigned> emitSubOffsetForLayout(Attribute layout,
                                                    RankedTensorType type,
                                                    ArrayRef<int64_t> ctaIdx,
                                                    ArrayRef<int64_t> elemIdx) {
  // TODO: check offset for MMA colmajor Layout & DOT Layout
  auto srcLayout = type.getEncoding();
  if (auto blockedLayout =
          dyn_cast<mlir::triton::gpu::BlockedEncodingAttr>(srcLayout))
    return emitSubOffsetForBlockedAndDotLayout(blockedLayout, type, ctaIdx,
                                               elemIdx);
  if (auto mmaLayout =
          dyn_cast<mlir::triton::gpu::HPCCMmaEncodingAttr>(srcLayout))
    return emitSubOffsetForMmaLayoutHPCC(mmaLayout, type, ctaIdx, elemIdx);
  if (auto dotLayout =
          dyn_cast<mlir::triton::gpu::DotOperandEncodingAttr>(srcLayout))
    return emitSubOffsetForBlockedAndDotLayout(dotLayout, type, ctaIdx,
                                               elemIdx);

  llvm_unreachable("unsupported emitOffsetForLayout");
}

} // namespace mlir::LLVM

namespace {
struct ExtractTensorOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::ExtractTensorOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::ExtractTensorOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::ExtractTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // %dst = extract_tensor %source [%tileIdx][%subsizes]
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcTy = dyn_cast<RankedTensorType>(op.getSource().getType());
    if (!srcTy)
      return failure();
    auto srcLayout = srcTy.getEncoding();
    Value result = op.getResult();
    auto resultTy = dyn_cast<RankedTensorType>(result.getType());
    if (!resultTy)
      return failure();
    auto ctaIdx = op.getCtaIdx();
    auto elemIdx = op.getElemIdx();
    SmallVector<Value> subelems;
    ArrayRef<Type> types =
        cast<LLVM::LLVMStructType>(adaptor.getSource().getType()).getBody();

    auto subIdx =
        mlir::LLVM::emitSubOffsetForLayout(srcLayout, srcTy, ctaIdx, elemIdx);
    for (unsigned i : subIdx) {
      subelems.push_back(b.extract_val(types[i], adaptor.getSource(), i));
    }
    Value resultStruct =
        packLLElements(loc, getTypeConverter(), subelems, rewriter, resultTy);
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};

struct InsertTensorOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::InsertTensorOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::InsertTensorOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::InsertTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // %dst = insert_tensor %inserted %insert [%tileIdx][%subsizes]
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto insertedTy = dyn_cast<RankedTensorType>(op.getInserted().getType());
    if (!insertedTy)
      return failure();
    auto insertedLayout = insertedTy.getEncoding();
    auto insertTy = dyn_cast<RankedTensorType>(op.getInsert().getType());
    if (!insertTy)
      return failure();
    Value result = op.getResult();
    auto resultTy = dyn_cast<RankedTensorType>(result.getType());
    if (!resultTy)
      return failure();
    auto ctaIdx = op.getCtaIdx();
    auto elemIdx = op.getElemIdx();
    auto subelems = unpackLLElements(loc, adaptor.getInsert(), rewriter);
    auto subIdx = mlir::LLVM::emitSubOffsetForLayout(insertedLayout, insertedTy,
                                                     ctaIdx, elemIdx);
    unsigned idx = 0;
    auto resultStruct = adaptor.getInserted();
    auto resultStructTy = dyn_cast<LLVM::LLVMStructType>(
        getTypeConverter()->convertType(resultTy));
    assert(subIdx.size() == subelems.size());
    for (unsigned i : subIdx) {
      resultStruct =
          b.insert_val(resultStructTy, resultStruct, subelems[idx], i);
      ++idx;
    }
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};

struct BsmPermOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::BsmPermOp> {
  using ConvertOpToLLVMPattern<triton::gpu::BsmPermOp>::ConvertOpToLLVMPattern;
  using ValueTable = std::map<std::pair<unsigned, unsigned>, Value>;

  LogicalResult
  matchAndRewrite(triton::gpu::BsmPermOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto ctx = rewriter.getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcTy = dyn_cast<RankedTensorType>(op.getSrc1().getType());
    auto srcLayout = srcTy.getEncoding();
    Value result = op.getResult();
    auto resultTy = cast<RankedTensorType>(result.getType());
    ArrayRef<Type> types =
        cast<LLVM::LLVMStructType>(adaptor.getSrc1().getType()).getBody();

    auto llvmElemTy = typeConverter->convertType(resultTy.getElementType());

    auto dotOpEnc =
        mlir::dyn_cast<DotOperandEncodingAttr>(resultTy.getEncoding());
    auto mmaEnc = dyn_cast<HPCCMmaEncodingAttr>(
        dyn_cast<DotOperandEncodingAttr>(resultTy.getEncoding()).getParent());

    if (dotOpEnc.getOpIdx() != 1 || !srcTy.getElementType().isInteger(32) ||
        (!resultTy.getElementType().isF16() &&
         !resultTy.getElementType().isBF16())) {
      // TODO(): Currently only supports perm of B.
      assert(false && "Currently only supports perm of B");
    }

    auto elemMNK = mmaEnc.getElementsMNK();
    auto elemsN = elemMNK[dotOpEnc.getOpIdx()];
    int elemsK = elemMNK[2];

    Type elemType;
    if (resultTy.getElementType().isF16()) {
      elemType = type::f16Ty(ctx);
    } else if (resultTy.getElementType().isBF16()) {
      elemType = type::i16Ty(ctx);
    } else if (resultTy.getElementType().isF32()) { // TF32
      elemType = type::f32Ty(ctx);
    } else {
      assert(false && "Invalid smem load");
    }
    Type fp16x2Ty = vec_ty(elemType, 2);
    Value halfValuex2Front = b.undef(fp16x2Ty);
    Value halfValuex2Back = b.undef(fp16x2Ty);

    auto emit_perm_builtin = [&](Value firstVec, Value secondVec, int i32Idx,
                                 bool is_back) -> Value {
      std::string intrinsicPermName = "llvm.htc.byte.perm";
      StringRef permName(intrinsicPermName);

      Value offsetFront = b.i32_val(0x01000504);
      Value offsetBack = b.i32_val(0x03020706);

      SmallVector<Value> inputs(3);
      if (is_back) {
        inputs[2] = offsetBack;
      } else {
        inputs[2] = offsetFront;
      }
      inputs[0] = firstVec;
      inputs[1] = secondVec;
      ValueRange permValueRange(inputs);
      Value res = b.undef(i32_ty);
      res = mlir::LLVM::MARS::createBuiltinFunc(rewriter, loc, op, permName, i32_ty,
                                          permValueRange);
      return res;
    };

    int elemsSize = elemsN * elemsK;
    SmallVector<Value> outVals(32);
    Type elemV2Ty = vec_ty(llvmElemTy, 2);
    int halfOfElemsSize = elemsSize / 2;
    for (int j = 0; j < elemsSize / 2; j += 2 * elemsN) {
      for (int vec2idx = 0; vec2idx < elemsN / 2; ++vec2idx) {
        int index = (j / elemsN + vec2idx) * elemsK;
        int index_0 = 2 * vec2idx + elemsN * (j / elemsK);
        auto firstKVec = b.extract_val(types[index], adaptor.getSrc1(), index);
        auto secondKVec =
            b.extract_val(types[index + 1], adaptor.getSrc1(), index + 1);

        auto firstKVecSt = b.extract_val(types[index + elemsN],
                                         adaptor.getSrc1(), index + elemsN);
        auto secondKVecSt = b.extract_val(
            types[index + elemsN + 1], adaptor.getSrc1(), index + elemsN + 1);

        auto permValueI32Front =
            emit_perm_builtin(firstKVec, secondKVec, vec2idx, /*is_back*/ 0);
        auto permValueI32Back =
            emit_perm_builtin(firstKVec, secondKVec, vec2idx, /*is_back*/ 1);
        auto halfValuex2Front = b.bitcast(permValueI32Front, elemV2Ty);
        auto halfValuex2Back = b.bitcast(permValueI32Back, elemV2Ty);
        outVals[index_0] = b.extract_element(halfValuex2Front, b.i32_val(0));
        outVals[index_0 + 1] =
            b.extract_element(halfValuex2Front, b.i32_val(1));
        outVals[index_0 + elemsK] =
            b.extract_element(halfValuex2Back, b.i32_val(0));
        outVals[index_0 + 1 + elemsK] =
            b.extract_element(halfValuex2Back, b.i32_val(1));

        auto permValueI32FrontSt = emit_perm_builtin(firstKVecSt, secondKVecSt,
                                                     vec2idx, /*is_back*/ 0);
        auto permValueI32BackSt = emit_perm_builtin(firstKVecSt, secondKVecSt,
                                                    vec2idx, /*is_back*/ 1);
        auto halfValuex2FrontSt = b.bitcast(permValueI32FrontSt, elemV2Ty);
        auto halfValuex2BackSt = b.bitcast(permValueI32BackSt, elemV2Ty);
        outVals[index_0 + 2 * elemsK] =
            b.extract_element(halfValuex2FrontSt, b.i32_val(0));
        outVals[index_0 + 1 + 2 * elemsK] =
            b.extract_element(halfValuex2FrontSt, b.i32_val(1));
        outVals[index_0 + 3 * elemsK] =
            b.extract_element(halfValuex2BackSt, b.i32_val(0));
        outVals[index_0 + 1 + 3 * elemsK] =
            b.extract_element(halfValuex2BackSt, b.i32_val(1));
      }
    }

    Type elemTy = outVals[0].getType();
    auto regVal = op.getResult();
    auto regTy = cast<RankedTensorType>(regVal.getType());
    Value resultStruct =
        packLLElements(loc, getTypeConverter(), outVals, rewriter, regTy);
    rewriter.replaceOp(op, {resultStruct});

    return success();
  }
};

struct SwizzleTensorOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::SwizzleTensorOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::SwizzleTensorOp>::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(triton::gpu::SwizzleTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    Location loc = op->getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
    if (!srcTy)
      return failure();

    auto maxPhase = op.getMaxPhase();
    if (maxPhase == 1) {
      rewriter.replaceOp(op, {adaptor.getSrc()});
      return success();
    }

    Value result = op.getResult();
    auto resultTy = dyn_cast<RankedTensorType>(result.getType());
    if (!resultTy)
      return failure();

    auto inVec = op.getInVec();
    auto outVec = op.getOutVec();
    auto perPhase = op.getPerPhase();
    auto minVec = std::min(inVec, outVec);
    auto order = triton::gpu::getOrder(srcTy);

    auto swizzleSharedEnc = SwizzledSharedEncodingAttr::get(
        op->getContext(), outVec, perPhase, maxPhase, order,
        triton::gpu::getCGALayout(srcTy.getEncoding()));

    auto noSwizzleSharedEnc = SwizzledSharedEncodingAttr::get(
        op->getContext(), outVec, 1, 1, order,
        triton::gpu::getCGALayout(srcTy.getEncoding()));

    SmallVector<Value> colOffsets = triton::gpu::emitSwizzleColOffsets(
        rewriter, op, srcTy, srcTy.getShape(), swizzleSharedEnc,
        noSwizzleSharedEnc, minVec);

    auto srcElems = unpackLLElements(loc, adaptor.getSrc(), rewriter);
    unsigned numElems = srcElems.size();
    SmallVector<Value> llResult = srcElems;
    for (int i = 0; i < srcElems.size(); i++) {
      auto colOffset = colOffsets[i / minVec];
      llResult[i] = b.add(srcElems[i], colOffset);
    }
    Value resultStruct =
        packLLElements(loc, getTypeConverter(), llResult, rewriter, resultTy);
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};
} // namespace

void mlir::triton::MARS::populateViewOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<ExtractTensorOpConversion>(typeConverter, benefit);
  patterns.add<InsertTensorOpConversion>(typeConverter, benefit);
  patterns.add<BsmPermOpConversion>(typeConverter, benefit);
  patterns.add<SwizzleTensorOpConversion>(typeConverter, benefit);
}
