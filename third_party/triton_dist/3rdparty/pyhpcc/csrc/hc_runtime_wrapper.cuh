/*
 * 2026 - Modified by Mars Integrated Circuits (Shanghai) Co., Ltd. All Rights
 * Reserved.
 */
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>
#include "hc_runtime.h"
#include "hckl/hc_device_runtime.h"
#include "hc_typedef.h"
#include "hc_runtime_api.h"

std::tuple<hcError_t> hcMemcpyAsyncWrapper(int64_t dst, const int64_t src,
                                           size_t count, hcMemcpyKind kind,
                                           int64_t stream) {
  auto result = hcMemcpyAsync(reinterpret_cast<void *>(dst),
                              reinterpret_cast<void *>(src), count, kind,
                              reinterpret_cast<hcStream_t>(stream));
  return std::make_tuple(result);
}

std::tuple<hcError_t>
hcStreamWriteValue32Wrapper(int64_t stream, int64_t addr, uint32_t value,
                            hcStreamWriteValue_flags flags) {
  auto result =
      hcStreamWriteValue32(reinterpret_cast<hcStream_t>(stream),
                           reinterpret_cast<void *>(addr), value, flags);
  return std::make_tuple(result);
}

std::tuple<hcError_t>
hcStreamWriteValue64Wrapper(int64_t stream, int64_t addr, uint64_t value,
                            hcStreamWriteValue_flags flags) {
  auto result =
      hcStreamWriteValue64(reinterpret_cast<hcStream_t>(stream),
                           reinterpret_cast<void *>(addr), value, flags);
  return std::make_tuple(result);
}

std::tuple<hcError_t>
hcStreamWaitValue32Wrapper(int64_t stream, int64_t addr, uint32_t value,
                           hcStreamWaitValue_flags flags) {
  auto result =
      hcStreamWaitValue32(reinterpret_cast<hcStream_t>(stream),
                          reinterpret_cast<void *>(addr), value, flags);
  return std::make_tuple(result);
}

std::tuple<hcError_t>
hcStreamWaitValue64Wrapper(int64_t stream, int64_t addr, uint64_t value,
                           hcStreamWaitValue_flags flags) {
  auto result =
      hcStreamWaitValue64(reinterpret_cast<hcStream_t>(stream),
                          reinterpret_cast<void *>(addr), value, flags);
  return std::make_tuple(result);
}

const char *hcGetErrorNameWrapper(hcError_t error) {
  return hcGetErrorName(error);
}

const char *hcGetErrorStringWrapper(hcError_t error) {
  return hcGetErrorString(error);
}

std::tuple<hcError_t> hcExtBatchCopyFlagAndWaitWrapper(
    std::vector<int64_t> &dst, std::vector<int64_t> &src,
    std::vector<hcParallelCopyEngine> &engine, std::vector<size_t> &count,
    std::vector<int64_t> &write_flag, std::vector<uint64_t> &write_value,
    std::vector<int64_t> &wait_flag, std::vector<uint64_t> &wait_value,
    int64_t stream) {
  size_t reqNum = dst.size();
  std::vector<hcCopyFlag_t> copyBatchArray(reqNum);
  for (int i = 0; i < reqNum; i++) {
    hcCopyFlag_t copyFlag;
    hcExtFlag_t writeFlag;
    hcExtFlag_t waitFlag;
    copyFlag.dst = reinterpret_cast<void *>(dst[i]);
    copyFlag.src = reinterpret_cast<void *>(src[i]);
    copyFlag.engine = engine[i];
    copyFlag.count = count[i];
    // TODO: support waitNum > 1
    if (wait_flag.size() > 0) {
      copyFlag.waitNum = 1;
      waitFlag.flag = reinterpret_cast<uint64_t *>(wait_flag[i]);
      waitFlag.value = wait_value[i];
      copyFlag.waits[0] = waitFlag;
    } else {
      copyFlag.waitNum = 0;
    }
    // TODO: support writeNum > 1
    copyFlag.writeNum = 1;
    writeFlag.flag = reinterpret_cast<uint64_t *>(write_flag[i]);
    writeFlag.value = write_value[i];
    copyFlag.writes[0] = writeFlag;
    copyBatchArray[i] = copyFlag;
  }

  auto result =
      hcExtBatchCopyFlagAndWait(copyBatchArray.data(), reqNum, nullptr, 0,
                                reinterpret_cast<hcStream_t>(stream));
  return std::make_tuple(result);
}
