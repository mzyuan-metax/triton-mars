/*
 * 2026 - Modified by Mars Integrated Circuits (Shanghai) Co., Ltd. All Rights
 * Reserved.
 */
#include "hc_runtime_wrapper.cuh"
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>

namespace py = pybind11;

PYBIND11_MODULE(hpcc, m) {
  py::enum_<hcMemcpyKind>(m, "hcMemcpyKind")
      .value("hcMemcpyHostToHost", hcMemcpyKind::hcMemcpyHostToHost)
      .value("hcMemcpyHostToDevice", hcMemcpyKind::hcMemcpyHostToDevice)
      .value("hcMemcpyDeviceToHost", hcMemcpyKind::hcMemcpyDeviceToHost)
      .value("hcMemcpyDeviceToDevice", hcMemcpyKind::hcMemcpyDeviceToDevice)
      .value("hcMemcpyDefault", hcMemcpyKind::hcMemcpyDefault)
      .export_values();

  m.def("hcMemcpyAsync", &hcMemcpyAsyncWrapper, "A wrapper for hcMemcpyAsync");
  py::enum_<hcError_t>(m, "hcError_t", py::module_local())
      .value("hcSuccess", hcError_t::hcSuccess);
  m.def("hcGetErrorString", &hcGetErrorStringWrapper,
        "A wrapper for hcGetErrorString");

  py::enum_<hcStreamWriteValue_flags>(m, "hcStreamWriteValue_flags")
      .value("HC_STREAM_WRITE_VALUE_DEFAULT",
             hcStreamWriteValue_flags::HC_STREAM_WRITE_VALUE_DEFAULT)
      .value("HC_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER",
             hcStreamWriteValue_flags::HC_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER)
      .export_values();
  m.def("hcStreamWriteValue32", &hcStreamWriteValue32Wrapper,
        "A wrapper for hcStreamWriteValue32");
  m.def("hcStreamWriteValue64", &hcStreamWriteValue64Wrapper,
        "A wrapper for hcStreamWriteValue64");

  py::enum_<hcStreamWaitValue_flags>(m, "hcStreamWaitValue_flags")
      .value("HC_STREAM_WAIT_VALUE_GEQ",
             hcStreamWaitValue_flags::HC_STREAM_WAIT_VALUE_GEQ)
      .value("HC_STREAM_WAIT_VALUE_EQ",
             hcStreamWaitValue_flags::HC_STREAM_WAIT_VALUE_EQ)
      .value("HC_STREAM_WAIT_VALUE_AND",
             hcStreamWaitValue_flags::HC_STREAM_WAIT_VALUE_AND)
      .value("HC_STREAM_WAIT_VALUE_NOR",
             hcStreamWaitValue_flags::HC_STREAM_WAIT_VALUE_NOR)
      .value("HC_STREAM_WAIT_VALUE_FLUSH",
             hcStreamWaitValue_flags::HC_STREAM_WAIT_VALUE_FLUSH)
      .export_values();
  m.def("hcStreamWaitValue32", &hcStreamWaitValue32Wrapper,
        "A wrapper for hcStreamWaitValue32");
  m.def("hcStreamWaitValue64", &hcStreamWaitValue64Wrapper,
        "A wrapper for hcStreamWaitValue64");
  m.def("hcGetErrorName", &hcGetErrorNameWrapper,
        "A wrapper for hcGetErrorName");
  py::enum_<hcParallelCopyEngine>(m, "hcParallelCopyEngine")
      .value("ParallelCopyEngine0", hcParallelCopyEngine::ParallelCopyEngine0)
      .value("ParallelCopyEngine1", hcParallelCopyEngine::ParallelCopyEngine1)
      .value("ParallelCopyEngine2", hcParallelCopyEngine::ParallelCopyEngine2)
      .value("ParallelCopyEngine3", hcParallelCopyEngine::ParallelCopyEngine3)
      .value("ParallelCopyEngine4", hcParallelCopyEngine::ParallelCopyEngine4)
      .value("ParallelCopyEngineDefault",
             hcParallelCopyEngine::ParallelCopyEngineDefault)
      .export_values();
  m.def("hcExtBatchCopyFlagAndWait", &hcExtBatchCopyFlagAndWaitWrapper,
        "A wrapper for hcExtBatchCopyFlagAndWait");
}
