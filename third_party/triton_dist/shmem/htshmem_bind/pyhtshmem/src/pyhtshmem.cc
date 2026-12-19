#include "c10/cuda/CUDAGuard.h"
#include <ATen/ops/from_blob.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <host_device_common/htshmem_error.h>
#include <htshmem.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/all.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/python.h>

class LazyLogger {
public:
  LazyLogger(bool no_error = false) {
    _no_print = no_error;
    _no_error = no_error;
  };

  ~LazyLogger() {
    if (!_no_print) {
      std::cerr << _message.str() << std::endl;
    }
    if (!_no_error) {
      throw std::runtime_error(_message.str());
    }
  }

  template <typename T> LazyLogger &operator<<(const T &value) {
    _message << value;
    return *this;
  }

private:
  bool _no_print = false;
  bool _no_error = false;
  std::ostringstream _message;
};

#define CUDA_CHECK(cuda_error)                                                 \
  {                                                                            \
    if (cuda_error != cudaSuccess) {                                           \
      printf("cudaError %s in %s:%d\n", cudaGetErrorString(cuda_error),        \
             __func__, __LINE__);                                              \
      throw std::runtime_error("cuda error.");                                 \
    }                                                                          \
  }

#define PYHTSHMEM_CHECK(cond)                                                  \
  LazyLogger(cond) << __FILE__ << ":" << __LINE__                              \
                   << " Check failed: " #cond ". "
#define PYHTSHMEM_CHECK_NE(a, b) PYHTSHMEM_CHECK(((a) != (b)))

#define CHECK_HTSHMEMX(expr)                                                   \
  do {                                                                         \
    int x = expr;                                                              \
    if (x != HTSHMEM_SUCCESS) {                                                \
      throw std::runtime_error(__FILE__ ":" + std::to_string(__LINE__) +       \
                               " " #expr " failed with status code " +         \
                               std::to_string(x));                             \
    }                                                                          \
  } while (0)

namespace {
std::array<const char *, 5> kHtshmemInitStatus = {
    "HTSHMEM_STATUS_NOT_INITIALIZED", "HTSHMEM_STATUS_IS_BOOTSTRAPPED",
    "HTSHMEM_STATUS_IS_INITIALIZED", "HTSHMEM_STATUS_LIMITED_MPG",
    "HTSHMEM_STATUS_FULL_MPG"};
void check_htshmem_init() {
  CHECK(htshmemx_init_status() >= HTSHMEM_STATUS_IS_INITIALIZED);
}
} // namespace

extern "C" void flush_l2c(cudaStream_t stream);

#define HTSHMEMI_TYPENAME_P_IMPL_PYBIND(TYPENAME, TYPE)                        \
  void TYPENAME##_p(ptrdiff_t ptr, TYPE value, int peer) {                     \
    check_htshmem_init();                                                      \
    htshmem_##TYPENAME##_p((TYPE *)ptr, value, peer);                          \
  }

HTSHMEMI_REPT_FOR_STANDARD_RMA_TYPES(HTSHMEMI_TYPENAME_P_IMPL_PYBIND)
#undef HTSHMEMI_TYPENAME_P_IMPL_PYBIND

// Dont call this in main(), avoid call htshmem_free(ptr) after htshmem_finalize
inline torch::Tensor create_tensor(const std::vector<int64_t> &shape,
                                   c10::ScalarType dtype) {
  check_htshmem_init();
  auto option_gpu =
      at::TensorOptions().dtype(dtype).device(at::kCUDA).device_index(
          c10::cuda::current_device());
  auto size =
      torch::elementSize(dtype) *
      std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
  void *ptr = htshmem_malloc(size);
  CHECK(ptr != nullptr) << " htshmem_malloc failed for malloc " << size;
  return at::from_blob(
      ptr, shape, [](void *ptr) { htshmem_free(ptr); }, option_gpu);
}

std::vector<torch::Tensor>
htshmem_create_tensor_list(const std::vector<int64_t> &shape,
                           c10::ScalarType dtype) {
  check_htshmem_init();
  auto current_device = c10::cuda::current_device();
  auto option_gpu =
      at::TensorOptions(at::kCUDA).dtype(dtype).device_index(current_device);
  auto size = torch::elementSize(dtype) *
              std::accumulate(shape.begin(), shape.end(), (size_t)1,
                              std::multiplies<>());
  PYHTSHMEM_CHECK_NE(size, 0);
  int local_world_size = htshmem_team_n_pes(HTSHMEMX_TEAM_NODE);
  int rank = htshmem_my_pe();
  int local_rank = htshmem_team_my_pe(HTSHMEMX_TEAM_NODE);
  std::vector<torch::Tensor> tensors;
  tensors.reserve(local_world_size);
  at::cuda::device_synchronize();
  void *ptr = htshmem_malloc(size);

  CUDA_CHECK(cudaMemset(ptr, 0, size)); // memset the allocated buffer
  PYHTSHMEM_CHECK(ptr != nullptr);
  int rank_offset = rank - local_rank;
  for (int i = 0; i < local_world_size; i++) {
    int rank_global = i + rank_offset;
    if (rank == rank_global) {
      tensors.emplace_back(at::from_blob(
          ptr, shape,
          [=](void *ptr) {
            at::cuda::CUDAGuard guard(current_device);
            at::cuda::device_synchronize();
            htshmem_free(ptr);
            at::cuda::device_synchronize();
          },
          option_gpu));
    } else {
      void *rptr = htshmem_ptr(ptr, rank_global);
      PYHTSHMEM_CHECK(rptr != nullptr) << "rank " << rank;
      tensors.emplace_back(at::from_blob(rptr, shape, option_gpu));
    }
  }

  return tensors;
}

PYBIND11_MODULE(_pyhtshmem, m) {
  m.def("htshmemx_cumodule_init", [](intptr_t module) {
    CHECK_HTSHMEMX(htshmemx_cumodule_init((CUmodule)module));
  });
  m.def("htshmemx_cumodule_finalize", [](intptr_t module) {
    CHECK_HTSHMEMX(htshmemx_cumodule_finalize((CUmodule)module));
  });
  m.def("htshmem_malloc", [](size_t size) {
    void *ptr = htshmem_malloc(size);
    if (ptr == nullptr) {
      throw std::runtime_error("htshmem_malloc failed");
    }
    return (intptr_t)ptr;
  });
  m.def("htshmem_ptr", [](intptr_t ptr, int peer) {
    return (intptr_t)htshmem_ptr((void *)ptr, peer);
  });
  m.def("htshmemx_get_uniqueid", []() {
    htshmemx_uniqueid_t id;
    CHECK_HTSHMEMX(htshmemx_get_uniqueid(&id));
    std::string bytes((char *)&id, sizeof(id));
    return pybind11::bytes(bytes);
  });
  m.def("htshmemx_init_attr_with_uniqueid", [](int rank, int nranks,
                                               pybind11::bytes bytes) {
    htshmemx_uniqueid_t id;
    std::string id_str = bytes;
    if (id_str.size() != sizeof(id)) {
      throw std::runtime_error(
          "htshmemx_init_attr_with_uniqueid: invalid size");
    }
    htshmemx_init_attr_t init_attr;
    CHECK_HTSHMEMX(
        htshmemx_set_attr_uniqueid_args(rank, nranks, &id, &init_attr));
    memcpy(&id, id_str.data(), sizeof(id));
    CHECK_HTSHMEMX(htshmemx_init_attr(HTSHMEMX_INIT_WITH_UNIQUEID, &init_attr));
  });
#define HTSHMEMI_TYPENAME_P_PYBIND(TYPENAME, TYPE)                             \
  m.def("htshmem_" #TYPENAME "_p", &TYPENAME##_p);
  HTSHMEMI_REPT_FOR_STANDARD_RMA_TYPES(HTSHMEMI_TYPENAME_P_PYBIND)
#undef HTSHMEMI_TYPENAME_P_PYBIND
  m.def("htshmem_create_tensor",
        [](const std::vector<int64_t> shape, py::object dtype) {
          auto cast_dtype = torch::python::detail::py_object_to_dtype(dtype);
          return create_tensor(shape, cast_dtype);
        });
  m.def("htshmem_barrier_all", []() {
    check_htshmem_init();
    htshmem_barrier_all();
  });
  m.def("htshmem_barrier_all_on_stream", [](intptr_t stream) {
    htshmemx_barrier_all_on_stream((cudaStream_t)stream);
  });
  m.def(
      "htshmem_create_tensor_list_intra_node",
      [](const std::vector<int64_t> &shape, py::object dtype) {
        return htshmem_create_tensor_list(
            shape, torch::python::detail::py_object_to_dtype(std::move(dtype)));
      },
      py::arg("shape"), py::arg("dtype"));
  m.def("flush_l2c", [](intptr_t stream) { flush_l2c((cudaStream_t)stream); });
  m.def("htshmem_finalize", []() { htshmem_finalize(); });
}
