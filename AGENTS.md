# Mars HTHPCC 移植（triton-mars）

> 本仓库是 Triton 的 Mars HTHPCC（hpcc）源码移植版：上游 Triton 源码 + 第一方 `mars`
> codegen 后端（`third_party/mars/`）。当前版本线标识：**triton3.9.0-hpcc3.10.2.6**
> （`main`，Triton 3.9.0 + mars 后端全源码；另有 `3.6` 分支 = Triton 3.6.0 线）。
> 本节为移植侧关键事项；其下的上游 Triton 开发指南原样保留。

> **Mars 版本**：`triton3.9.0-hpcc3.10.2.6`。

## 构建环境

- **HPCC SDK 3.10.2.6**（`/opt/hpcc`）：`htcc`、`mlir-translate`、`mlir-opt` 作为**子进程
  文本交接**使用（不链入、无 ABI 混杂）；`mars` 后端经 `HPCC_PATH` / `knobs.mars` 定位 SDK。
- **LLVM/MLIR 开发包**：
  - 3.9 线（`main`）：使用 Triton 自 pin 的 LLVM（`cmake/llvm-info.json`，`b010a18d`）；
    HPCC 方言 TableGen 定义自包含（`.td` 可干净再生，intrinsic 走字符串名 `llvm.htc.*`），
    无需补丁版 MLIR。
  - 3.6 线（分支 `3.6`）：`LLVM_SYSPATH` 指向 mars_llvm 开发包（LLVM/MLIR，含 HPCC 方言/
    HTCore 内建）。
- Python 3.12 离线真卡机构建；CMake + Ninja；`TRITON_CODEGEN_BACKENDS` 选择后端（mars
  选中时联编 nvidia/amd 方言库）。
- 构建：`cmake -B build -DLLVM_SYSPATH=<llvm-install> -DTRITON_CODEGEN_BACKENDS="nvidia;amd;mars" -DTRITON_BUILD_UT=OFF -DTRITON_CACHE_PATH=<cache>`，
  然后 `ninja -C build`；Python 包（`python/triton/`）装入 venv、`libtriton.so` 置于
  `triton/_C/libtriton.so`。
- **长构建**：离线长构建建议 `nohup setsid ... &` detach + 日志轮询（128 核机全量约
  数十分钟级）。

## 编译坑（实机踩坑 → 规避）

- `htcc` 不认旧 `--keep` 参数（已移除）——构建脚本/调用处不得传 `--keep`。
- `translate_llvmir_to_hcfatbin` 的 GIL 释放段只包 `system()` 调用：公开 fork 原码在
  GIL 释放态构造 `py::bytes` 会 segfault，本树已修——改动该段时保持同一约束。
- mathlib 位码必须用 HPCC 版（`ext_hpcc_mathlib.bc`，符号 `hc_math_func_*`/`__hckl_*`）；
  上一代栈位码符号无法链接。
- 版本号定义于 `setup.py` 的 `TRITON_VERSION` + `python/triton/__init__.py` 的 `__version__`。

## 验证状态（真卡实测）

3.9 线（`main`，Mars X201 真卡）：

| kernel | 结果 |
|---|---|
| vector-add | `max\|diff\| = 0.0` |
| sum-reduction（`tl.sum`） | rel `7.63e-07` |
| matmul fp16 → fp32 | rel `5.309e-07`（= 3.6 基线） |
| matmul fp32（ieee / tf32） | rel `1.06e-06` / `7.1e-04` |
| matmul，opt-MMA perm 路径 | rel `2.1e-07` |

3.6 线（分支 `3.6`）：vector-add diff `0.0`、sum-reduction rel `1.33e-06`；另在 sglang
栈上做广度功能套件 **16/16 maxdiff=0.0**（elementwise fp16/bf16/fp32、row 归约、
`tl.dot` matmul fp16/bf16 × 3 shape、softmax、atomic add、num_warps 1/2/4/8 matmul）。

## 功能测试闭环与 runner 记录（2026-12-25，§5A；AGENTS 承载不写入 README）

| 日期 | 场景 | 结论 | 说明与处理 |
|---|---|---|---|
| 2026-12-25 | 一键 runner 入库 + 真机终验 | **ALL PASS** | `bash mars/tests/run_all.sh`（flock + env 探针 GPUTarget("hpcc",80,64) + vector-add max\|diff\|=0.0 + sum-reduction rel 8.8e-08；fa-venv 3.6.0+mars wheel）；**bring-up 坑入档**：`@triton.jit` 不能从 stdin 定义（inspect 源码内省）→ kernel 必须落盘 .py 文件执行；heredoc 包装陷阱清理 |
| 2026-12-25 | 四态清单新增 | 在位 | `mars/reports/ops-coverage.md`（实证面 6/6=100%；fp8/int8 dot ⏳ 不计分母）；README 中英双版十节；README 红线修复（Mars 版本行移本文件） |
| 2026-12-25 | 分支拓扑核对 | 在位 | origin/main = 3.9 线（ab701d2 port + 3c09394 f32 fix）；本地旧孤儿提交 2a7f8bc（3.6 线快照）保留为 `legacy-3.6-port` 本地分支不推送；真机仅 3.6 wheel 在位 → 门禁以 3.6 wheel 实证，main(3.9) 线真机复跑待 3.9 venv（既有 3.9 线 AGENTS 验证表在案） |

## 已知限制/边界

- pyhtshmem 绑定构建需 CUDA 工具链（源码已迁移，环境 blocker；核心编译路径不受影响）。
- hctle/TLE 可选特性未移植（条件导入守卫，基础路径不依赖）。
- `triton_dist` Python 层仅改名对齐，未逐文件对齐最新内部态。
- fp8 等量化 dtype 的 dot 路径未在 mars 后端专项验证（如实标注：未实测）。本包是编译器，
  无包级量化支持——量化 kernel（fp8/int8 GEMM 等）取决于用户 Triton 程序与后端 lowering
  支持；真卡验证覆盖 fp16/bf16/fp32 的 elementwise、归约、`tl.dot` matmul（含 MMA 与
  perm 布局）、softmax、atomic 路径。

## 相关技能

本地技能：`mars-hpcc-offline-build`（离线真卡构建）、`mars-hpcc-github`（发布规范）。

---

# Working on Triton

## Block Programming Model
- Triton and Gluon programs operate on logical blocks, not independent hardware threads. Scalar values, scalar control flow, and memory descriptor origins are uniform within a logical block or warp-specialized execution region. Per-element variation must be represented by tensors with valid layouts. Membar inserts the required intra-CTA barriers so shared-memory operations obey this block-level model from the user's perspective.
- Do not introduce hidden lane- or warp-varying scalars through inline assembly, hardware IDs, or other backdoors. Such programs violate the programming model and must not be used as reproducers or as justification for compiler guards. Hardware IDs used by compiler lowerings to implement layouts are different from source-level scalar values.
- Block-uniform does not mean loop-invariant or identical across warp-specialized regions. Preserve physical alias, execution-region, and iteration-boundary checks when reasoning about synchronization, as well as the documented waits for asynchronous operations.
- Regression tests must be expressible as valid Triton/Gluon block programs. Targeted PTX delays may expose an existing race, but must not change values, memory effects, synchronization, or thread participation, or introduce divergence.

## Descriptor Memory Effects
- Shared-memory read/write effects access only the logical elements of their attached memory descriptor's view. This also applies to gathers, scatters, shared-memory atomic operations, and asynchronous copies; these operations do not access memory outside their descriptors.
- FP4 tensor copies do not touch the padding bytes introduced by their shared-memory layout. Padding affects the physical addresses of logical elements, not which elements an operation accesses.

## Build and Testing Guidelines
- Before running tests for native/compiler changes, run `make` in the triton directory to rebuild triton. DO NOT RUN `make` if you only changed Python code or code in `python/triton_kernels`.
- For compiler changes, add tests in `python/test/` (pytest) or test (lit). Keep GPU-only tests in `python/test/unit/` or `python/test/gluon/`, name them `test_<feature>_<condition>`, and avoid creating new test files unless requested.
- Run pytest with `-s --tb=short`. Run a single test with `pytest file.py::test_name`.
- The build dir is given by `BUILD_DIR := $(shell PYTHONPATH="./python" python3 -c 'from build_helpers import get_cmake_dir; print(get_cmake_dir())')`
- Run lit from the build dir:  `cd BUILD_DIR; ninja triton-opt; lit -v test/<path>.mlir` (example: `lit -v test/TritonNvidiaGPU/tmem_layouts.mlir`).
- Lit tests can be run locally (no GPU required).
- Compiler crashes sometimes print an MLIR reproducer (external_resources / mlir_reproducer). Save the full MLIR + {-# ... #-} metadata to `/tmp/<file>.mlir`, then run `triton-opt /tmp/<file>.mlir --run-reproducer` to reproduce locally.

## C++ Guidelines
- In C++, never put side-effecting code in `assert`. Assertions may be compiled out, so perform mutations and other required computation before the assertion and assert only the resulting condition. This guideline does not apply to Python `assert` statements.

## Lowering Guidelines
- Triton IR uses fixed-width integer types, not MLIR's `index` type. Do not report missing `index` support as a Triton bug.
- Lowerings must inspect only the operation they lower. Do not inspect other operations or follow loop-carried values; perform cross-operation reasoning in a separate analysis or transformation pass.
