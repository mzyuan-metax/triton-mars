# AGENTS.md — triton-mars

> 面向 AI agent 与开发者：本仓库是什么、如何构建、关键适配决策与真卡验证结果。
> 本仓库内容零厂商源栈标识，统一 **hpcc / mars / ht** 口径。

## 1. 仓库概述

- **项目**：triton-mars = [Triton](https://github.com/triton-lang/triton) **v3.6.0** + **`mars` codegen 后端**，面向 **Mars HTHPCC（hpcc）** GPU（`htcore1000/1500/1600`）。
- **Mars 版本**：`triton3.6.0-hpcc3.10.2.6`。
- **版本**：`3.6.0+mars3.10.2.6`（与 HPCC SDK 3.10.2.6 配套；定义于 `setup.py` 的 `TRITON_VERSION` 与 `python/triton/__init__.py` 的 `__version__`）。
- **基于**：Triton 3.6.0，面向 Mars HTHPCC（hpcc）栈做系统适配（命名 / 工具链统一 hpcc / mars / ht；迁移映射约定见本地笔记，不入本仓库）。
- **构建方式**：**全源码构建** —— triton 核心 + mars 后端 C++ 针对 mars_llvm（LLVM/MLIR 19）开发包编译出 `libtriton.so`，无预编译核心依赖。

## 2. mars 后端适配层

- `third_party/mars/backend/`：`compiler.py`（stages：make_ttir→make_ttgir→make_mlir→make_llir→make_hcfatbin）、`driver.py`+`driver.c`（JIT 运行时驱动，对接 `hc_runtime`）、`lib/ext_hpcc_mathlib.bc`
- `third_party/mars/lib/TritonMarsGPUToLLVM/`：op 级 lowering（LoadStore / Dot(MMA) / Elementwise / Reduce / ConvertLayout / Barrier / SPMD / View / TensorPtr / BuiltinFuncExt / Fp4ToFpScaled …）
- `third_party/mars/lib/TritonMarsGPUTransforms/`：pipeline / accelerate-matmul / optimize passes
- `third_party/mars/triton_mars.cc`：pybind `mars` 模块（`translate_llvmir_to_hcfatbin`（调 htcc 产 hcfatbin）、`mlir_opt`、`translate_mlir_to_llir`、`link_extern_libs`、pass 注册）
- `third_party/mars/include/TritonMarsGPUToLLVM/HPCCCompat.h`：bf16↔fp32 转换 shim（纯整数位操作：精确 widening / RNE narrowing）

## 3. 编译链

```
ttir → ttgir → mlir（in-process MLIR passes）
     → mlir-opt（bufferization 等，backends/mars/bin/mlir-opt）
     → mlir-translate（LLVM IR：triple "htc-mars-hpcchca"、llvm.htc.* intrinsics）
     → htcc（$HPCC_PATH/htgpu_llvm/bin/htcc --fatbin -hpcc-link -input-is-device
             --hpcc-path $HPCC_PATH -mllvm -inputFuncBC=$HPCC_PATH/lib/hpcc_kernellib.bc）
     → hcfatbin → hc_runtime 启动
```

## 4. 构建方式

依赖与步骤见 README「构建」。要点：
- `LLVM_SYSPATH` → mars_llvm 开发包；CMake 内置 **ZLIB::ZLIB / zstd::libzstd_shared fallback** IMPORTED target（缺开发头环境可 generate；链接器若需 `-lz` 需存在 `libz.so`）
- `TRITON_CODEGEN_BACKENDS=nvidia;amd;mars`；`TRITON_BUILD_DISTRIBUTED` 控制 triton_dist
- **dist 构建**：`build_pyhtshmem_project` / `build_pyhpcc_project` 使用通用 `cmake`/`make`；pyhpcc 绑定链接 `libhcruntime.so`，wrapper 头已补 `hckl/hc_device_runtime.h` + `hc_typedef.h` + `hc_runtime_api.h`；pyhtshmem 绑定含 `.cu` 源（需 CUDA 工具链或等价物）
- 长构建用 `nohup setsid ... &` detach + 日志轮询（勿用 pgrep 判完成）

## 5. 真卡验证（PASS）

离线真卡机（2× Mars X201，HPCC SDK 3.10.2.6）：
- 环境：torch 2.13.0+mars + 源码构建 triton `3.6.0+mars3.10.2.6` + htcc JIT
- 用例：vector-add（1M 元素）、sum-reduction（loop+mask）
- 结果：`max|diff|=0.0` / `rel 1.33e-06` → **PASS**
- `import triton` / `from triton._C.libtriton import mars` / HpccDriver 激活 / target `backend=hpcc arch=80 warp_size=64` 全部正常
- GPU 纪律：运行前 `ht-smi` 确认目标卡 `Available` 且 `no process found`

## 6. 关键迁移决策（坑记录）

- **GIL**：`translate_llvmir_to_hcfatbin` 严禁在 GIL 释放状态下构造 `py::bytes`（上游此处有 segfault 缺陷；已修——GIL 释放仅包住 `system()` 调用）
- **htcc 不认 `--keep`**（旧厂商编译器遗留），已移除
- **intrinsic 命名**：`llvm.htc.*`（40 种，与 SDK 二进制字符串 1:1 核对）
- **mathlib 位码**：`ext_hpcc_mathlib.bc` 必须为 HPCC 版位码（符号 `hc_math_func_*` / `__hckl_*`），上一代版位码符号无法链接
- **compiler.py 运行时增量**（对齐已验证形态）：capability 87→89 remap、86/89→`--offload-arch=htcore1500/1600`、capability>80 去 aggressive-4g-addr-opt、`extra_options` 透传
- **shim 语义**：`convertFp32ToBf16` 忽略 rounding 入参（恒 RNE）；bf16 重负载 kernel 如需硬件 cvt，可改用 `llvm.htc.cvt.f32tobf16`
- **`@triton.jit` 内核必须定义在真实 .py 文件**（inspect.getsourcelines 限制，stdin/heredoc 不行）

## 7. 清理约定（红线）

推送到 git 的一切内容**不得出现厂商源栈标识**；本仓库适配层统一 **hpcc / mars / ht** 口径（已全仓核验零命中）。具体禁用词清单、运维细节（离线机地址/凭据/SDK 内部路径）只保留在本地迁移约定与 `mars-hpcc-*` 技能中，**不入本仓库**。

## 8. 相关

- 上游：triton-lang/triton v3.6.0（LICENSE 保留于仓库根）
- 迁移工作流与命名约定：见本地 `MARS_MIGRATION_PLAYBOOK.md` / `mars-hpcc-*` 技能