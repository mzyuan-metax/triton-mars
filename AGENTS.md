# AGENTS.md — triton-mars

> 面向 AI agent 与开发者：本仓库是什么、如何适配/构建、预编译核心组件的出处，以及真卡验证结果。
> 本仓库内容零厂商源栈标识，统一 **hpcc / mars / ht** 口径。

## 1. 仓库概述

- **项目**：triton-mars = [Triton](https://github.com/triton-lang/triton) **v3.6.0** + **`mars` 后端适配**，面向 **Mars HTHPCC（hpcc）** GPU（`htcore1000` / `htcore1500`）。
- **基线**：官方 triton v3.6.0 源码（上游 credit 见 README / LICENSE）。
- **适配层**（本仓库叠加在官方 triton 之上）：
  - `python/triton/backends/mars/` —— mars 后端：`compiler.py`（编译流水线）、`driver.py` + `driver.c`（运行时驱动，对接 `hc_runtime`）、`logger.py`
  - `python/triton/language/extra/hpcc/` —— HPCC 语言扩展 `hctle`（core / types / semantic / gpu）
  - `python/triton/pyhtshmem/` —— 共享内存扩展（Python 侧）
- **编译链**：mars 后端 `compiler.py` 走 triton MLIR 流水线（ttir→ttgir→mlir→llir），最终 `make_hcfatbin` 调 **`htcc`**（`$HPCC_PATH/htgpu_llvm/bin/htcc`）把 LLVM IR 编成 **hcfatbin**（对标 NVIDIA cubin）；`driver.c` 经 **`hc_runtime`**（`hcError_t`/`hcSuccess`）在 Mars GPU 上启动 kernel。

## 2. 预编译核心组件（重要 — 出处与分发）

以下组件是**预编译产物**，**不在本源码仓库内**（体积超 git 单文件 100MB 上限，且 htcore lowering 的 C++ 源码未公开）。它们由 HPCC/mars SDK 工具链构建，**通过 GitHub Release 分发**：

| 组件 | 大小 | 作用 |
|---|---|---|
| `triton/_C/libtriton.so` | ~997MB | triton 编译核心（含 **htcore MLIR lowering**）|
| `triton/backends/mars/bin/mlir-opt` | ~287MB | mars 后端 MLIR 优化器 |
| `triton/pyhpcc/hpcc.*.so` | ~2MB | HPCC Python 扩展 |
| `triton/pyhtshmem/_pyhtshmem.*.so` | ~1.6MB | 共享内存扩展二进制 |
| `triton/backends/mars/lib/ext_hpcc_mathlib.bc` | <1MB | HPCC mathlib LLVM bitcode |

> **关键约束**：`libtriton.so` 里的 **htcore lowering（ttgir→htcore LLVM IR）是预编译核心、无公开源码** → 本仓库**无法仅凭源码重编出可用的 mars triton**；可用产物以 Release 中的预编译核心 + 本仓库适配源码组合交付。官方 triton 源码 + 本仓库 mars 后端源码 = 完整的**后端适配层**；编译核心来自 HPCC/mars SDK 构建。

## 3. 构建 / 使用

仓库内是 triton 源码 + mars 后端适配层。构建完整可用 triton 需结合 Release 的预编译核心（`libtriton.so` / `mlir-opt` 等）——见 Release 说明与 `README.md` 的"预编译核心"一节。

运行环境依赖（离线真卡机）：
```bash
export HPCC_PATH=/opt/hpcc                       # mars 后端据此定位 htcc
export PATH=/opt/hpcc/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:/opt/hpcc/ompi/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3          # 防无 GPU 时架构探测挂起
```

## 4. 真卡验证（已 PASS）

在离线真卡机（2× Mars X201，HPCC SDK 3.10.2.6）上验证：
- 环境：`torch 2.13.0+mars` + triton（mars 后端）+ htcc JIT 编译。
- 用例：triton **向量加** kernel（`@triton.jit`，BLOCK=1024，1M 元素）。
- 结果：JIT 编译（走 htcc）→ Mars X201 执行，`max|diff| = 0.0` → **PASS**。
- GPU 纪律：运行前 `ht-smi` 确认目标卡 `Available` 且 `no process found`。

## 5. 清理约定（红线）

推送到 git 的一切内容**不得出现厂商源栈标识**；本仓库适配层统一 **hpcc / mars / ht** 口径（已核验 mars 后端源码零命中厂商标识）。具体禁用词清单、运维细节（离线机地址/凭据/SDK 内部路径）只保留在本地迁移约定与 `mars-hpcc-*` 技能中，**不入本仓库**。

## 6. 相关

- 上游：triton-lang/triton v3.6.0（LICENSE 保留于仓库根）。
- 迁移工作流与命名约定：见本地 `MARS_MIGRATION_PLAYBOOK.md` / `mars-hpcc-*` 技能。