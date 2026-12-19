# triton-mars

## 概述

**Triton** 是开源 GPU 编程语言与编译器：以 Python DSL 编写 GPU kernel，经编译器 lowering 为设备二进制。本仓是 Triton 的 **Mars HTHPCC（hpcc）源码移植版**：上游 Triton 源码 + 第一方 `mars` codegen 后端（`third_party/mars/`），完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[triton-lang/triton](https://github.com/triton-lang/triton)（MIT）。
> **Mars 版本**：`triton3.9.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 第一方 `mars` codegen 后端：Triton 程序经 HPCC 方言 lowering、`htcc` 编译为 Mars GPU 可执行二进制；
- 真卡验证覆盖 fp16/bf16/fp32 的 elementwise、行归约（`tl.sum`）、`tl.dot` matmul（含 MMA 与 perm 布局路径）、softmax、atomic add、多 num_warps matmul；
- 当前线使用 Triton 自 pin 的 LLVM，HPCC 方言 TableGen 定义自包含（无需补丁版 MLIR）；
- SDK 工具（`htcc` / `mlir-translate` / `mlir-opt`）以子进程文本交接使用，无 ABI 混杂；
- 支撑 sglang-mars 栈的广度功能套件（真卡通过）。

**不支持 / 已知限制**：
- fp8 等量化 dtype 的 dot 路径未在 mars 后端专项验证（未实测；本包是编译器，量化 kernel 取决于用户 Triton 程序与后端 lowering 支持）；
- pyhtshmem 绑定构建需 CUDA 工具链（环境 blocker，核心编译路径不受影响）；
- hctle/TLE 可选特性未移植（条件导入守卫，基础路径不依赖）；
- `triton_dist` Python 层仅改名对齐，未逐文件对齐最新内部态。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 3.9.0 | 当前线：Triton 自 pin LLVM、HPCC 方言自包含；mars 后端全源码 |
| `3.6` | 3.6.0 | 历史版本线：`LLVM_SYSPATH` 指向另行提供的 LLVM/MLIR 开发包 |

## 编译

前置条件：HPCC SDK（`htcc` 等以子进程方式调用）+ LLVM/MLIR 开发包 + CMake/Ninja（当前线用 Triton 自 pin LLVM；`3.6` 线需另行提供开发包）。

```bash
cmake -B build -DLLVM_SYSPATH=<LLVM/MLIR 开发包路径> \
  -DTRITON_CODEGEN_BACKENDS="nvidia;amd;mars" -DTRITON_BUILD_UT=OFF
ninja -C build
```

完整构建环境、依赖与实机注意事项（含产物安装路径、长构建建议、编译坑）见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
pytest python/test/unit -s --tb=short   # GPU 功能用例（需 Mars GPU）
```

测试条件：Mars GPU 真卡。kernel 功能对拍全部通过：vector-add、归约、matmul（fp16/fp32、ieee/tf32、opt-MMA perm）、softmax、atomic 路径与参考实现在精度内一致（逐项实测数据见 [AGENTS.md](AGENTS.md)）；lit 编译器用例可本地运行。

## 运行

- 使用形态：以 Triton Python DSL 编写 kernel，JIT 经 mars 后端编译为 Mars GPU 可执行代码（`libtriton.so` 随包分发，安装路径见 AGENTS.md）。
- 已验证 kernel 形态：vector-add、`tl.sum` 归约、`tl.dot` matmul（fp16/bf16/fp32，含 MMA 与 perm 布局）、softmax、atomic add（逐项数据见 AGENTS.md）。
- 算子性能：未开展专项基准（如实标注）。

## Release 情况

各版本以 tag 发布（源码发布，不附预编译 wheel）；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
