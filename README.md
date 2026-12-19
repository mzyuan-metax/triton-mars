# triton-mars

## 概述

**Triton**（开源 GPU 编程语言与编译器）的 **Mars HTHPCC（hpcc）源码移植版**：
保持 Triton 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，
并已在真实 Mars GPU 上完成编译与功能验证。本分支为对应版本线存档。

> 上游源：[triton-lang/triton](https://github.com/triton-lang/triton)（MIT）。
> **Mars 版本**：`triton3.6.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- Triton 核心 + `mars` codegen 后端（`third_party/mars/`）
- 完整编译链：TTIR / TTGIR → MLIR passes → LLVM IR → `htcc` → hcfatbin 设备包 → `hc_runtime` 启动
- Triton JIT：运行时经 `htcc` 编译 kernel
- Triton Distributed（`third_party/triton_dist/`，hpcc 口径）
- 已验证算子路径：elementwise、归约、`tl.dot` matmul、softmax、atomic add（fp16 / bf16 / fp32）

**不支持 / 已知限制**：
- 依赖另行提供的 LLVM/MLIR 开发包（`LLVM_SYSPATH`），本仓不附带
- `@triton.jit` kernel 必须定义在真实 .py 文件中（不支持 stdin / heredoc）
- 长构建 detach、GPU 空闲纪律等实机注意事项见 [AGENTS.md](AGENTS.md)

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 3.9.0 | 当前版本线；见主分支 README 与 AGENTS.md |
| `3.6` | 3.6.0 | 版本线存档：`mars` 后端全源码构建；JIT 经 `htcc` |

## 编译

前置条件：Mars HTHPCC SDK（`htcc` 编译器 + `hc_runtime` 运行时库）与另行提供的
LLVM/MLIR 开发包；Python / cmake / ninja。完整环境变量见 [AGENTS.md](AGENTS.md)。

```bash
export LLVM_SYSPATH=<LLVM/MLIR开发包路径>
export TRITON_OFFLINE_BUILD=1
pip install . --no-build-isolation
```

后端选择由 `TRITON_CODEGEN_BACKENDS` 控制（默认 `nvidia;amd;mars`）。
完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

Mars GPU 真卡验证通过：vector-add 与 sum-reduction kernel 与参考实现一致
（JIT 走 `htcc`），导入与驱动 / target 探测正常。逐项测试数据与方法见 [AGENTS.md](AGENTS.md)。

## 运行

```python
import torch, triton, triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)
```

- 运行时需 `HPCC_PATH` 指向 SDK（`htcc` / `hc_runtime` 由此定位）；kernel 必须定义在真实 .py 文件
- 真卡冒烟步骤（GPU 空闲确认、示例用例）见 [AGENTS.md](AGENTS.md)

## Release 情况

该版本线以 tag 发布（源码发布，不附预编译 wheel）；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
