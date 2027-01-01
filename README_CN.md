# triton-mars

[English](README.md)

## 1. 概述

1. Triton 是开源 GPU 编程语言与编译器：GPU kernel 以 Python DSL 编写，经编译器
   lowering 为设备二进制。
2. 本仓库是 Triton 的 **Mars HTHPCC（hpcc）源码移植版**：上游 Triton 源码 +
   第一方 `mars` codegen 后端（`third_party/mars/`），适配到 hpcc 工具链
   （`htcc` 编译器 + `cu-bridge` CUDA 兼容层），并已在真实 Mars GPU 上完成
   编译与功能验证。

> 上游源：[triton-lang/triton](https://github.com/triton-lang/triton)（MIT）。
> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags。

### 版本

| 分支 | 版本 | 要点 |
|---|---|---|
| `main` | 3.9.0 线 | 全源码 mars 后端；自 pin LLVM（b010a18d）；f32 内联汇编 mathlib 重写 |
| `3.6`（历史 tag 线） | 3.6.0 线 | LLVM_SYSPATH 指向 mars_llvm 开发包；sglang 广度套件 16/16 |

## 2. 特性

**支持**：
- 第一方 `mars` codegen 后端：ttir→ttgir→MLIR→LLVM IR→`htcc`→hcfatbin
  编译链；`hc_runtime` 驱动负责 kernel 启动
- `3.6` 线：HPCC 语言扩展（`hctle`，可选/带守卫）与 pyhtshmem 绑定
  （`main` 线不含）
- f32 内联汇编兼容：已知 PTX f32 模式在 llir 链接前重写为 SDK 数学库调用
  （`hc_math_func_*`）（与 torch 逐位一致）
- 全源码构建：Triton 核心与 mars 后端 C++（`third_party/mars/`）针对
  LLVM/MLIR 开发包从源码编出 `libtriton.so`；无预编译核心依赖

**不支持 / 已知限制**（见 AGENTS.md）：
- pyhtshmem 绑定构建需 CUDA 工具链（环境 blocker；核心编译路径不受影响）
- fp8/int8 dot 路径未在 mars 后端专项验证（如实标注为未实测）
- `triton_dist` Python 层已改名对齐，但未逐文件同步

## 3. 功能

核心能力：

1. 面向 Mars GPU 的 Triton kernel 编译（经 htcc JIT）
2. 经 hc_runtime 的运行时启动
3. mathlib extern 链接

**测试覆盖**（真机验证；四态清单见 [mars/reports/](mars/reports/)，可用
[mars/tests/run_all.sh](mars/tests/run_all.sh) 复现）：

- 算子/kernel（门禁探测面）：vector-add **max|diff|=0.0** 与 sum-reduction
  **rel < 1e-5** 于 2026-12-25 复跑；另有既往真机实证：matmul
  fp16/fp32/perm-MMA 与 f32 内联汇编三模式（逐位一致）→ 验证面
  **6/6 = 100%**；fp8/int8 dot ⏳（不计入分母）。

## 4. 提示词

```text
Port Triton to Mars HTHPCC.
Build: cmake -B build -DLLVM_SYSPATH=<llvm-dev> -DTRITON_CODEGEN_BACKENDS="nvidia;amd;mars"
Verify: bash mars/tests/run_all.sh  (kernel gate: vector-add / sum-reduction)
```

完整提示词与约束：[AGENTS.md](AGENTS.md)。

## 5. 编译

```bash
cmake -B build -DLLVM_SYSPATH=<llvm-dev-pkg> -DTRITON_CODEGEN_BACKENDS="nvidia;amd;mars" \
  -DTRITON_BUILD_UT=OFF -DTRITON_CACHE_PATH=<cache>
ninja -C build
```

细节（离线长构建纪律、htcc 踩坑）：[AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
bash mars/tests/run_all.sh
```

kernel 须先落盘为真实 .py 文件（triton 经 `inspect` 内省源码；stdin 定义的
@jit kernel 会失败）。

## 7. 运行（Demo）

```python
import torch, triton, triton.language as tl   # kernel 须落盘 .py 文件
@triton.jit
def add_k(x, y, o, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o + offs, tl.load(x + offs, mask=m) + tl.load(y + offs, mask=m), mask=m)
```

## 8. Requirements

- 硬件：Mars GPU（真卡验证机）
- 软件门槛：HTHPCC SDK ≥ 3.10.2.6（htcc + hc_runtime + hpcc_kernellib.bc）；
  Python 3.12；Mars torch 2.13 线
- 关键依赖：

| 依赖 | 版本 | 说明 |
|---|---|---|
| LLVM/MLIR 开发包 | 3.6 线：mars_llvm；3.9 线：自 pin b010a18d | 经 LLVM_SYSPATH 提供 |
| Mars torch | 2.13 线 | 运行时（JIT + kernel 验证） |

依赖文件：[AGENTS.md](AGENTS.md)（构建环境节）。

## 9. Release 情况

- 按 tag 发布（源码发布，不附预编译 wheel 附件）；见
  [Releases](../../releases) 页。
- 许可：MIT（上游 Triton）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
