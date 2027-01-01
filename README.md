# triton-mars

[中文版](README_CN.md)

## 1. Overview

1. Triton is an open-source GPU programming language and compiler: GPU kernels
   are written in a Python DSL and lowered by the compiler to device binaries.
2. This repository is the **Mars HTHPCC (hpcc) source port** of Triton:
   upstream Triton source plus a first-party `mars` codegen backend
   (`third_party/mars/`), adapted to the hpcc toolchain (`htcc` compiler +
   `cu-bridge` CUDA compatibility layer), with compilation and functional
   verification completed on real Mars GPU hardware.

> Upstream source: [triton-lang/triton](https://github.com/triton-lang/triton) (MIT).
> Version line and release identifiers (incl. SDK version) live in
> [AGENTS.md](AGENTS.md) and tags.

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 3.9.0 line | Full-source mars backend; self-pinned LLVM (b010a18d); f32 inline-asm mathlib rewrite |
| `3.6` (legacy tag line) | 3.6.0 line | LLVM_SYSPATH mars_llvm dev package; sglang breadth suite 16/16 |

## 2. Features

**Supported**:
- First-party `mars` codegen backend: ttir→ttgir→MLIR→LLVM IR→`htcc`→hcfatbin
  compilation chain; `hc_runtime` driver for kernel launch
- `3.6` line: HPCC language extensions (`hctle`, optional/guarded) and
  pyhtshmem bindings (not on the `main` line)
- f32 inline-asm compatibility: known PTX f32 patterns rewritten to SDK mathlib
  calls (`hc_math_func_*`) before llir linking (bit-exact vs torch)
- Full-source build: the Triton core and the mars backend C++
  (`third_party/mars/`) build from source into `libtriton.so` against the
  LLVM/MLIR dev package; no precompiled-core dependency

**Not supported / known limitations** (AGENTS.md):
- pyhtshmem binding build needs a CUDA toolchain (environment blocker; core
  compile path unaffected)
- fp8/int8 dot paths not specifically verified on the mars backend (documented
  as untested)
- `triton_dist` Python layer renamed/aligned but not file-by-file synced

## 3. Functionality

Core capabilities:

1. Triton kernel compilation for Mars GPUs (JIT via htcc)
2. Runtime launch via hc_runtime
3. mathlib extern linking

**Test coverage** (real-machine verified; four-state list in
[mars/reports/](mars/reports/), reproducible via
[mars/tests/run_all.sh](mars/tests/run_all.sh)):

- Operators/kernels (gate-probed surface): vector-add **max|diff|=0.0** and
  sum-reduction **rel < 1e-5** re-run 2026-12-25; plus prior real-machine
  evidence: matmul fp16/fp32/perm-MMA and f32 inline-asm trio (bit-exact) →
  **6/6 = 100%** of the verified surface; fp8/int8 dot ⏳ (excluded from
  denominator).

## 4. Prompt

```text
Port Triton to Mars HTHPCC.
Build: cmake -B build -DLLVM_SYSPATH=<llvm-dev> -DTRITON_CODEGEN_BACKENDS="nvidia;amd;mars"
Verify: bash mars/tests/run_all.sh  (kernel gate: vector-add / sum-reduction)
```

Full prompt and constraints: [AGENTS.md](AGENTS.md).

## 5. Build

```bash
cmake -B build -DLLVM_SYSPATH=<llvm-dev-pkg> -DTRITON_CODEGEN_BACKENDS="nvidia;amd;mars" \
  -DTRITON_BUILD_UT=OFF -DTRITON_CACHE_PATH=<cache>
ninja -C build
```

Details (offline long-build discipline, htcc pitfalls): [AGENTS.md](AGENTS.md).

## 6. Verify

```bash
bash mars/tests/run_all.sh
```

Kernels are materialized to real .py files first (triton introspects source
via `inspect`; stdin-defined @jit kernels fail).

## 7. Run (Demo)

```python
import torch, triton, triton.language as tl   # kernel in a .py file
@triton.jit
def add_k(x, y, o, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o + offs, tl.load(x + offs, mask=m) + tl.load(y + offs, mask=m), mask=m)
```

## 8. Requirements

- Hardware: Mars GPU (real-card verification host)
- Software floor: HTHPCC SDK ≥ 3.10.2.6 (htcc + hc_runtime + hpcc_kernellib.bc);
  Python 3.12; Mars torch 2.13 line
- Key dependencies:

| Dependency | Version | Notes |
|---|---|---|
| LLVM/MLIR dev package | 3.6 line: mars_llvm; 3.9 line: self-pinned b010a18d | via LLVM_SYSPATH |
| Mars torch | 2.13 line | runtime (JIT + kernel verification) |

Dependency file: [AGENTS.md](AGENTS.md) (build environment section).

## 9. Release

- Released per tag (source releases, no prebuilt wheel assets); see the
  [Releases](../../releases) page.
- License: MIT (upstream Triton).

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
