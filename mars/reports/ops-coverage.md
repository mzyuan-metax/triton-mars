# 算子/内核覆盖清单（ops-coverage）— triton-mars

> 五类覆盖之**算子/内核**类（triton kernel 编译执行面）。状态四态：支持 ✅ /
> 不支持 ❌（原因具体）/ 初判不支持 ⏳（不计分母）/ 转支持 ⬆️。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）。

## 分母口径（头部声明）

分母 = 一键 runner 门禁实证内核（vector-add / sum-reduction，fa-venv 3.6.0+mars
wheel 真机）+ 既有真机实证内核（AGENTS 验证状态表：3.9 线 vector-add /
sum-reduction / matmul fp16 / matmul fp32 ieee+tf32 / opt-MMA perm；3.6 线
vector-add / sum-reduction + sglang 广度套件 16/16）。fp8/int8 dot 路径未专项
实测 → 列 ⏳ 不计分母（AGENTS 已知限制如实标注）。

## 覆盖率结论（2026-12-25 真机 runner 复跑 + 既有实证）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 6 | — |
| 不支持 ❌ | 0 | — |
| 初判不支持 ⏳ | 1 | — |
| **覆盖率 = 6/(6+0)** | — | **100%**（实证面；⏳ 不计分母） |

## 支持（✅，6 项）

| 内核 | 验证方式 |
|---|---|
| vector-add（1M 元素） | runner 真机 max\|diff\|=0.0（2026-12-25 复跑）+ 既有双线实证 |
| sum-reduction（两级 loop+mask） | runner 真机 rel 8.8e-08 < 1e-5（2026-12-25 复跑）+ 既有双线实证 |
| matmul fp16→fp32 | 既有真机实证 rel 5.3e-07（3.9 线 = 3.6 基线） |
| matmul fp32（ieee / tf32） | 既有真机实证 rel 1.06e-06 / 7.1e-04 |
| matmul opt-MMA perm 路径 | 既有真机实证 rel 2.1e-07 |
| f32 内联汇编三模式（mul/div/rsqrt） | 既有真机实证 bit-exact（maxdiff=0.0，_rewrite_f32_inline_asm 修复） |

## 初判不支持（⏳，待深挖，不计分母）

| 项 | 初判依据 | 调研方向 |
|---|---|---|
| fp8/int8 dot 路径 | mars 后端未专项实测（AGENTS 已知限制） | 用户 kernel 实证 + 后端 lowering 支持核查 |

## 不支持（❌，0 项）/ 转支持（⬆️）

无（f32 内联汇编约束缺口已由适配层修复转支持，见上表末行；SDK 侧原生支持仍开放）。
