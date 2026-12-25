# PERF — triton-mars 性能台账（2026-12-25 优化轮 #3）

> 方法：`mars/benchmarks/mars_perf.py`（冷编译时延 = 新鲜 TRITON_CACHE_DIR 首调用；
> 稳态 = torch.cuda.Event 10 warmup + 50 timed 中位）。真机：Mars GPU（GPU1 pin，
> fa-venv，triton 3.6.0+mars3.10.2.6，htcc JIT 链）。
> roofline 参照：bf16/fp16 matmul 峰值 240 TFLOPS（台账基线）。

## 内核基线（2026-12-25 复跑）

| kernel | 冷编译 s | 稳态 ms | TFLOPS |
|---|---|---|---|
| vector-add 1M fp32 | 1.18 | 0.0317 | - |
| sum-reduction 1M fp32 | 0.29 | 0.0210 | - |
| matmul 4096³ fp16（triton 朴素 BM64/BN64/BK32） | 0.45 | 4.9914 | 27.5 |
| matmul 4096³ fp16（torch/hcBLASLt） | - | 0.6986 | 196.7 |

## 优化结论与定位定界

1. **JIT 编译时延**：冷编译 0.29–1.18 s/kernel（htcc 链）；热缓存复用后稳态即
   kernel 时延——生产路径应预热或持久化缓存（TRITON_CACHE_DIR 持久化）。
2. **triton 定位 = 融合/元素级内核**，非原始 GEMM：朴素 triton dot 27.5 TFLOPS vs
   torch/hcBLASLt 196.7 TFLOPS（82% @ peak 240）——7x 差距为未调优 tile 的朴素实现；
   triton 价值在融合 kernel（省中间张量往返）与 DSL 迭代速度，raw gemm 走 hcBLASLt。
3. **elementwise/归约稳态时延**与 roofline 带宽口径一致量级（vector-add 1M fp32
   12MB 流量（读 8 + 写 4）/ 0.0317 ms ≈ 379 GB/s 量级）——kernel 启动开销主导小 shape。
4. 调优方向（待移植项）：matmul tile autotune（BM/BN/BK + num_warps/stages 扫描）
   与融合 kernel 模板库；SDK 侧 dense FA 效率提升（57%→~90%）为上游依赖。

## 复现命令

```bash
CUDA_VISIBLE_DEVICES=1 TRITON_CACHE_DIR=/tmp/triton-perf-cache-$$ \
  python mars/benchmarks/mars_perf.py
```
