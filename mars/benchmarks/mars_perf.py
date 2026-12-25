#!/usr/bin/env python3
"""triton-mars perf baseline (compiler-repo ledger surface).

Measures, on the real card (GPU pinned):
  1. cold JIT compile latency per kernel (fresh TRITON_CACHE_DIR)
  2. steady-state GPU kernel time (torch.cuda.Event, warmup + timed iters)
  3. matmul fp16 TFLOPS via triton kernel vs torch matmul (roofline sanity)

Usage (real machine):
  CUDA_VISIBLE_DEVICES=1 TRITON_CACHE_DIR=/tmp/triton-perf-cache-$$ \
    python mars/benchmarks/mars_perf.py
"""
import os
import statistics
import time

import torch
import triton
import triton.language as tl

WARMUP, ITERS = 10, 50


@triton.jit
def _vadd(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


@triton.jit
def _sum(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.store(o_ptr + pid, tl.sum(x, axis=0))


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


def time_gpu(fn, warmup=WARMUP, iters=ITERS):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    n = 1 << 20
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    part = torch.empty(n // 1024, device="cuda", dtype=torch.float32)

    # cold compile latency (fresh cache dir assumed by caller)
    t0 = time.perf_counter()
    _vadd[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    t_vadd_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    _sum[(triton.cdiv(n, 1024),)](x, part, n, BLOCK=1024)
    torch.cuda.synchronize()
    t_sum_compile = time.perf_counter() - t0

    M = N = K = 4096
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    c = torch.empty(M, N, device="cuda", dtype=torch.float16)
    t0 = time.perf_counter()
    _mm[(M // 64, N // 64)](a, b, c, M, N, K, BM=64, BN=64, BK=32)
    torch.cuda.synchronize()
    t_mm_compile = time.perf_counter() - t0

    t_vadd = time_gpu(lambda: _vadd[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024))
    t_sum = time_gpu(lambda: _sum[(triton.cdiv(n, 1024),)](x, part, n, BLOCK=1024))
    t_mm = time_gpu(lambda: _mm[(M // 64, N // 64)](a, b, c, M, N, K, BM=64, BN=64, BK=32))
    t_torch_mm = time_gpu(lambda: a @ b)

    tflops_triton = 2 * M * N * K / (t_mm / 1e3) / 1e12
    tflops_torch = 2 * M * N * K / (t_torch_mm / 1e3) / 1e12

    print("| kernel | cold compile s | steady ms | TFLOPS |")
    print("|---|---|---|---|")
    print(f"| vector-add 1M fp32 | {t_vadd_compile:.2f} | {t_vadd:.4f} | - |")
    print(f"| sum-reduction 1M fp32 | {t_sum_compile:.2f} | {t_sum:.4f} | - |")
    print(f"| matmul 4096^3 fp16 (triton BM64/BN64/BK32) | {t_mm_compile:.2f} | {t_mm:.4f} | {tflops_triton:.1f} |")
    print(f"| matmul 4096^3 fp16 (torch) | - | {t_torch_mm:.4f} | {tflops_torch:.1f} |")
    print("PERF_MICRO_OK")


if __name__ == "__main__":
    main()
