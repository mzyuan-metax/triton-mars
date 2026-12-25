#!/usr/bin/env bash
# triton-mars functional test runner (one-click, real-card kernel gate).
#
# Usage:
#   bash mars/tests/run_all.sh                  # kernel smoke gate (GPU1 + flock)
#   TRITON_PYTHON=/path/to/python bash mars/tests/run_all.sh
#
# Steps (SUMLINE per step; exit 0 = all pass):
#   1 env      probe: triton import + version carrier + mars backend module +
#              GPUTarget("hpcc", 80, 64) surface
#   2 vectoradd JIT kernel (1M elements) vs torch: max|diff| == 0.0
#   3 sumred   JIT kernel (two-stage loop + mask) vs torch: rel err < 1e-5
#
# Note: @triton.jit kernels must live in a real .py file (triton introspects
# source via inspect) — kernels are materialized to /tmp and executed by file.
#
# GPU discipline: GPU1 default; flock on $TRITON_TEST_LOCK.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LOCK="${TRITON_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${TRITON_TEST_LOCKED:-}" ] && [ -e "$(dirname "$LOCK")" ] && command -v flock >/dev/null 2>&1; then
    export TRITON_TEST_LOCKED=1
    exec flock -w "${TRITON_TEST_LOCK_TIMEOUT:-3600}" "$LOCK" bash "$0" "$@"
fi
PY="${TRITON_PYTHON:-$HOME/fa-venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${TRITON_TEST_GPU:-1}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-3}"
REPORT="${TRITON_REPORT:-/tmp/triton-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.log}"
declare -a RESULTS=(); RC_ALL=0
run_step() {
    local name="$1"; shift
    echo; echo "===== $name ====="
    timeout "${TRITON_STEP_TIMEOUT:-900}" "$@" 2>&1 | tee -a "$REPORT" | tail -6
    local rc=${PIPESTATUS[0]}
    echo "SUMLINE $name rc=$rc" | tee -a "$REPORT"
    RESULTS+=("$name:$rc"); [ "$rc" -ne 0 ] && RC_ALL=1
}
echo "=== triton-mars functional test runner (report: $REPORT) ==="

run_step env "$PY" - <<'EOF'
import triton, torch
print("triton:", triton.__version__, "| torch:", torch.__version__)
from triton._C.libtriton import mars  # mars backend module present
from triton.backends.compiler import GPUTarget
tgt = GPUTarget("hpcc", 80, 64)
print("target:", tgt)
assert tgt.backend == "hpcc" and tgt.warp_size == 64
print("HpccDriver probe OK")
EOF

cat > /tmp/triton-vecadd-$$.py <<'PYEOF'
import torch, triton, triton.language as tl

@triton.jit
def _add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, x + y, mask=m)

n = 1 << 20
x = torch.randn(n, device="cuda", dtype=torch.float32)
y = torch.randn(n, device="cuda", dtype=torch.float32)
o = torch.empty_like(x)
_add[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
torch.cuda.synchronize()
d = (o - (x + y)).abs().max().item()
print("vector-add 1M max|diff| =", d)
assert d == 0.0, d
print("VECTORADD OK")
PYEOF
run_step vectoradd "$PY" /tmp/triton-vecadd-$$.py

cat > /tmp/triton-sumred-$$.py <<'PYEOF'
import torch, triton, triton.language as tl

@triton.jit
def _sum(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.store(o_ptr + pid, tl.sum(x, axis=0))

@triton.jit
def _reduce(p_ptr, o_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < nb
    v = tl.load(p_ptr + offs, mask=m, other=0.0)
    tl.store(o_ptr, tl.sum(v, axis=0))

n = 1 << 20
x = torch.randn(n, device="cuda", dtype=torch.float32)
nb = triton.cdiv(n, 1024)
part = torch.empty(nb, device="cuda", dtype=torch.float32)
_sum[(nb,)](x, part, n, BLOCK=1024)
out = torch.empty(1, device="cuda", dtype=torch.float32)
_reduce[(1,)](part, out, nb, BLOCK=triton.next_power_of_2(nb))
torch.cuda.synchronize()
ref = x.sum().item()
got = out.item()
rel = abs(got - ref) / abs(ref)
print(f"sum-reduction rel = {rel:.3e} (got {got} ref {ref})")
assert rel < 1e-5, rel
print("SUMRED OK")
PYEOF
run_step sumred "$PY" /tmp/triton-sumred-$$.py

rm -f /tmp/triton-vecadd-$$.py /tmp/triton-sumred-$$.py

echo; echo "===== summary ====="
printf '%s\n' "${RESULTS[@]}" | tee -a "$REPORT"
if [ "$RC_ALL" -eq 0 ]; then echo "RESULT: ALL PASS"; exit 0; else echo "RESULT: FAILURES PRESENT"; exit 1; fi
