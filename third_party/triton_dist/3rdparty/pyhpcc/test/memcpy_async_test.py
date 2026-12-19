import torch
import triton.pyhpcc.hpcc as hpcc

src_tensor = torch.randn(100, device="cuda", dtype=torch.float)
dst_tensor = torch.randn(100, device="cuda", dtype=torch.float)
size = 100 * 4
stream = torch.cuda.current_stream().cuda_stream
src_ptr = src_tensor
print("origin dst: ", dst_tensor)
print("src", src_tensor)
(err, ) = hpcc.hcMemcpyAsync(dst_tensor.data_ptr(), src_tensor.data_ptr(), size, hpcc.hcMemcpyKind.hcMemcpyDefault,
                             stream)
print(err)

if isinstance(err, hpcc.hcError_t):
    if err != hpcc.hcError_t.hcSuccess:
        raise RuntimeError(f"hpcc Error: {err}: {hpcc.hcGetErrorString(err)}")
else:
    raise RuntimeError(f"Unknown error type: {err}")

print("final dst: ", dst_tensor)
