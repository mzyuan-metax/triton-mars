import torch
import triton.pyhpcc.hpcc as hpcc

src_tensor = torch.randint(100, (3, 4), device="cuda")
stream = torch.cuda.current_stream().cuda_stream
print("src", src_tensor)
(err, ) = hpcc.hcStreamWriteValue32(stream, src_tensor.data_ptr(), 1,
                                    hpcc.hcStreamWriteValue_flags.HC_STREAM_WRITE_VALUE_DEFAULT)

if isinstance(err, hpcc.hcError_t):
    if err != hpcc.hcError_t.hcSuccess:
        raise RuntimeError(f"HPCC Error: {err}: {hpcc.hcGetErrorName(err)}")
print("final src: ", src_tensor)
