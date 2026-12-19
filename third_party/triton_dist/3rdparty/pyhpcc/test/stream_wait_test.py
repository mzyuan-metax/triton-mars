import torch
import triton.pyhpcc.hpcc as hpcc

src_tensor = torch.randint(100, (3, 4), device="cuda")
stream = torch.cuda.current_stream().cuda_stream
src_tensor[0] = 1
print("src", src_tensor)
hpcc.hcStreamWaitValue32(stream, src_tensor.data_ptr(), 1, hpcc.hcStreamWaitValue_flags.HC_STREAM_WAIT_VALUE_EQ)

print("final src: ", src_tensor)
