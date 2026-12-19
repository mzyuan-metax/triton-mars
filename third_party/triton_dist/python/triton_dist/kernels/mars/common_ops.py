import torch
import triton.language as tl
from triton_dist.utils import (
    HPCC_CHECK, )
import triton.pyhpcc.hpcc as hpcc


@tl.core.extern
def thread_id(axis: tl.constexpr, _semantic=None):
    return tl.inline_intrinsic_elementwise(
        intrinsic=f"llvm.htc.thread.id.{axis.value}",
        args=[],
        dtype=tl.int32,
        is_pure=True,
        _semantic=_semantic,
    )


def _wait_eq_hpcc(ptr: int, signal: int, stream: torch.cuda.Stream, require_i64=False):
    if not require_i64:
        (err, ) = hpcc.hcStreamWaitValue32(
            stream.cuda_stream,
            ptr,
            signal,
            hpcc.hcStreamWaitValue_flags.HC_STREAM_WAIT_VALUE_EQ,
        )
    else:
        (err, ) = hpcc.hcStreamWaitValue64(
            stream.cuda_stream,
            ptr,
            signal,
            hpcc.hcStreamWaitValue_flags.HC_STREAM_WAIT_VALUE_EQ,
        )
    HPCC_CHECK(err)


def _set_signal_hpcc(ptr: int, signal: int, stream: torch.cuda.Stream, require_i64=False):
    if not require_i64:
        (err, ) = hpcc.hcStreamWriteValue32(
            stream.cuda_stream,
            ptr,
            signal,
            hpcc.hcStreamWriteValue_flags.HC_STREAM_WRITE_VALUE_DEFAULT,
        )
    else:
        (err, ) = hpcc.hcStreamWriteValue64(
            stream.cuda_stream,
            ptr,
            signal,
            hpcc.hcStreamWriteValue_flags.HC_STREAM_WRITE_VALUE_DEFAULT,
        )
    HPCC_CHECK(err)
