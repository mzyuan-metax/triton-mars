from triton.language import core
import triton.language as tl
from triton_dist.language.core import extern_call
import sys

pi_u64_t = tl.core.pointer_type(tl.core.dtype("uint64"))

HTSHMEM_CMP_EQ = 0
HTSHMEM_CMP_NE = 1
HTSHMEM_CMP_GT = 2
HTSHMEM_CMP_LE = 3
HTSHMEM_CMP_LT = 4
HTSHMEM_CMP_GE = 5
HTSHMEM_CMP_SENTINEL = sys.maxsize

HTSHMEM_SIGNAL_SET = 9
HTSHMEM_SIGNAL_ADD = 10

void_ptr = core.pointer_type(core.void)


@core.extern
def my_pe(_semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [],
        {
            (): ("htshmem_my_pe", core.dtype("int32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def n_pes(_semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [],
        {
            (): ("htshmem_n_pes", core.dtype("int32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def fence(_semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [],
        {
            (): ("htshmem_fence", ()),
        },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def int_p(dest, value, pe, _semantic=None):
    # force have a return value, even not used.
    return extern_call(
        "libhtshmem_device",
        "",
        [dest, value, pe],
        {(
            core.pointer_type(core.dtype("int32")),
            core.dtype("int32"),
            core.dtype("int32"),
        ): ("htshmem_int_p", ()),  # void return type
         },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def remote_ptr(local_ptr, pe, _semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [local_ptr, pe],
        {(core.pointer_type(core.dtype(core_dtype)), core.dtype(pe_dtype)): (
             "htshmem_ptr", core.pointer_type(core.dtype(core_dtype)),  # of the same dtype
         )
         for core_dtype in core.dtype.SINT_TYPES + core.dtype.UINT_TYPES + core.dtype.FP_TYPES + core.dtype.OTHER_TYPES
         for pe_dtype in ["int32", "uint32"]},
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def _putmem_impl(dest, source, nbytes, pe, SCOPE_SUFFIX: core.constexpr, NBI: core.constexpr = core.constexpr(""),
                 _semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [
            tl.cast(dest, tl.pointer_type(tl.void), _semantic=_semantic),
            tl.cast(source, tl.pointer_type(tl.void), _semantic=_semantic),
            tl.cast(nbytes, tl.uint64, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (tl.pointer_type(tl.void), tl.pointer_type(tl.void), tl.uint64, tl.int32): (
                f"htshmem{'x' if SCOPE_SUFFIX.value else ''}_putmem{NBI.value}{SCOPE_SUFFIX.value}",
                (),
            ),
        },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def putmem_block(dest, source, nbytes, pe, _semantic=None):
    return _putmem_impl(dest, source, nbytes, pe, core.constexpr("_block"), core.constexpr(""), _semantic=_semantic)


@core.extern
def putmem_nbi_block(dest, source, nbytes, pe, _semantic=None):
    return _putmem_impl(dest, source, nbytes, pe, core.constexpr("_block"), core.constexpr("_nbi"), _semantic=_semantic)


@core.extern
def putmem_warp(dest, source, nbytes, pe, _semantic=None):
    return _putmem_impl(dest, source, nbytes, pe, core.constexpr("_warp"), core.constexpr(""), _semantic=_semantic)


@core.extern
def putmem_nbi_warp(dest, source, nbytes, pe, _semantic=None):
    return _putmem_impl(dest, source, nbytes, pe, core.constexpr("_warp"), core.constexpr("_nbi"), _semantic=_semantic)


@core.extern
def _putmem_signal_impl(dest, source, nbytes, sig_addr, signal, sig_op, pe, SCOPE_SUFFIX: core.constexpr,
                        NBI: core.constexpr = core.constexpr(""), _semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [
            tl.cast(dest, tl.pointer_type(tl.void), _semantic=_semantic),
            tl.cast(source, tl.pointer_type(tl.void), _semantic=_semantic),
            tl.cast(nbytes, tl.uint64, _semantic=_semantic),
            sig_addr,
            tl.cast(signal, tl.uint64, _semantic=_semantic),
            tl.cast(sig_op, tl.int32, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (tl.pointer_type(tl.void), tl.pointer_type(tl.void), tl.uint64, pi_u64_t, tl.uint64, tl.int32, tl.int32): (
                f"htshmem{'x' if SCOPE_SUFFIX.value else ''}_putmem_signal{NBI.value}{SCOPE_SUFFIX.value}",
                (),
            ),
        },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def putmem_signal_block(dest, source, nbytes, sig_addr, signal, sig_op, pe, _semantic=None):
    return _putmem_signal_impl(dest, source, nbytes, sig_addr, signal, sig_op, pe, core.constexpr("_block"),
                               core.constexpr(""), _semantic=_semantic)


@core.extern
def putmem_signal_nbi_block(dest, source, nbytes, sig_addr, signal, sig_op, pe, _semantic=None):
    return _putmem_signal_impl(dest, source, nbytes, sig_addr, signal, sig_op, pe, core.constexpr("_block"),
                               core.constexpr("_nbi"), _semantic=_semantic)


@core.extern
def putmem_signal_warp(dest, source, nbytes, sig_addr, signal, sig_op, pe, _semantic=None):
    return _putmem_signal_impl(dest, source, nbytes, sig_addr, signal, sig_op, pe, core.constexpr("_warp"),
                               core.constexpr(""), _semantic=_semantic)


@core.extern
def putmem_signal_nbi_warp(dest, source, nbytes, sig_addr, signal, sig_op, pe, _semantic=None):
    return _putmem_signal_impl(dest, source, nbytes, sig_addr, signal, sig_op, pe, core.constexpr("_warp"),
                               core.constexpr("_nbi"), _semantic=_semantic)


@core.extern
def _barrier_all_impl(SCOPE_SUFFIX: core.constexpr, _semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [],
        {
            (): (f"htshmem{'x' if SCOPE_SUFFIX.value else ''}_barrier_all{SCOPE_SUFFIX.value}", ()),
        },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def barrier_all(_semantic=None):
    return _barrier_all_impl(core.constexpr(""), _semantic=_semantic)


@core.extern
def barrier_all_block(_semantic=None):
    return _barrier_all_impl(core.constexpr("_block"), _semantic=_semantic)


@core.extern
def barrier_all_warp(_semantic=None):
    return _barrier_all_impl(core.constexpr("_warp"), _semantic=_semantic)


@core.extern
def putmem_signal_block(dest, source, nbytes, sig_addr, signal, sig_op, pe, _semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [
            tl.cast(dest, tl.pointer_type(tl.int8), _semantic=_semantic),
            tl.cast(source, tl.pointer_type(tl.int8), _semantic=_semantic),
            tl.cast(nbytes, tl.uint64, _semantic=_semantic),
            sig_addr,  # no cast: pointer type should be aligned
            tl.cast(signal, tl.uint64, _semantic=_semantic),
            tl.cast(sig_op, tl.int32, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (tl.pointer_type(tl.int8), tl.pointer_type(tl.int8), tl.uint64, pi_u64_t, tl.uint64, tl.int32, tl.int32): (
                "htshmemx_putmem_signal_block",
                (),
            ),
        },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def signal_op(sig_addr, signal, sig_op, pe, _semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [
            sig_addr,  # no cast: pointer type should be aligned
            tl.cast(signal, tl.uint64, _semantic=_semantic),
            tl.cast(sig_op, tl.int32, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (pi_u64_t, tl.uint64, tl.int32, tl.int32): (
                "htshmemx_signal_op",
                (),
            ),
        },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def signal_wait_until(sig_addr, cmp_, cmp_val, _semantic=None):
    return extern_call(
        "libhtshmem_device",
        "",
        [
            sig_addr,
            tl.cast(cmp_, tl.int32, _semantic=_semantic),
            tl.cast(cmp_val, tl.uint64, _semantic=_semantic),
        ],  # no cast
        {
            (pi_u64_t, tl.int32, tl.uint64): (
                "htshmem_signal_wait_until",
                tl.int32,
            ),
        },
        is_pure=False,
        _semantic=_semantic,
    )
