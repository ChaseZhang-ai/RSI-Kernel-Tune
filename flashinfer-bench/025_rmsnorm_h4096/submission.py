# SPDX-License-Identifier: Apache-2.0
"""Standalone BF16 RMSNorm (H=4096, eps=1e-5) combining PDL keep-split, 128T PDL, dual-WG, and wide-row BF16-FMA."""

# Packed FP32 PTX arithmetic, BF16 FMA square accumulation, wide 256-bit vector
# memory ops, PDL launch synchronization, and bulk L2 prefetch build on
# RSI-Kernel-Tune's 001/002/023/025 RMSNorm entries.

from ctypes import c_int, c_void_p
from functools import lru_cache

import torch
import triton
import triton.language as tl
from cuda.bindings import driver, nvrtc


_CUDA = r"""
#define DI __device__ __forceinline__
using U16 = unsigned short;
using U32 = unsigned int;
using U64 = unsigned long long;

struct V8 { U32 x[8]; };

DI U64 pair(U32 lo, U32 hi) {
    U64 p;
    asm("mov.b64 %0, {%1,%2};" : "=l"(p) : "r"(lo), "r"(hi));
    return p;
}

DI U64 widen(U32 v) { return pair(v << 16, v & 0xffff0000u); }

DI U64 add2(U64 a, U64 b) {
    U64 p;
    asm("add.rn.f32x2 %0, %1, %2;" : "=l"(p) : "l"(a), "l"(b));
    return p;
}

DI U64 mul2(U64 a, U64 b) {
    U64 p;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(p) : "l"(a), "l"(b));
    return p;
}

DI U64 fma2(U64 a, U64 b, U64 c) {
    U64 p;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(p) : "l"(a), "l"(b), "l"(c));
    return p;
}

DI float horiz(U64 p) {
    float lo, hi;
    asm("mov.b64 {%0,%1}, %2;" : "=f"(lo), "=f"(hi) : "l"(p));
    return lo + hi;
}

DI U32 pack(U64 p) {
    float lo, hi;
    asm("mov.b64 {%0,%1}, %2;" : "=f"(lo), "=f"(hi) : "l"(p));
    U32 v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(hi), "f"(lo));
    return v;
}

DI float acc_sq(float a, U32 w) {
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1;"
        " fma.rn.f32.bf16 %0, lo, lo, %0;"
        " fma.rn.f32.bf16 %0, hi, hi, %0; }"
        : "+f"(a) : "r"(w));
    return a;
}

DI U64 make_scale(float sum) {
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(sum * (1.0f / 4096.0f) + 1e-5f));
    const U32 b = __float_as_uint(inv);
    return pair(b, b);
}

#define LD8_OP(FN, MOD)                                                        \
DI V8 FN(const U16* s) {                                                       \
    V8 v;                                                                      \
    asm volatile("ld.global.nc." MOD ".v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"\
                 : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),     \
                   "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])      \
                 : "l"(s));                                                    \
    return v;                                                                  \
}

LD8_OP(ld_w8, "L1::evict_last")
LD8_OP(ld_x8_keep, "L1::no_allocate.L2::evict_last")
LD8_OP(ld_x8_128b, "L1::no_allocate.L2::128B")
LD8_OP(ld_x8_stream, "L1::no_allocate.L2::evict_first")

DI void st_y8(U16* d, const V8& v) {
    asm volatile("st.global.L1::no_allocate.L2::evict_last.v8.u32 "
                 "[%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(d), "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                    "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7])
                 : "memory");
}

DI float sum4(const float* ws) {
    const U32 a = static_cast<U32>(__cvta_generic_to_shared(ws));
    float s0, s1, s2, s3;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(s0), "=f"(s1), "=f"(s2), "=f"(s3) : "r"(a) : "memory");
    return (s0 + s1) + (s2 + s3);
}

DI float shfl5(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

DI float sq16(const V8& x0, const V8& x1) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        a0 = acc_sq(a0, x0.x[k]);     a1 = acc_sq(a1, x0.x[k + 1]);
        a2 = acc_sq(a2, x0.x[k + 2]); a3 = acc_sq(a3, x0.x[k + 3]);
    }
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        a0 = acc_sq(a0, x1.x[k]);     a1 = acc_sq(a1, x1.x[k + 1]);
        a2 = acc_sq(a2, x1.x[k + 2]); a3 = acc_sq(a3, x1.x[k + 3]);
    }
    return (a0 + a1) + (a2 + a3);
}

DI V8 norm8(const V8& xv, const V8& wv, U64 sc) {
    V8 o;
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        o.x[k] = pack(mul2(mul2(widen(xv.x[k]), sc), widen(wv.x[k])));
    return o;
}

template <int P>
DI void pdl_keep(const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y) {
    constexpr int span = 256 / P;
    const int row = blockIdx.x / P;
    const int part = blockIdx.x % P;
    const int tid = threadIdx.x;
    const int col = (tid ^ (part * span)) * 16;
    const U16* rx = x + (size_t)row * 4096;

    if (part == 0 && tid < 64) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(rx + tid * 64));
        if (row == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(w + tid * 64));
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    U64 dep = 0;
    asm volatile("griddepcontrol.wait; mov.u64 %0, 0;" : "=l"(dep) :: "memory");
    rx += dep;
    w += dep;

    V8 wv;
    if (tid < span) wv = ld_w8(w + col);
    const V8 xv = ld_x8_keep(rx + col);

    U64 ev = 0, od = 0;
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const U64 v0 = widen(xv.x[k]), v1 = widen(xv.x[k + 1]);
        ev = fma2(v0, v0, ev);
        od = fma2(v1, v1, od);
    }
    float sum = horiz(add2(ev, od));
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);

    __shared__ __align__(16) float s[32];
    const int lane = tid & 31;
    if (lane < 4) s[(tid >> 5) * 4 + lane] = sum;
    __syncthreads();

    if (tid < span) {
        const float t0 = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        const float t1 = ((s[8] + s[9]) + (s[10] + s[11])) + ((s[12] + s[13]) + (s[14] + s[15]));
        const float t2 = ((s[16] + s[17]) + (s[18] + s[19])) + ((s[20] + s[21]) + (s[22] + s[23]));
        const float t3 = ((s[24] + s[25]) + (s[26] + s[27])) + ((s[28] + s[29]) + (s[30] + s[31]));
        st_y8(y + (size_t)row * 4096 + col, norm8(xv, wv, make_scale((t0 + t1) + (t2 + t3))));
    }
}

#define DEF_PDL_KEEP(NAME, P)                                                  \
extern "C" __global__ __launch_bounds__(256) void NAME(                        \
    const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y) \
{ pdl_keep<P>(x, w, y); }

DEF_PDL_KEEP(pdl_keep_8, 8)
DEF_PDL_KEEP(pdl_keep_4, 4)
DEF_PDL_KEEP(pdl_keep_2, 2)

extern "C" __global__ __launch_bounds__(128) void pdl128_2(
    const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y) {
    const int row = blockIdx.x >> 1;
    const int part = blockIdx.x & 1;
    const int tid = threadIdx.x;
    const int ps = part * 2048;
    const int col0 = (tid * 16) ^ ps;
    const int col1 = ((tid + 128) * 16) ^ ps;
    const U16* rx = x + (size_t)row * 4096;

    if (part == 0 && tid < 64) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(rx + tid * 64));
        if (row == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(w + tid * 64));
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    U64 dep = 0;
    asm volatile("griddepcontrol.wait; mov.u64 %0, 0;" : "=l"(dep) :: "memory");
    rx += dep;
    w += dep;

    const V8 w0 = ld_w8(w + col0);
    const V8 x0 = ld_x8_keep(rx + col0);
    const V8 x1 = ld_x8_keep(rx + col1);

    const float sum = shfl5(sq16(x0, x1));
    __shared__ __align__(16) float ws[4];
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();

    st_y8(y + (size_t)row * 4096 + col0, norm8(x0, w0, make_scale(sum4(ws))));
}

extern "C" __global__ __launch_bounds__(256) void dual_wg_170(
    const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y, int batch) {
    const int wg = threadIdx.x >> 7;
    const int tid = threadIdx.x & 127;
    const int row = blockIdx.x * 2 + wg;
    if (row >= batch) return;

    const int col0 = tid * 16, col1 = col0 + 2048;
    const size_t ro = (size_t)row * 4096;
    const V8 x0 = ld_x8_128b(x + ro + col0);
    const V8 x1 = ld_x8_128b(x + ro + col1);
    const V8 w0 = ld_w8(w + col0);
    const V8 w1 = ld_w8(w + col1);

    const float sum = shfl5(sq16(x0, x1));
    __shared__ __align__(16) float ws[2][4];
    if ((tid & 31) == 0) ws[wg][tid >> 5] = sum;
    asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");

    const U64 sc = make_scale(sum4(ws[wg]));
    st_y8(y + ro + col0, norm8(x0, w0, sc));
    st_y8(y + ro + col1, norm8(x1, w1, sc));
}

extern "C" __global__ __launch_bounds__(128, 8) void wide_row_bf16(
    const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y, int batch) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col0 = tid * 16, col1 = col0 + 2048;
    const size_t ro = (size_t)row * 4096;

    const V8 x0 = ld_x8_stream(x + ro + col0);
    const V8 x1 = ld_x8_stream(x + ro + col1);
    const V8 w0 = ld_w8(w + col0);
    const V8 w1 = ld_w8(w + col1);

    if (tid == 0 && row + 1280 < batch) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :: "l"(x + (size_t)(row + 1280) * 4096), "r"(8192) : "memory");
    }

    const float sum = shfl5(sq16(x0, x1));
    __shared__ __align__(16) float ws[4];
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();

    const U64 sc = make_scale(sum4(ws));
    st_y8(y + ro + col0, norm8(x0, w0, sc));
    st_y8(y + ro + col1, norm8(x1, w1, sc));
}
"""


_PTR3_TYPES = (c_void_p, c_void_p, c_void_p)
_PTR3_INT_TYPES = (c_void_p, c_void_p, c_void_p, c_int)


def _checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"CUDA operation failed with {code}")
    return values[0] if len(values) == 1 else values


@lru_cache(maxsize=None)
def _compile(major, minor, context):
    prog = _checked(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm_4096_g5v3.cu", 0, [], []))
    try:
        flags = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17"]
        if int(nvrtc.nvrtcCompileProgram(prog, len(flags), flags)[0]):
            log = bytearray(_checked(nvrtc.nvrtcGetProgramLogSize(prog)))
            _checked(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode(errors="replace").strip("\x00"))
        cubin = bytearray(_checked(nvrtc.nvrtcGetCUBINSize(prog)))
        _checked(nvrtc.nvrtcGetCUBIN(prog, cubin))
    finally:
        _checked(nvrtc.nvrtcDestroyProgram(prog))
    mod = _checked(driver.cuModuleLoadData(cubin))
    names = (b"pdl_keep_8", b"pdl_keep_4", b"pdl_keep_2",
             b"pdl128_2", b"dual_wg_170", b"wide_row_bf16")
    return (mod, *(_checked(driver.cuModuleGetFunction(mod, n)) for n in names))


@lru_cache(maxsize=None)
def _pdl_cfg(block_dim):
    attr = driver.CUlaunchAttribute()
    attr.id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attr.value.programmaticStreamSerializationAllowed = 1
    attrs = [attr]
    cfg = driver.CUlaunchConfig()
    cfg.gridDimY = cfg.gridDimZ = cfg.blockDimY = cfg.blockDimZ = 1
    cfg.blockDimX = block_dim
    cfg.sharedMemBytes = 0
    cfg.attrs = attrs
    cfg.numAttrs = 1
    return cfg, attrs


# Adapted from kernel_library/kernels/sol-example-triton-rmsnorm/kernel.py.
@triton.jit
def _rmsnorm(hidden_states, weight, output, X0: tl.constexpr, X1: tl.constexpr,
             W0: tl.constexpr, Y0: tl.constexpr, Y1: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 4096)
    x = tl.load(hidden_states + row * X0 + col * X1).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 4096) + 1e-5)
    w = tl.load(weight + col * W0).to(tl.float32)
    tl.store(output + row * Y0 + col * Y1, ((x * inv_rms) * w).to(tl.bfloat16))


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    device = output.device
    tensors = (hidden_states, weight, output)
    capability = torch.cuda.get_device_capability(device)
    ptrs = tuple(t.data_ptr() for t in tensors)
    if (capability[0] != 10 or any(p % 32 for p in ptrs)
            or not all(t.is_contiguous() for t in tensors)):
        _rmsnorm[(batch,)](*tensors, *hidden_states.stride(), weight.stride(0),
                           *output.stride(), num_warps=4)
        return

    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        ctx = _checked(driver.cuCtxGetCurrent())
        _, k8, k4, k2, k128, kdual, kwide = _compile(*capability, int(ctx))
        if batch <= 64:
            if batch <= 16:
                kern, parts = k8, 8
            elif batch <= 37:
                kern, parts = k4, 4
            else:
                kern, parts = k2, 2
            cfg, _ = _pdl_cfg(256)
            cfg.gridDimX = batch * parts
            cfg.hStream = stream
            _checked(driver.cuLaunchKernelEx(cfg, kern, (ptrs, _PTR3_TYPES), 0))
        elif batch <= 79:
            cfg, _ = _pdl_cfg(128)
            cfg.gridDimX = batch * 2
            cfg.hStream = stream
            _checked(driver.cuLaunchKernelEx(cfg, k128, (ptrs, _PTR3_TYPES), 0))
        elif batch <= 256:
            args = ((*ptrs, batch), _PTR3_INT_TYPES)
            _checked(driver.cuLaunchKernel(kdual, (batch + 1) // 2, 1, 1, 256, 1, 1, 0, stream, args, 0))
        else:
            args = ((*ptrs, batch), _PTR3_INT_TYPES)
            _checked(driver.cuLaunchKernel(kwide, batch, 1, 1, 128, 1, 1, 0, stream, args, 0))
