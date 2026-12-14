# SPDX-License-Identifier: Apache-2.0
#
# Pure-CUDA (NVRTC) BF16 RMSNorm (H=512, eps=1e-6) — Gen1 v2 (Max-Occupancy Mixed-Precision).
# Adapted from FlashInfer-bench 022_rmsnorm_h512 & 025_rmsnorm_h4096 pure-CUDA architecture:
# - Warp-per-row 256-bit memory operations inspired by QianQu's CompoundingKernel-Explorer
#   FlashInfer/022_rmsnorm_h512/src/main.py.
# - Pure NVRTC driver compilation, dynamic capability/SM discovery, and mixed-precision
#   fma.rn.f32.bf16 / packed f32x2 idioms following RSI-Kernel-Tune sm_100 kernel designs.

"""Standalone BF16 RMSNorm (hidden_size=512, eps=1e-6) with pure-NVRTC CUDA and DPS entry point."""

import os
from ctypes import c_int, c_int64, c_void_p
from functools import lru_cache

import torch
from cuda.bindings import driver, nvrtc

_CUDA = r"""
using U16 = unsigned short;
using U32 = unsigned int;
using U64 = unsigned long long;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000

struct Vec8 { U32 x[8]; };
struct Vec4 { U32 x[4]; };

__device__ __forceinline__ float sumsq_bf16x2_mixed(U32 w, float acc) {
    asm("{\n"
        ".reg .b16 h0, h1;\n"
        "mov.b32 {h0, h1}, %1;\n"
        "fma.rn.f32.bf16 %0, h0, h0, %0;\n"
        "fma.rn.f32.bf16 %0, h1, h1, %0;\n"
        "}\n" : "+f"(acc) : "r"(w));
    return acc;
}

template <int N>
__device__ __forceinline__ float sumsq_mixed(const U32* v) {
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < N; i += 2) {
        a0 = sumsq_bf16x2_mixed(v[i], a0);
        a1 = sumsq_bf16x2_mixed(v[i + 1], a1);
    }
    return a0 + a1;
}

__device__ __forceinline__ U32 norm_word_mixed(U32 xw, U32 ww, U64 scale) {
    U32 out;
    asm("{\n"
        ".reg .b16 x0, x1, w0, w1;\n"
        ".reg .f32 p0, p1, z;\n"
        ".reg .b64 pv, y;\n"
        "mov.f32 z, 0F00000000;\n"
        "mov.b32 {x0, x1}, %1;\n"
        "mov.b32 {w0, w1}, %2;\n"
        "fma.rn.f32.bf16 p0, x0, w0, z;\n"
        "fma.rn.f32.bf16 p1, x1, w1, z;\n"
        "mov.b64 pv, {p0, p1};\n"
        "mul.rn.f32x2 y, pv, %3;\n"
        "mov.b64 {p0, p1}, y;\n"
        "cvt.rn.bf16x2.f32 %0, p1, p0;\n"
        "}\n"
        : "=r"(out) : "r"(xw), "r"(ww), "l"(scale));
    return out;
}

__device__ __forceinline__ Vec8 ld256_keep(const U16* p) {
    Vec8 v;
    asm volatile("ld.global.nc.L1::evict_last.L2::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                   "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7]) : "l"(p));
    return v;
}

__device__ __forceinline__ Vec8 ld256_stream(const U16* p) {
    Vec8 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::128B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                   "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7]) : "l"(p));
    return v;
}

__device__ __forceinline__ void st256_stream(U16* p, const Vec8& v) {
    asm volatile("st.global.L1::no_allocate.L2::evict_first.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(p), "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                    "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7]) : "memory");
}

extern "C" __global__ __launch_bounds__(64)
void small_2warp_mixed(const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y) {
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const size_t off = (size_t)blockIdx.x * 512 + col;
    Vec4 xv, wv;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(xv.x[0]), "=r"(xv.x[1]), "=r"(xv.x[2]), "=r"(xv.x[3]) : "l"(x + off));
    asm volatile("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(wv.x[0]), "=r"(wv.x[1]), "=r"(wv.x[2]), "=r"(wv.x[3]) : "l"(w + col));
    float s = warp_sum(sumsq_mixed<4>(xv.x));
    __shared__ float sm[2];
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1]) * (1.0f / 512.0f) + 1.0e-6f);
    U64 scale;
    asm("mov.b64 %0, {%1, %1};" : "=l"(scale) : "r"(__float_as_uint(inv)));
    #pragma unroll
    for (int i = 0; i < 4; ++i) xv.x[i] = norm_word_mixed(xv.x[i], wv.x[i], scale);
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(y + off), "r"(xv.x[0]), "r"(xv.x[1]), "r"(xv.x[2]), "r"(xv.x[3]) : "memory");
}

extern "C" __global__ __launch_bounds__(64)
void med_2warp_indep_mixed(const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y, int batch) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 2 + warp;
    if (row >= batch) return;
    const int col = lane * 16;
    const size_t off = (size_t)row * 512 + col;
    Vec8 xv = ld256_stream(x + off);
    Vec8 wv = ld256_keep(w + col);
    float s = warp_sum(sumsq_mixed<8>(xv.x));
    float inv = rsqrtf(s * (1.0f / 512.0f) + 1.0e-6f);
    U64 scale;
    asm("mov.b64 %0, {%1, %1};" : "=l"(scale) : "r"(__float_as_uint(inv)));
    #pragma unroll
    for (int i = 0; i < 8; ++i) xv.x[i] = norm_word_mixed(xv.x[i], wv.x[i], scale);
    st256_stream(y + off, xv);
}

extern "C" __global__ __launch_bounds__(128, 16)
void large_persist_mixed_32reg(const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y, int batch) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane * 16;
    Vec8 wv = ld256_keep(w + col);
    const int stride = gridDim.x * 4;
    #pragma unroll 1
    for (int r = blockIdx.x * 4 + warp; r < batch; r += stride) {
        const size_t off = (size_t)r * 512 + col;
        Vec8 xv = ld256_stream(x + off);
        float s = warp_sum(sumsq_mixed<8>(xv.x));
        float inv = rsqrtf(s * (1.0f / 512.0f) + 1.0e-6f);
        U64 scale;
        asm("mov.b64 %0, {%1, %1};" : "=l"(scale) : "r"(__float_as_uint(inv)));
        #pragma unroll
        for (int i = 0; i < 8; ++i) xv.x[i] = norm_word_mixed(xv.x[i], wv.x[i], scale);
        st256_stream(y + off, xv);
    }
}

#endif

extern "C" __global__ __launch_bounds__(32)
void fallback_strided(const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y,
                      long long xs0, long long xs1, long long ws0, long long ys0, long long ys1) {
    const int lane = threadIdx.x;
    const long long row = blockIdx.x;
    float xv[16];
    U16 wv[16];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int c = lane + i * 32;
        U16 xb = x[row * xs0 + (long long)c * xs1];
        wv[i] = w[(long long)c * ws0];
        float xf = __int_as_float((U32)xb << 16);
        xv[i] = xf;
        sq = fmaf(xf, xf, sq);
    }
    float inv = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + 1.0e-6f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int c = lane + i * 32;
        float wf = __int_as_float((U32)wv[i] << 16);
        float out = (xv[i] * inv) * wf;
        U16 ob;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(ob) : "f"(out));
        y[row * ys0 + (long long)c * ys1] = ob;
    }
}
"""

_ARGS_3PTR = (c_void_p, c_void_p, c_void_p)
_ARGS_3PTR_INT = (c_void_p, c_void_p, c_void_p, c_int)
_ARGS_FALLBACK = (
    c_void_p, c_void_p, c_void_p,
    c_int64, c_int64, c_int64, c_int64, c_int64,
)


def _checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"CUDA operation failed with {code}")
    return values[0] if len(values) == 1 else values


@lru_cache(maxsize=None)
def _props_sm_count(device_idx: int) -> int:
    return torch.cuda.get_device_properties(device_idx).multi_processor_count


def _sm_count(device_idx: int) -> int:
    props_sms = _props_sm_count(device_idx)
    env_sms = os.environ.get("FK_TARGET_SMS")
    if env_sms:
        try:
            return max(1, min(props_sms, int(env_sms)))
        except ValueError:
            pass
    return props_sms


@lru_cache(maxsize=None)
def _compile(major: int, minor: int, context: int):
    program = _checked(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm_h512_v2.cu", 0, [], []))
    try:
        flags = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17"]
        if int(nvrtc.nvrtcCompileProgram(program, len(flags), flags)[0]):
            log = bytearray(_checked(nvrtc.nvrtcGetProgramLogSize(program)))
            _checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace").strip("\x00"))
        cubin = bytearray(_checked(nvrtc.nvrtcGetCUBINSize(program)))
        _checked(nvrtc.nvrtcGetCUBIN(program, cubin))
    finally:
        _checked(nvrtc.nvrtcDestroyProgram(program))
    module = _checked(driver.cuModuleLoadData(cubin))
    fallback_k = _checked(driver.cuModuleGetFunction(module, b"fallback_strided"))
    if major >= 10:
        small_k = _checked(driver.cuModuleGetFunction(module, b"small_2warp_mixed"))
        med_k = _checked(driver.cuModuleGetFunction(module, b"med_2warp_indep_mixed"))
        large_k = _checked(driver.cuModuleGetFunction(module, b"large_persist_mixed_32reg"))
    else:
        small_k = med_k = large_k = None
    return module, small_k, med_k, large_k, fallback_k


def run(hidden_states, weight, output):
    """Compute BF16 RMSNorm (hidden_size=512, eps=1e-6) into pre-allocated output."""
    batch = int(hidden_states.shape[0])
    if batch == 0:
        return

    x, w, y = hidden_states, weight, output
    x_ptr, w_ptr, y_ptr = x.data_ptr(), w.data_ptr(), y.data_ptr()
    device = y.device

    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        context = int(_checked(driver.cuCtxGetCurrent()))
        major, minor = torch.cuda.get_device_capability(device)
        _, small_k, med_k, large_k, fallback_k = _compile(major, minor, context)

        fast_ok = (
            major >= 10
            and x.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and y.dtype == torch.bfloat16
            and x.ndim == 2
            and w.ndim == 1
            and y.ndim == 2
            and x.shape[1] == 512
            and w.shape[0] == 512
            and y.shape == x.shape
            and x.is_contiguous()
            and w.is_contiguous()
            and y.is_contiguous()
            and ((x_ptr | w_ptr | y_ptr) & 31) == 0
        )

        if not fast_ok:
            _checked(
                driver.cuLaunchKernel(
                    fallback_k,
                    batch, 1, 1,
                    32, 1, 1,
                    0, stream,
                    (
                        (
                            x_ptr, w_ptr, y_ptr,
                            x.stride(0), x.stride(1),
                            w.stride(0),
                            y.stride(0), y.stride(1),
                        ),
                        _ARGS_FALLBACK,
                    ),
                    0,
                )
            )
            return

        if batch <= 64:
            kernel = small_k
            grid_x = batch
            threads = 64
            args = ((x_ptr, w_ptr, y_ptr), _ARGS_3PTR)
        elif batch <= 1024:
            kernel = med_k
            grid_x = (batch + 1) // 2
            threads = 64
            args = ((x_ptr, w_ptr, y_ptr, batch), _ARGS_3PTR_INT)
        else:
            device_idx = device.index if device.index is not None else torch.cuda.current_device()
            sm_count = _sm_count(device_idx)
            kernel = large_k
            grid_x = min(sm_count * 16, (batch + 3) // 4)
            threads = 128
            args = ((x_ptr, w_ptr, y_ptr, batch), _ARGS_3PTR_INT)

        _checked(
            driver.cuLaunchKernel(
                kernel,
                grid_x, 1, 1,
                threads, 1, 1,
                0, stream,
                args, 0,
            )
        )
