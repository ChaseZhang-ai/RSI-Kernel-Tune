"""Standalone BF16 RMSNorm (H=4096, eps=1e-5) with FP32 arithmetic and a DPS entry point.

Packed FP32 operations, cache-hint policies, XOR-rotated row partitioning, and
dedicated bulk L2 prefetch CTAs build on RSI-Kernel-Tune's 001/002/024/025
entries and QianQu's CompoundingKernel-Explorer FlashInfer RMSNorm kernels.
The strided fallback adapts kernel_library/kernels/sol-example-triton-rmsnorm.
"""

from ctypes import c_int, c_void_p
from functools import lru_cache
import os

import torch
import triton
import triton.language as tl
from cuda.bindings import driver, nvrtc


_CUDA = r"""
using U32 = unsigned int;
using U64 = unsigned long long;

struct Packed {
    U32 word[8];
};

__device__ __forceinline__ U64 keep_policy() {
    U64 p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ U64 stream_policy() {
    U64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ Packed load_w(const unsigned short* address, U64 policy) {
    Packed v;
    asm volatile("ld.global.nc.L1::evict_last.L2::cache_hint.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(v.word[0]), "=r"(v.word[1]), "=r"(v.word[2]), "=r"(v.word[3]),
                   "=r"(v.word[4]), "=r"(v.word[5]), "=r"(v.word[6]), "=r"(v.word[7])
                 : "l"(address), "l"(policy));
    return v;
}

__device__ __forceinline__ Packed load_x(const unsigned short* address, U64 policy) {
    Packed v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(v.word[0]), "=r"(v.word[1]), "=r"(v.word[2]), "=r"(v.word[3]),
                   "=r"(v.word[4]), "=r"(v.word[5]), "=r"(v.word[6]), "=r"(v.word[7])
                 : "l"(address), "l"(policy));
    return v;
}

__device__ __forceinline__ void store_y(unsigned short* address, const Packed& v, U64 policy) {
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.u32 "
                 "[%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "l"(address), "r"(v.word[0]), "r"(v.word[1]), "r"(v.word[2]), "r"(v.word[3]),
                    "r"(v.word[4]), "r"(v.word[5]), "r"(v.word[6]), "r"(v.word[7]),
                    "l"(policy) : "memory");
}

__device__ __forceinline__ U64 join(U32 low, U32 high) {
    U64 result;
    asm("mov.b64 %0, {%1,%2};" : "=l"(result) : "r"(low), "r"(high));
    return result;
}

__device__ __forceinline__ U64 widen(U32 bf16) {
    return join(bf16 << 16, bf16 & 0xffff0000u);
}

__device__ __forceinline__ U64 multiply(U64 a, U64 b) {
    U64 result;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(result) : "l"(a), "l"(b));
    return result;
}

__device__ __forceinline__ U32 narrow(U64 v) {
    float low, high;
    asm("mov.b64 {%0,%1}, %2;" : "=f"(low), "=f"(high) : "l"(v));
    U32 result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(high), "f"(low));
    return result;
}

__device__ __forceinline__ float accumulate_square(float acc, U32 word) {
    asm("{ .reg .b16 lo, hi;"
        " mov.b32 {lo, hi}, %1;"
        " fma.rn.f32.bf16 %0, lo, lo, %0;"
        " fma.rn.f32.bf16 %0, hi, hi, %0; }"
        : "+f"(acc) : "r"(word));
    return acc;
}

__device__ __forceinline__ float sum_squares_8(const Packed& x) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    acc0 = accumulate_square(acc0, x.word[0]);
    acc1 = accumulate_square(acc1, x.word[1]);
    acc2 = accumulate_square(acc2, x.word[2]);
    acc3 = accumulate_square(acc3, x.word[3]);
    acc0 = accumulate_square(acc0, x.word[4]);
    acc1 = accumulate_square(acc1, x.word[5]);
    acc2 = accumulate_square(acc2, x.word[6]);
    acc3 = accumulate_square(acc3, x.word[7]);
    return (acc0 + acc1) + (acc2 + acc3);
}

__device__ __forceinline__ float reduce_s32_tree(const float* s) {
    const float4* s4 = reinterpret_cast<const float4*>(s);
    const float4 v0 = s4[0];
    const float4 v1 = s4[1];
    const float4 v2 = s4[2];
    const float4 v3 = s4[3];
    const float4 v4 = s4[4];
    const float4 v5 = s4[5];
    const float4 v6 = s4[6];
    const float4 v7 = s4[7];
    const float b0 = (v0.x + v0.y) + (v0.z + v0.w);
    const float b1 = (v1.x + v1.y) + (v1.z + v1.w);
    const float b2 = (v2.x + v2.y) + (v2.z + v2.w);
    const float b3 = (v3.x + v3.y) + (v3.z + v3.w);
    const float b4 = (v4.x + v4.y) + (v4.z + v4.w);
    const float b5 = (v5.x + v5.y) + (v5.z + v5.w);
    const float b6 = (v6.x + v6.y) + (v6.z + v6.w);
    const float b7 = (v7.x + v7.y) + (v7.z + v7.w);
    return ((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7));
}

__device__ __forceinline__ float fast_inv_rms(float sum) {
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(sum * (1.0f / 4096.0f) + 1e-5f));
    return inv;
}

__device__ __forceinline__ Packed normalize_8(const Packed& x, const Packed& w, float inv) {
    const U64 scale = join(__float_as_uint(inv), __float_as_uint(inv));
    Packed out;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const U64 scaled = multiply(widen(x.word[i]), scale);
        out.word[i] = narrow(multiply(scaled, widen(w.word[i])));
    }
    return out;
}

template <int P>
__device__ __forceinline__ void prefetch_xor_split(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y) {
    const int row = blockIdx.x;
    if (blockIdx.y == 0) {
        if (threadIdx.x == 0) {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;"
                         :: "l"(x + (size_t)row * 4096) : "memory");
            if (row == 0) {
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;"
                             :: "l"(w) : "memory");
            }
        }
        return;
    }

    constexpr int span = 256 / P;
    const int part = blockIdx.y - 1;
    const int tid = threadIdx.x;
    const int col = (tid ^ (part * span)) * 16;
    const U64 keep = keep_policy();

    Packed w_reg;
    if (tid < span) {
        w_reg = load_w(w + col, keep);
    }
    const Packed x_reg = load_x(x + (size_t)row * 4096 + col, keep);

    float sum = sum_squares_8(x_reg);
    sum += __shfl_xor_sync(0xffffffff, sum, 16);
    sum += __shfl_xor_sync(0xffffffff, sum, 8);
    sum += __shfl_xor_sync(0xffffffff, sum, 4);

    __shared__ __align__(16) float s[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane < 4) {
        s[warp * 4 + lane] = sum;
    }
    __syncthreads();

    if (tid < span) {
        const float inv = fast_inv_rms(reduce_s32_tree(s));
        const Packed out = normalize_8(x_reg, w_reg, inv);
        store_y(y + (size_t)row * 4096 + col, out, stream_policy());
    }
}

extern "C" __global__ __launch_bounds__(256, 8) void prefetch_split_8(
    const unsigned short* x, const unsigned short* w, unsigned short* y) {
    prefetch_xor_split<8>(x, w, y);
}

extern "C" __global__ __launch_bounds__(256, 8) void prefetch_split_4(
    const unsigned short* x, const unsigned short* w, unsigned short* y) {
    prefetch_xor_split<4>(x, w, y);
}

extern "C" __global__ __launch_bounds__(256, 8) void prefetch_split_2(
    const unsigned short* x, const unsigned short* w, unsigned short* y) {
    prefetch_xor_split<2>(x, w, y);
}

extern "C" __global__ __launch_bounds__(256, 8) void reverse_stream_256(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    int batch,
    int prefetch_dist) {
    const int row = batch - 1 - blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 16;

    if (prefetch_dist > 0 && tid == 0 && row >= prefetch_dist) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;"
                     :: "l"(x + (size_t)(row - prefetch_dist) * 4096) : "memory");
    }

    const U64 keep = keep_policy();
    const U64 stream = stream_policy();
    const Packed w_reg = load_w(w + col, keep);
    const Packed x_reg = load_x(x + (size_t)row * 4096 + col, stream);

    float sum = sum_squares_8(x_reg);
    sum += __shfl_xor_sync(0xffffffff, sum, 16);
    sum += __shfl_xor_sync(0xffffffff, sum, 8);
    sum += __shfl_xor_sync(0xffffffff, sum, 4);

    __shared__ __align__(16) float s[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane < 4) {
        s[warp * 4 + lane] = sum;
    }
    __syncthreads();

    const float inv = fast_inv_rms(reduce_s32_tree(s));
    const Packed out = normalize_8(x_reg, w_reg, inv);
    store_y(y + (size_t)row * 4096 + col, out, stream);
}
"""

_TYPES_3 = (c_void_p, c_void_p, c_void_p)
_TYPES_5 = (c_void_p, c_void_p, c_void_p, c_int, c_int)


def _checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"CUDA operation failed with {code}")
    return values[0] if len(values) == 1 else values


@lru_cache(maxsize=None)
def _device_info(device_index):
    capability = torch.cuda.get_device_capability(device_index)
    device_sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    env_sms = os.environ.get("FK_TARGET_SMS")
    num_sms = min(device_sms, max(1, int(env_sms))) if env_sms is not None else device_sms
    return capability, num_sms


@lru_cache(maxsize=None)
def _compile(major, minor, context):
    program = _checked(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm_4096_v3.cu", 0, [], []))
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
    split_8 = _checked(driver.cuModuleGetFunction(module, b"prefetch_split_8"))
    split_4 = _checked(driver.cuModuleGetFunction(module, b"prefetch_split_4"))
    split_2 = _checked(driver.cuModuleGetFunction(module, b"prefetch_split_2"))
    rev_256 = _checked(driver.cuModuleGetFunction(module, b"reverse_stream_256"))
    return module, split_8, split_4, split_2, rev_256


# Adapted from kernel_library/kernels/sol-example-triton-rmsnorm/kernel.py.
@triton.jit
def _rmsnorm(hidden_states, weight, output, X0: tl.constexpr, X1: tl.constexpr,
             W0: tl.constexpr, Y0: tl.constexpr, Y1: tl.constexpr):
    row = tl.program_id(0)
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
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    capability, num_sms = _device_info(device_index)
    tensors = (hidden_states, weight, output)
    pointers = (hidden_states.data_ptr(), weight.data_ptr(), output.data_ptr())
    if (capability[0] != 10
            or any(p % 32 for p in pointers)
            or not all(t.is_contiguous() for t in tensors)):
        _rmsnorm[(batch,)](*tensors, *hidden_states.stride(), weight.stride(0),
                           *output.stride(), num_warps=4)
        return

    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        context = _checked(driver.cuCtxGetCurrent())
        _, split_8, split_4, split_2, rev_256 = _compile(capability[0], capability[1], int(context))
        if batch == 1:
            _checked(driver.cuLaunchKernel(split_8, 1, 9, 1, 256, 1, 1, 0,
                                           stream, (pointers, _TYPES_3), 0))
        elif batch <= 16:
            _checked(driver.cuLaunchKernel(split_4, batch, 5, 1, 256, 1, 1, 0,
                                           stream, (pointers, _TYPES_3), 0))
        elif batch <= 79:
            _checked(driver.cuLaunchKernel(split_2, batch, 3, 1, 256, 1, 1, 0,
                                           stream, (pointers, _TYPES_3), 0))
        else:
            prefetch_dist = 6 * num_sms if batch > 256 else 0
            args = ((*pointers, batch, prefetch_dist), _TYPES_5)
            _checked(driver.cuLaunchKernel(rev_256, batch, 1, 1, 256, 1, 1, 0,
                                           stream, args, 0))
