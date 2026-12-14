# SPDX-License-Identifier: Apache-2.0
"""Standalone BF16 RMSNorm (H=4096, eps=1e-5) with PDL XOR-split and wide-row kernels."""

# Packed FP32 PTX arithmetic and wide 256-bit vector memory ops build on
# RSI-Kernel-Tune's 001/002/025 RMSNorm entries. PDL launch attributes and
# dependency synchronization follow 023_rmsnorm_h1536.

from ctypes import c_int, c_void_p
from functools import lru_cache

import torch
import triton
import triton.language as tl
from cuda.bindings import driver, nvrtc


_CUDA = r"""
using U32 = unsigned int;
using U64 = unsigned long long;

struct Vec { U32 x[8]; };

__device__ __forceinline__ U64 pair(U32 lo, U32 hi) {
    U64 p;
    asm("mov.b64 %0, {%1,%2};" : "=l"(p) : "r"(lo), "r"(hi));
    return p;
}

__device__ __forceinline__ U64 widen(U32 v) {
    return pair(v << 16, v & 0xffff0000u);
}

__device__ __forceinline__ U64 add_pairs(U64 a, U64 b) {
    U64 p;
    asm("add.rn.f32x2 %0, %1, %2;" : "=l"(p) : "l"(a), "l"(b));
    return p;
}

__device__ __forceinline__ U64 mul_pairs(U64 a, U64 b) {
    U64 p;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(p) : "l"(a), "l"(b));
    return p;
}

__device__ __forceinline__ U64 fma_pairs(U64 a, U64 b, U64 c) {
    U64 p;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(p) : "l"(a), "l"(b), "l"(c));
    return p;
}

__device__ __forceinline__ float horizontal(U64 p) {
    float lo, hi;
    asm("mov.b64 {%0,%1}, %2;" : "=f"(lo), "=f"(hi) : "l"(p));
    return lo + hi;
}

__device__ __forceinline__ U32 pack(U64 p) {
    float lo, hi;
    asm("mov.b64 {%0,%1}, %2;" : "=f"(lo), "=f"(hi) : "l"(p));
    U32 v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(hi), "f"(lo));
    return v;
}

__device__ __forceinline__ Vec load_w(const unsigned short* src) {
    Vec v;
    asm volatile("ld.global.nc.L1::evict_last.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                   "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
                 : "l"(src));
    return v;
}

__device__ __forceinline__ Vec load_x_small(const unsigned short* src) {
    Vec v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                   "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
                 : "l"(src));
    return v;
}

__device__ __forceinline__ Vec load_x_large(const unsigned short* src) {
    Vec v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                   "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
                 : "l"(src));
    return v;
}

__device__ __forceinline__ void store_y(unsigned short* dst, const Vec& v) {
    asm volatile("st.global.L1::no_allocate.L2::evict_last.v8.u32 "
                 "[%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(dst), "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                    "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7])
                 : "memory");
}

__device__ __forceinline__ U64 make_scale(float sum) {
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(sum * (1.0f / 4096.0f) + 1e-5f));
    const U32 bits = __float_as_uint(inv);
    return pair(bits, bits);
}


template <int P>
__device__ __forceinline__ void pdl_xor_v2(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y) {
    constexpr int span = 256 / P;
    const int row = blockIdx.x / P;
    const int part = blockIdx.x % P;
    const int tid = threadIdx.x;
    const int col = (tid ^ (part * span)) * 16;

    const unsigned short* row_x = x + (size_t)row * 4096;
    if (part == 0 && tid < 64) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(row_x + tid * 64));
        if (row == 0) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(w + tid * 64));
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    U64 dep = 0;
    asm volatile("griddepcontrol.wait; mov.u64 %0, 0;" : "=l"(dep) :: "memory");
    row_x += dep;
    w += dep;

    Vec w_reg;
    if (tid < span) {
        w_reg = load_w(w + col);
    }
    const Vec x_reg = load_x_small(row_x + col);

    U64 even = 0;
    U64 odd = 0;
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const U64 v0 = widen(x_reg.x[k]);
        const U64 v1 = widen(x_reg.x[k + 1]);
        even = fma_pairs(v0, v0, even);
        odd = fma_pairs(v1, v1, odd);
    }
    float sum = horizontal(add_pairs(even, odd));
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, delta);
    }

    __shared__ __align__(16) float ws[8];
    if ((tid & 31) == 0) {
        ws[tid >> 5] = sum;
    }
    __syncthreads();

    if (tid < span) {
        const U32 smem_addr = static_cast<U32>(__cvta_generic_to_shared(ws));
        float a0, a1, a2, a3, b0, b1, b2, b3;
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(a0), "=f"(a1), "=f"(a2), "=f"(a3)
                     : "r"(smem_addr));
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4+16];"
                     : "=f"(b0), "=f"(b1), "=f"(b2), "=f"(b3)
                     : "r"(smem_addr));
        const float total = ((a0 + a1) + (a2 + a3)) + ((b0 + b1) + (b2 + b3));
        const U64 scale = make_scale(total);

        Vec out;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out.x[k] = pack(mul_pairs(mul_pairs(widen(x_reg.x[k]), scale), widen(w_reg.x[k])));
        }
        store_y(y + (size_t)row * 4096 + col, out);
    }
}

#define DEFINE_PDL_SPLIT(NAME, P)                                              \
extern "C" __global__ __launch_bounds__(256, 8) void NAME(                     \
    const unsigned short* __restrict__ x,                                      \
    const unsigned short* __restrict__ w,                                      \
    unsigned short* __restrict__ y) {                                          \
    pdl_xor_v2<P>(x, w, y);                                                    \
}

DEFINE_PDL_SPLIT(pdl_split_16, 16)
DEFINE_PDL_SPLIT(pdl_split_8, 8)
DEFINE_PDL_SPLIT(pdl_split_4, 4)
DEFINE_PDL_SPLIT(pdl_split_2, 2)
DEFINE_PDL_SPLIT(pdl_split_1, 1)


extern "C" __global__ __launch_bounds__(128, 8) void wide_row_v2(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    int batch) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col0 = tid * 16;
    const int col1 = col0 + 2048;
    const size_t row_off = (size_t)row * 4096;

    const Vec w0 = load_w(w + col0);
    const Vec w1 = load_w(w + col1);
    const Vec x0 = load_x_large(x + row_off + col0);
    const Vec x1 = load_x_large(x + row_off + col1);

    const int future = row + 1024;
    if (tid == 0 && future < batch) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :: "l"(x + (size_t)future * 4096), "r"(8192) : "memory");
    }

    U64 even = 0;
    U64 odd = 0;
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const U64 v0 = widen(x0.x[k]);
        const U64 v1 = widen(x0.x[k + 1]);
        even = fma_pairs(v0, v0, even);
        odd = fma_pairs(v1, v1, odd);
    }
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const U64 v0 = widen(x1.x[k]);
        const U64 v1 = widen(x1.x[k + 1]);
        even = fma_pairs(v0, v0, even);
        odd = fma_pairs(v1, v1, odd);
    }

    float sum = horizontal(add_pairs(even, odd));
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, delta);
    }

    __shared__ __align__(16) float ws[4];
    if ((tid & 31) == 0) {
        ws[tid >> 5] = sum;
    }
    __syncthreads();

    const U32 smem_addr = static_cast<U32>(__cvta_generic_to_shared(ws));
    float p0, p1, p2, p3;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3)
                 : "r"(smem_addr));
    const float total = (p0 + p1) + (p2 + p3);
    const U64 scale = make_scale(total);

    Vec out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        out.x[k] = pack(mul_pairs(mul_pairs(widen(x0.x[k]), scale), widen(w0.x[k])));
    }
    store_y(y + row_off + col0, out);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        out.x[k] = pack(mul_pairs(mul_pairs(widen(x1.x[k]), scale), widen(w1.x[k])));
    }
    store_y(y + row_off + col1, out);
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
    program = _checked(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm_4096_v2.cu", 0, [], []))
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
    pdl_split_16 = _checked(driver.cuModuleGetFunction(module, b"pdl_split_16"))
    pdl_split_8 = _checked(driver.cuModuleGetFunction(module, b"pdl_split_8"))
    pdl_split_4 = _checked(driver.cuModuleGetFunction(module, b"pdl_split_4"))
    pdl_split_2 = _checked(driver.cuModuleGetFunction(module, b"pdl_split_2"))
    pdl_split_1 = _checked(driver.cuModuleGetFunction(module, b"pdl_split_1"))
    wide_row_v2 = _checked(driver.cuModuleGetFunction(module, b"wide_row_v2"))
    return module, pdl_split_16, pdl_split_8, pdl_split_4, pdl_split_2, pdl_split_1, wide_row_v2


@lru_cache(maxsize=None)
def _pdl_launch_config():
    attr = driver.CUlaunchAttribute()
    attr.id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attr.value.programmaticStreamSerializationAllowed = 1
    attrs = [attr]
    config = driver.CUlaunchConfig()
    config.gridDimY = 1
    config.gridDimZ = 1
    config.blockDimX = 256
    config.blockDimY = 1
    config.blockDimZ = 1
    config.sharedMemBytes = 0
    config.attrs = attrs
    config.numAttrs = 1
    return config, attrs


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
    pointers = tuple(t.data_ptr() for t in tensors)
    if (capability[0] != 10 or any(p % 32 for p in pointers)
            or not all(t.is_contiguous() for t in tensors)):
        _rmsnorm[(batch,)](*tensors, *hidden_states.stride(), weight.stride(0),
                           *output.stride(), num_warps=4)
        return

    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        context = _checked(driver.cuCtxGetCurrent())
        _, k_s16, k_s8, k_s4, k_s2, k_s1, k_wide = _compile(*capability, int(context))
        if batch <= 256:
            if batch <= 7:
                kernel, parts = k_s16, 16
            elif batch <= 16:
                kernel, parts = k_s8, 8
            elif batch <= 37:
                kernel, parts = k_s4, 4
            elif batch <= 79:
                kernel, parts = k_s2, 2
            else:
                kernel, parts = k_s1, 1
            config, _ = _pdl_launch_config()
            config.gridDimX = batch * parts
            config.hStream = stream
            _checked(driver.cuLaunchKernelEx(config, kernel, (pointers, _PTR3_TYPES), 0))
        else:
            args = ((*pointers, batch), _PTR3_INT_TYPES)
            _checked(driver.cuLaunchKernel(k_wide, batch, 1, 1, 128, 1, 1, 0, stream, args, 0))
