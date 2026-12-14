# SPDX-License-Identifier: Apache-2.0
#
# Pure-CUDA (NVRTC) BF16 RMSNorm (H=512, eps=1e-6) — Gen3 v3 (D1.9 + D2.9).
# Adapted from FlashInfer-bench 022_rmsnorm_h512 & 023_rmsnorm_h1536 pure-CUDA architecture
# and QianQu's CompoundingKernel-Explorer FlashInfer/022_rmsnorm_h512/src/main.py.

"""Standalone BF16 RMSNorm (hidden_size=512, eps=1e-6) with pure-NVRTC CUDA and DPS entry point."""

from ctypes import c_int, c_int64, c_void_p
from functools import lru_cache

import torch
from cuda.bindings import driver, nvrtc

_CUDA = r"""
using U16 = unsigned short;
using U32 = unsigned int;
using U64 = unsigned long long;

__device__ __forceinline__ float rsqrt_fast(float x) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000

struct Vec8 { U32 x[8]; };
struct Vec4 { U32 x[4]; };

__device__ __forceinline__ float sumsq_bf16x2_mixed(U32 w, float acc) {
  asm("{\n.reg .b16 h0, h1;\nmov.b32 {h0, h1}, %1;\n"
      "fma.rn.f32.bf16 %0, h0, h0, %0;\nfma.rn.f32.bf16 %0, h1, h1, %0;\n}\n"
      : "+f"(acc) : "r"(w));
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
  asm("{\n.reg .b16 x0, x1, w0, w1;\n.reg .f32 p0, p1, z;\n.reg .b64 pv, y;\n"
      "mov.f32 z, 0F00000000;\nmov.b32 {x0, x1}, %1;\nmov.b32 {w0, w1}, %2;\n"
      "fma.rn.f32.bf16 p0, x0, w0, z;\nfma.rn.f32.bf16 p1, x1, w1, z;\n"
      "mov.b64 pv, {p0, p1};\nmul.rn.f32x2 y, pv, %3;\n"
      "mov.b64 {p0, p1}, y;\ncvt.rn.bf16x2.f32 %0, p1, p0;\n}\n"
      : "=r"(out) : "r"(xw), "r"(ww), "l"(scale));
  return out;
}

__device__ __forceinline__ Vec8 ld256_plain(const U16* p) {
  Vec8 v;
  asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                 "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7]) : "l"(p));
  return v;
}

__device__ __forceinline__ Vec8 ld256_l2_256b(const U16* p) {
  Vec8 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                 "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7]) : "l"(p));
  return v;
}

__device__ __forceinline__ void st256_plain(U16* p, const Vec8& v) {
  asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "l"(p), "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                  "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7]) : "memory");
}

__device__ __forceinline__ void norm_store_row8(Vec8& cur, const Vec8& wv, U16* yp) {
  float inv = rsqrt_fast(warp_sum(sumsq_mixed<8>(cur.x)) * (1.0f / 512.0f) + 1.0e-6f);
  U64 scale;
  asm("mov.b64 %0, {%1, %1};" : "=l"(scale) : "r"(__float_as_uint(inv)));
  #pragma unroll
  for (int i = 0; i < 8; ++i) cur.x[i] = norm_word_mixed(cur.x[i], wv.x[i], scale);
  st256_plain(yp, cur);
}

// 2-warp split + full-range UBLKPF.L2 + 100 KiB 1-CTA/SM spread Small (B <= 64, disjoint)
extern "C" __global__ __launch_bounds__(64)
void small_2warp_split_ublkpf_spread(
    const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y,
    int rows, int pf_ctas) {
  const int blk = blockIdx.x;
  const int tid = threadIdx.x;
  if (blk < pf_ctas) {
    if (tid == 0) {
      if (pf_ctas == rows) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 1024;" :: "l"(x + (size_t)blk * 512));
      } else {
        int r0 = (blk * rows) >> 4;
        int r1 = ((blk + 1) * rows) >> 4;
        U32 nbytes = (U32)(r1 - r0) * 1024u;
        if (nbytes > 0u) {
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                       :: "l"(x + (size_t)r0 * 512), "r"(nbytes));
        }
      }
      if (blk == 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], 1024;" :: "l"(w));
    }
    return;
  }
  const int cblk = blk - pf_ctas;
  const bool hi = cblk >= rows;
  const int row = cblk - (hi ? rows : 0);
  const int col = tid * 8;
  const bool owns = (tid >= 32) == hi;
  Vec4 wv;
  if (owns) {
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(wv.x[0]), "=r"(wv.x[1]), "=r"(wv.x[2]), "=r"(wv.x[3]) : "l"(w + col));
  }
  Vec4 xv;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(xv.x[0]), "=r"(xv.x[1]), "=r"(xv.x[2]), "=r"(xv.x[3])
               : "l"(x + (size_t)row * 512 + col));
  float s = warp_sum(sumsq_mixed<4>(xv.x));
  __shared__ float sm[2];
  if ((tid & 31) == 0) sm[tid >> 5] = s;
  __syncthreads();
  if (owns) {
    float inv = rsqrt_fast((sm[0] + sm[1]) * (1.0f / 512.0f) + 1.0e-6f);
    U64 scale;
    asm("mov.b64 %0, {%1, %1};" : "=l"(scale) : "r"(__float_as_uint(inv)));
    #pragma unroll
    for (int i = 0; i < 4; ++i) xv.x[i] = norm_word_mixed(xv.x[i], wv.x[i], scale);
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(y + (size_t)row * 512 + col),
                    "r"(xv.x[0]), "r"(xv.x[1]), "r"(xv.x[2]), "r"(xv.x[3]) : "memory");
  }
}

// 4-warp x 2-row named-barrier Medium (grid=(B+1)/2, block=256, v2.u32)
extern "C" __global__ __launch_bounds__(256)
void med_4warp_2row_namedbar(
    const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y, int batch) {
  const int tid = threadIdx.x;
  const int sub = tid >> 7;
  const int ltid = tid & 127;
  const int row = blockIdx.x * 2 + sub;
  if (row >= batch) return;
  const int col = ltid * 4;
  const size_t off = (size_t)row * 512 + col;
  U32 xv[2], wv[2];
  asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(xv[0]), "=r"(xv[1]) : "l"(x + off));
  asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(wv[0]), "=r"(wv[1]) : "l"(w + col));
  float s = warp_sum(sumsq_mixed<2>(xv));
  __shared__ float sm[8];
  const int base = sub << 2;
  if ((ltid & 31) == 0) sm[base + (ltid >> 5)] = s;
  if (sub == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
  else asm volatile("bar.sync 2, 128;" ::: "memory");
  float total = (sm[base] + sm[base + 1]) + (sm[base + 2] + sm[base + 3]);
  float inv = rsqrt_fast(total * (1.0f / 512.0f) + 1.0e-6f);
  U64 scale;
  asm("mov.b64 %0, {%1, %1};" : "=l"(scale) : "r"(__float_as_uint(inv)));
  xv[0] = norm_word_mixed(xv[0], wv[0], scale);
  xv[1] = norm_word_mixed(xv[1], wv[1], scale);
  asm volatile("st.global.v2.u32 [%0], {%1,%2};"
               :: "l"(y + off), "r"(xv[0]), "r"(xv[1]) : "memory");
}

// Persistent 40w/SM cur/nxt 2-row SW pipeline + L1::no_allocate.L2::256B + plain STG Large
extern "C" __global__ __launch_bounds__(128, 10)
void large_persist_pipe48_l2_256b(
    const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y, int batch) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = lane * 16;
  const int stride = gridDim.x * 4;
  int r = blockIdx.x * 4 + warp;
  if (r >= batch) return;
  Vec8 wv = ld256_plain(w + col);
  Vec8 cur = ld256_l2_256b(x + (size_t)r * 512 + col);
  #pragma unroll 1
  for (; r + stride < batch; r += stride) {
    Vec8 nxt = ld256_l2_256b(x + (size_t)(r + stride) * 512 + col);
    norm_store_row8(cur, wv, y + (size_t)r * 512 + col);
    cur = nxt;
  }
  norm_store_row8(cur, wv, y + (size_t)r * 512 + col);
}

#endif

extern "C" __global__ __launch_bounds__(32)
void fallback_strided(
    const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y,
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
  float inv = rsqrt_fast(warp_sum(sq) * (1.0f / 512.0f) + 1.0e-6f);
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    int c = lane + i * 32;
    float wf = __int_as_float((U32)wv[i] << 16);
    U16 ob;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(ob) : "f"((xv[i] * inv) * wf));
    y[row * ys0 + (long long)c * ys1] = ob;
  }
}
"""

_ARGS_3PTR_INT = (c_void_p, c_void_p, c_void_p, c_int)
_ARGS_3PTR_2INT = (c_void_p, c_void_p, c_void_p, c_int, c_int)
_ARGS_FALLBACK = (c_void_p, c_void_p, c_void_p, c_int64, c_int64, c_int64, c_int64, c_int64)


def _checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"CUDA operation failed with {code}")
    return values[0] if len(values) == 1 else values


@lru_cache(maxsize=None)
def _sm_count(device_idx: int) -> int:
    return torch.cuda.get_device_properties(device_idx).multi_processor_count


@lru_cache(maxsize=None)
def _compile(major: int, minor: int, context: int):
    prog = _checked(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm_h512_gen3_v3.cu", 0, [], []))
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
    fb_k = _checked(driver.cuModuleGetFunction(mod, b"fallback_strided"))
    small_smem = 0
    if major >= 10:
        sm_k = _checked(driver.cuModuleGetFunction(mod, b"small_2warp_split_ublkpf_spread"))
        md_k = _checked(driver.cuModuleGetFunction(mod, b"med_4warp_2row_namedbar"))
        lg_k = _checked(driver.cuModuleGetFunction(mod, b"large_persist_pipe48_l2_256b"))
        dev = _checked(driver.cuCtxGetDevice())
        optin = int(_checked(driver.cuDeviceGetAttribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev
        )))
        small_smem = min(102400, max(0, optin - 1024))
        if small_smem > 0:
            fa = driver.CUfunction_attribute
            _checked(driver.cuFuncSetAttribute(sm_k, fa.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, small_smem))
            _checked(driver.cuFuncSetAttribute(sm_k, fa.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100))
    else:
        sm_k = md_k = lg_k = None
    return mod, sm_k, md_k, lg_k, fb_k, small_smem


def _torch_fallback(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> None:
    xf = x.float()
    y.copy_(((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * w.float()).to(y.dtype))


def run(hidden_states, weight, output):
    """Compute BF16 RMSNorm (hidden_size=512, eps=1e-6) into pre-allocated output."""
    if hidden_states.ndim >= 1 and int(hidden_states.shape[0]) == 0:
        return
    x, w, y = hidden_states, weight, output
    device = y.device
    if not (
        x.is_cuda and w.is_cuda and y.is_cuda and x.device == device and w.device == device
        and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and y.dtype == torch.bfloat16
        and x.ndim == 2 and w.ndim == 1 and y.ndim == 2
        and x.shape[1] == 512 and w.shape[0] == 512 and y.shape == x.shape
    ):
        _torch_fallback(x, w, y)
        return

    batch = int(x.shape[0])
    xp, wp, yp = x.data_ptr(), w.data_ptr(), y.data_ptr()

    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        ctx = int(_checked(driver.cuCtxGetCurrent()))
        major, minor = torch.cuda.get_device_capability(device)
        _, sm_k, md_k, lg_k, fb_k, small_smem = _compile(major, minor, ctx)

        if not (
            major >= 10 and x.is_contiguous() and w.is_contiguous() and y.is_contiguous()
            and ((xp | wp | yp) & 31) == 0
        ):
            fb_args = ((xp, wp, yp, x.stride(0), x.stride(1), w.stride(0), y.stride(0), y.stride(1)), _ARGS_FALLBACK)
            _checked(driver.cuLaunchKernel(fb_k, batch, 1, 1, 32, 1, 1, 0, stream, fb_args, 0))
            return

        x_bytes = batch << 10
        y_x_disjoint = (yp >= xp + x_bytes) or (xp >= yp + x_bytes)
        y_w_disjoint = (yp >= wp + 1024) or (wp >= yp + x_bytes)
        if not (y_w_disjoint and (y_x_disjoint or xp == yp)):
            _torch_fallback(x, w, y)
            return

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        sm_count = _sm_count(dev_idx)

        if batch <= 64 and y_x_disjoint:
            pf_ctas = batch if batch <= 32 else 16
            kernel, grid_x, threads = sm_k, pf_ctas + 2 * batch, 64
            shared_mem = small_smem if grid_x <= sm_count else 0
            args = ((xp, wp, yp, batch, pf_ctas), _ARGS_3PTR_2INT)
        elif batch <= 1024:
            kernel, grid_x, threads, shared_mem = md_k, (batch + 1) // 2, 256, 0
            args = ((xp, wp, yp, batch), _ARGS_3PTR_INT)
        else:
            kernel, grid_x, threads, shared_mem = lg_k, min(sm_count * 10, (batch + 3) // 4), 128, 0
            args = ((xp, wp, yp, batch), _ARGS_3PTR_INT)

        _checked(driver.cuLaunchKernel(kernel, grid_x, 1, 1, threads, 1, 1, shared_mem, stream, args, 0))
