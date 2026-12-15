# SPDX-License-Identifier: Apache-2.0
#
# Pure-CUDA (NVRTC) BF16 RMSNorm (H=512, eps=1e-6) — Gen4 v3 (Decisions D1.12 + D2.12).
# Attributions:
# - Warp-per-row 256-bit BF16 memory ownership & L2 bulk prefetch adapted from
#   QianQu/CompoundingKernel-Explorer (FlashInfer/022_rmsnorm_h512 & 025_rmsnorm_h4096, Apache-2.0).
# - Pure-NVRTC cuda.bindings compilation, cuLaunchKernelEx LOAD_BALANCING + PREFERRED_CLUSTER + PDL,
#   prefetch-before-griddepcontrol.wait, mixed fma.rn.f32.bf16 / f32x2, .L1::no_allocate.L2::256B,
#   and st.global.L1::no_allocate.L2::evict_last.v8.u32 following RSI-Kernel-Tune kernel designs.

"""Standalone BF16 RMSNorm (hidden_size=512, eps=1e-6) with pure-NVRTC CUDA and DPS entry point."""

from ctypes import c_int, c_int64, c_void_p
from functools import lru_cache

import torch
from cuda.bindings import driver, nvrtc

_CUDA = r"""
#define DI __device__ __forceinline__
using U16 = unsigned short;
using U32 = unsigned int;
using U64 = unsigned long long;

DI float rsqrt_fast(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

DI float warp_sum(float v) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000

struct Vec8 { U32 x[8]; };

DI float sumsq_bf16x2(U32 w, float acc) {
  asm("{\n.reg .b16 h0, h1;\nmov.b32 {h0, h1}, %1;\n"
      "fma.rn.f32.bf16 %0, h0, h0, %0;\nfma.rn.f32.bf16 %0, h1, h1, %0;\n}\n"
      : "+f"(acc) : "r"(w));
  return acc;
}

DI float sumsq8(const U32* v) {
  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; i += 2) {
    a0 = sumsq_bf16x2(v[i], a0);
    a1 = sumsq_bf16x2(v[i + 1], a1);
  }
  return a0 + a1;
}

DI U32 norm_word(U32 xw, U32 ww, U64 sc) {
  U32 out;
  asm("{\n.reg .b16 x0, x1, w0, w1;\n.reg .f32 p0, p1, z;\n.reg .b64 pv, y;\n"
      "mov.f32 z, 0F00000000;\nmov.b32 {x0, x1}, %1;\nmov.b32 {w0, w1}, %2;\n"
      "fma.rn.f32.bf16 p0, x0, w0, z;\nfma.rn.f32.bf16 p1, x1, w1, z;\n"
      "mov.b64 pv, {p0, p1};\nmul.rn.f32x2 y, pv, %3;\n"
      "mov.b64 {p0, p1}, y;\ncvt.rn.bf16x2.f32 %0, p1, p0;\n}\n"
      : "=r"(out) : "r"(xw), "r"(ww), "l"(sc));
  return out;
}

DI U64 pack_inv(float inv) {
  U64 sc;
  asm("mov.b64 %0, {%1, %1};" : "=l"(sc) : "r"(__float_as_uint(inv)));
  return sc;
}

DI void ublkpf(const U16* p, U32 nb) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(nb));
}

DI U64 pdl_wait() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  U64 dep = 0;
  asm volatile("griddepcontrol.wait; mov.u64 %0, 0;" : "=l"(dep) :: "memory");
  return dep;
}

#define LD8(FN, OP) DI Vec8 FN(const U16* p) { Vec8 v; \
  asm volatile(OP " {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" \
    : "=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3]), \
      "=r"(v.x[4]),"=r"(v.x[5]),"=r"(v.x[6]),"=r"(v.x[7]) : "l"(p)); return v; }

#define ST8(FN, OP) DI void FN(U16* p, const Vec8& v) { \
  asm volatile(OP " [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" \
    :: "l"(p),"r"(v.x[0]),"r"(v.x[1]),"r"(v.x[2]),"r"(v.x[3]), \
       "r"(v.x[4]),"r"(v.x[5]),"r"(v.x[6]),"r"(v.x[7]) : "memory"); }

LD8(ld256, "ld.global.v8.u32")
LD8(ld256_na, "ld.global.L1::no_allocate.L2::256B.v8.u32")
LD8(ld256_w_el, "ld.global.nc.L1::evict_last.v8.u32")
ST8(st256, "st.global.v8.u32")
ST8(st256_l2el, "st.global.L1::no_allocate.L2::evict_last.v8.u32")

DI void norm_store_l2el(Vec8 xv, const Vec8& wv, U16* dst) {
  U64 sc = pack_inv(rsqrt_fast(warp_sum(sumsq8(xv.x)) * (1.0f / 512.0f) + 1.0e-6f));
  #pragma unroll
  for (int i = 0; i < 8; ++i) xv.x[i] = norm_word(xv.x[i], wv.x[i], sc);
  st256_l2el(dst, xv);
}

extern "C" __global__ __launch_bounds__(32)
void small_1warp_4way_pdl(const U16* __restrict__ x, const U16* __restrict__ w,
                          U16* __restrict__ y, int rows, int parts) {
  const int shard = blockIdx.x / rows;
  const int row = blockIdx.x - shard * rows;
  const int lane = threadIdx.x;
  const int col = lane * 16;
  const bool owns = (parts == 4) ? ((lane >> 3) == shard) : ((lane >> 4) == shard);
  if (shard == 0 && lane == 0) {
    ublkpf(x + (size_t)row * 512, 1024u);
    if (row == 0) ublkpf(w, 1024u);
  }
  const U64 dep = pdl_wait();
  Vec8 wv;
  if (owns) wv = ld256(w + dep + col);
  const size_t off = (size_t)row * 512 + col;
  Vec8 xv = ld256(x + dep + off);
  float s = warp_sum(sumsq8(xv.x));
  if (owns) {
    U64 sc = pack_inv(rsqrt_fast(s * (1.0f / 512.0f) + 1.0e-6f));
    #pragma unroll
    for (int i = 0; i < 8; ++i) xv.x[i] = norm_word(xv.x[i], wv.x[i], sc);
    st256(y + off, xv);
  }
}

extern "C" __global__ __launch_bounds__(128)
void med_1wave_4warp_v8_pdl(const U16* __restrict__ x, const U16* __restrict__ w,
                            U16* __restrict__ y, int batch) {
  const int base = blockIdx.x * 4;
  if (threadIdx.x == 0) {
    const int rem = batch - base;
    if (rem > 0) ublkpf(x + (size_t)base * 512, (U32)(rem < 4 ? rem : 4) * 1024u);
    if (blockIdx.x == 0) ublkpf(w, 1024u);
  }
  const U64 dep = pdl_wait();
  const int row = base + (threadIdx.x >> 5);
  if (row >= batch) return;
  const int col = (threadIdx.x & 31) * 16;
  const size_t off = (size_t)row * 512 + col;
  norm_store_l2el(ld256_na(x + dep + off), ld256_w_el(w + dep + col), y + off);
}

extern "C" __global__ __launch_bounds__(128, 10)
void large_direct_4warp_2row_pdl(const U16* __restrict__ x, const U16* __restrict__ w,
                                 U16* __restrict__ y, int batch, int pf_rows) {
  const int base = blockIdx.x * 8;
  if (threadIdx.x == 0) {
    const int rem = batch - base;
    if (rem > 0) ublkpf(x + (size_t)base * 512, (U32)(rem < 8 ? rem : 8) * 1024u);
    if (blockIdx.x == 0) ublkpf(w, 1024u);
    const int fut = base + pf_rows;
    if (fut + 8 <= batch) ublkpf(x + (size_t)fut * 512, 8192u);
  }
  const U64 dep = pdl_wait();
  const int warp = threadIdx.x >> 5;
  const int col = (threadIdx.x & 31) * 16;
  const int r0 = base + warp;
  const int r1 = r0 + 4;
  if (r0 >= batch) return;
  const Vec8 wv = ld256_w_el(w + dep + col);
  const size_t off0 = (size_t)r0 * 512 + col;
  Vec8 x0 = ld256_na(x + dep + off0);
  if (r1 < batch) {
    const size_t off1 = (size_t)r1 * 512 + col;
    Vec8 x1 = ld256_na(x + dep + off1);
    norm_store_l2el(x0, wv, y + off0);
    norm_store_l2el(x1, wv, y + off1);
  } else {
    norm_store_l2el(x0, wv, y + off0);
  }
}

#endif

extern "C" __global__ __launch_bounds__(32)
void fallback_strided(const U16* __restrict__ x, const U16* __restrict__ w, U16* __restrict__ y,
                      long long xs0, long long xs1, long long ws0, long long ys0, long long ys1) {
  const int lane = threadIdx.x;
  const long long row = blockIdx.x;
  float xv[16], sq = 0.0f;
  U16 wv[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    int c = lane + i * 32;
    wv[i] = w[(long long)c * ws0];
    float xf = __int_as_float((U32)x[row * xs0 + (long long)c * xs1] << 16);
    xv[i] = xf;
    sq = fmaf(xf, xf, sq);
  }
  float inv = rsqrt_fast(warp_sum(sq) * (1.0f / 512.0f) + 1.0e-6f);
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    int c = lane + i * 32;
    U16 ob;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(ob) : "f"((xv[i] * inv) * __int_as_float((U32)wv[i] << 16)));
    y[row * ys0 + (long long)c * ys1] = ob;
  }
}
"""

_ARGS_3I = (c_void_p, c_void_p, c_void_p, c_int)
_ARGS_3_2I = (c_void_p, c_void_p, c_void_p, c_int, c_int)
_ARGS_FB = (c_void_p, c_void_p, c_void_p, c_int64, c_int64, c_int64, c_int64, c_int64)


def _checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"CUDA operation failed with {code}")
    return values[0] if len(values) == 1 else values


@lru_cache(maxsize=None)
def _sm_count(device_idx: int) -> int:
    return int(torch.cuda.get_device_properties(device_idx).multi_processor_count)


@lru_cache(maxsize=None)
def _lcfg(block_dim: int, load_balance: bool, pref: int):
    ids = driver.CUlaunchAttributeID
    attrs = []
    if load_balance:
        a0, a1 = driver.CUlaunchAttribute(), driver.CUlaunchAttribute()
        a0.id = ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a0.value.clusterDim.x = a0.value.clusterDim.y = a0.value.clusterDim.z = 1
        a1.id = ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
        a1.value.clusterSchedulingPolicyPreference = (
            driver.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
        )
        attrs.extend((a0, a1))
        if pref > 1:
            a2 = driver.CUlaunchAttribute()
            a2.id = ids.CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
            a2.value.preferredClusterDim.x = pref
            a2.value.preferredClusterDim.y = a2.value.preferredClusterDim.z = 1
            attrs.append(a2)
    ap = driver.CUlaunchAttribute()
    ap.id = ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    ap.value.programmaticStreamSerializationAllowed = 1
    attrs.append(ap)
    cfg = driver.CUlaunchConfig()
    cfg.gridDimY = cfg.gridDimZ = cfg.blockDimY = cfg.blockDimZ = 1
    cfg.blockDimX, cfg.sharedMemBytes, cfg.attrs, cfg.numAttrs = block_dim, 0, attrs, len(attrs)
    return cfg, attrs


@lru_cache(maxsize=None)
def _compile(major: int, minor: int, context: int):
    prog = _checked(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm_h512_gen4_v3.cu", 0, [], []))
    try:
        flags = [
            f"--gpu-architecture=sm_{major}{minor}".encode(),
            b"--std=c++17", b"-ftz=true", b"-prec-div=false", b"-prec-sqrt=false",
        ]
        if int(nvrtc.nvrtcCompileProgram(prog, len(flags), flags)[0]):
            log = bytearray(_checked(nvrtc.nvrtcGetProgramLogSize(prog)))
            _checked(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode(errors="replace").strip("\x00"))
        cubin = bytearray(_checked(nvrtc.nvrtcGetCUBINSize(prog)))
        _checked(nvrtc.nvrtcGetCUBIN(prog, cubin))
    finally:
        _checked(nvrtc.nvrtcDestroyProgram(prog))
    mod = _checked(driver.cuModuleLoadData(cubin))
    gf = lambda n: _checked(driver.cuModuleGetFunction(mod, n))
    fb_k = gf(b"fallback_strided")
    if major >= 10:
        sk, mk, lk = gf(b"small_1warp_4way_pdl"), gf(b"med_1wave_4warp_v8_pdl"), gf(b"large_direct_4warp_2row_pdl")
    else:
        sk = mk = lk = None
    return mod, sk, mk, lk, fb_k


def _torch_fallback(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> None:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y.copy_(((xf * inv) * w.to(device=xf.device, dtype=torch.float32)).to(y.dtype))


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
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        sm_count = _sm_count(dev_idx)
        _, small_k, med_k, large_k, fb_k = _compile(major, minor, ctx)

        if not (major >= 10 and x.is_contiguous() and w.is_contiguous() and y.is_contiguous() and ((xp | wp | yp) & 31) == 0):
            fb_args = ((xp, wp, yp, x.stride(0), x.stride(1), w.stride(0), y.stride(0), y.stride(1)), _ARGS_FB)
            _checked(driver.cuLaunchKernel(fb_k, batch, 1, 1, 32, 1, 1, 0, stream, fb_args, 0))
            return

        xb = batch << 10
        y_x_disjoint = (yp >= xp + xb) or (xp >= yp + xb)
        y_w_disjoint = (yp >= wp + 1024) or (wp >= yp + xb)
        if not (y_w_disjoint and (y_x_disjoint or xp == yp)):
            _torch_fallback(x, w, y)
            return

        if batch <= 64 and y_x_disjoint:
            parts = 4 if batch <= 32 else 2
            blocks = parts * batch
            pref = 8 if blocks % 8 == 0 else (4 if blocks % 4 == 0 else 2)
            cfg, _ = _lcfg(32, True, pref)
            cfg.gridDimX, cfg.hStream = blocks, stream
            _checked(driver.cuLaunchKernelEx(cfg, small_k, ((xp, wp, yp, batch, parts), _ARGS_3_2I), 0))
        elif batch <= 1024:
            cfg, _ = _lcfg(128, True, 1)
            cfg.gridDimX, cfg.hStream = (batch + 3) // 4, stream
            _checked(driver.cuLaunchKernelEx(cfg, med_k, ((xp, wp, yp, batch), _ARGS_3I), 0))
        else:
            cfg, _ = _lcfg(128, False, 1)
            cfg.gridDimX, cfg.hStream = (batch + 7) // 8, stream
            _checked(driver.cuLaunchKernelEx(cfg, large_k, ((xp, wp, yp, batch, sm_count * 16), _ARGS_3_2I), 0))
