# SPDX-License-Identifier: Apache-2.0
"""Destination-passing BF16 RMSNorm for hidden size 2048 (gen9_v1, NVRTC).

Single-CTA TMA-prefetched 256T split-CTA reductions, zero-sync 8-row SMEM-W
256T large-batch engine, BF16 FMA square accumulation, and asymmetric L2
eviction policy informed by QianQu's CompoundingKernel Explorer
(FlashInfer/024_rmsnorm_h2048) and RSI-Kernel-Tune's 025_rmsnorm_h4096.
"""

from ctypes import c_int, c_int64, c_void_p
from functools import lru_cache

import torch
from cuda.bindings import driver, nvrtc

_CUDA = r"""
#define DI __device__ __forceinline__
using U16 = unsigned short;
using U32 = unsigned int;
using U64 = unsigned long long;
using I64 = long long;
using CU = const U16* __restrict__;

struct __align__(16) V4 { U32 x[4]; };
struct V8 { U32 x[8]; };

constexpr int kH = 2048;
constexpr float kInvH = 0.00048828125f, kEps = 1e-6f;

DI float bf2f(U16 u) { return __uint_as_float(((U32)u) << 16); }
DI U16 f2bf(float v) { U16 o; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(v)); return o; }
DI U32 f2x2(float lo, float hi) { U32 o; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(o) : "f"(hi), "f"(lo)); return o; }
DI float rsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

DI float shfl5(float v) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}

DI float sum4(const float* ws) {
  const U32 a = (U32)(__cvta_generic_to_shared(ws));
  float s0, s1, s2, s3;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(s0), "=f"(s1), "=f"(s2), "=f"(s3) : "r"(a) : "memory");
  return (s0 + s1) + (s2 + s3);
}

DI float sum8(const float* ws) { return sum4(ws) + sum4(ws + 4); }

#define LD4_OP(FN, MOD) \
DI V4 FN(const U16* s) { \
  V4 v; \
  asm volatile("ld.global.nc" MOD ".v4.u32 {%0,%1,%2,%3}, [%4];" \
               : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]) : "l"(s)); \
  return v; \
}

#define ST4_OP(FN, MOD) \
DI void FN(U16* d, const V4& v) { \
  asm volatile("st.global" MOD ".v4.u32 [%0], {%1,%2,%3,%4};" \
               :: "l"(d), "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]) : "memory"); \
}

LD4_OP(ld_v4, "")
ST4_OP(st_v4, "")

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
DI U64 pair(U32 lo, U32 hi) { U64 p; asm("mov.b64 %0, {%1,%2};" : "=l"(p) : "r"(lo), "r"(hi)); return p; }
DI U64 widen(U32 v) { return pair(v << 16, v & 0xffff0000u); }
DI U64 mul2(U64 a, U64 b) { U64 p; asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(p) : "l"(a), "l"(b)); return p; }
DI U32 pack(U64 p) { float lo, hi; asm("mov.b64 {%0,%1}, %2;" : "=f"(lo), "=f"(hi) : "l"(p)); return f2x2(lo, hi); }

DI float acc_sq(float a, U32 w) {
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1;"
      " fma.rn.f32.bf16 %0, lo, lo, %0;"
      " fma.rn.f32.bf16 %0, hi, hi, %0; }"
      : "+f"(a) : "r"(w));
  return a;
}

DI float acc4(const V4& v) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  a0 = acc_sq(a0, v.x[0]); a1 = acc_sq(a1, v.x[1]);
  a2 = acc_sq(a2, v.x[2]); a3 = acc_sq(a3, v.x[3]);
  return (a0 + a1) + (a2 + a3);
}

DI void acc8_into(const V8& v, float& a0, float& a1, float& a2, float& a3) {
  #pragma unroll
  for (int k = 0; k < 8; k += 4) {
    a0 = acc_sq(a0, v.x[k]);     a1 = acc_sq(a1, v.x[k + 1]);
    a2 = acc_sq(a2, v.x[k + 2]); a3 = acc_sq(a3, v.x[k + 3]);
  }
}

DI U64 make_scale(float sum) {
  const U32 b = __float_as_uint(rsq(sum * kInvH + kEps));
  return pair(b, b);
}

LD4_OP(ld_w4, ".L1::evict_last")
LD4_OP(ld_x4_256b, ".L2::256B")
ST4_OP(st_y4_na, ".L1::no_allocate")

DI V8 ld_x8_stream(const U16* s) {
  V8 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
                 "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7]) : "l"(s));
  return v;
}

DI void st_y8_keep(U16* d, const V8& v) {
  asm volatile("st.global.L1::no_allocate.L2::evict_last.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "l"(d), "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                  "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7]) : "memory");
}

DI void pref_l2(const U16* p, U32 bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}

DI V4 norm4(const V4& xv, const V4& wv, U64 sc) {
  V4 o;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const U64 p = mul2(widen(xv.x[k]), sc);
    o.x[k] = pack(mul2(p, widen(wv.x[k])));
  }
  return o;
}

DI V8 norm8_w4(const V8& xv, const V4& wl, const V4& wh, U64 sc) {
  V8 o;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const U64 p0 = mul2(widen(xv.x[k]), sc);
    o.x[k] = pack(mul2(p0, widen(wl.x[k])));
    const U64 p1 = mul2(widen(xv.x[k + 4]), sc);
    o.x[k + 4] = pack(mul2(p1, widen(wh.x[k])));
  }
  return o;
}

template <int P>
DI void s256_pref_body(CU x, CU w, U16* __restrict__ y, int B) {
  const int blk = blockIdx.x, tid = threadIdx.x;
  if (blk == 0) {
    if (tid < B) pref_l2(x + (size_t)tid * kH, 4096u);
    else if (tid == B) pref_l2(w, 4096u);
    return;
  }
  const int bi = blk - 1;
  const int row = (P == 4) ? (bi >> 2) : ((P == 2) ? (bi >> 1) : bi);
  const int part = (P == 4) ? (bi & 3) : ((P == 2) ? (bi & 1) : 0);
  const bool own = (P == 1) ? true : ((P == 2) ? ((tid >> 7) == part) : ((tid >> 6) == part));
  const int col = tid * 8;
  const size_t ro = (size_t)row * kH;
  const V4 xv = ld_x4_256b(x + ro + col);
  V4 wv;
  if (own) wv = ld_x4_256b(w + col);
  const float s = shfl5(acc4(xv));
  __shared__ __align__(16) float ws[8];
  if ((tid & 31) == 0) ws[tid >> 5] = s;
  __syncthreads();
  if (!own) return;
  st_y4_na(y + ro + col, norm4(xv, wv, make_scale(sum8(ws))));
}

DI void s256_inplace_body(CU x, CU w, U16* __restrict__ y) {
  const int tid = threadIdx.x, col = tid * 8;
  const size_t ro = (size_t)blockIdx.x * kH;
  const V4 xv = ld_x4_256b(x + ro + col);
  const V4 wv = ld_x4_256b(w + col);
  const float s = shfl5(acc4(xv));
  __shared__ __align__(16) float ws[8];
  if ((tid & 31) == 0) ws[tid >> 5] = s;
  __syncthreads();
  st_y4_na(y + ro + col, norm4(xv, wv, make_scale(sum8(ws))));
}

DI void w256_smem8_body(CU x, CU w, U16* __restrict__ y, int rows) {
  __shared__ __align__(16) V4 sw[8][32];
  const int tid = threadIdx.x, wid = tid >> 5, ln = tid & 31;
  const int br = blockIdx.x * 8, fut = br + 1024;
  if (tid == 0 && fut < rows) {
    int nr = rows - fut;
    if (nr > 8) nr = 8;
    pref_l2(x + (size_t)fut * kH, (U32)nr * 4096u);
  }
  const int wk = wid >> 1, wh = wid & 1;
  sw[wid][ln] = ld_w4(w + wk * 512 + ln * 16 + wh * 8);
  const int raw = br + wid, row = (raw < rows) ? raw : (rows - 1);
  const U16* xr = x + (size_t)row * kH + ln * 16;
  const V8 x0 = ld_x8_stream(xr), x1 = ld_x8_stream(xr + 512);
  const V8 x2 = ld_x8_stream(xr + 1024), x3 = ld_x8_stream(xr + 1536);
  __syncthreads();
  if (raw >= rows) return;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  acc8_into(x0, a0, a1, a2, a3); acc8_into(x1, a0, a1, a2, a3);
  acc8_into(x2, a0, a1, a2, a3); acc8_into(x3, a0, a1, a2, a3);
  const U64 sc = make_scale(shfl5((a0 + a1) + (a2 + a3)));
  U16* yr = y + (size_t)raw * kH + ln * 16;
  st_y8_keep(yr, norm8_w4(x0, sw[0][ln], sw[1][ln], sc));
  st_y8_keep(yr + 512, norm8_w4(x1, sw[2][ln], sw[3][ln], sc));
  st_y8_keep(yr + 1024, norm8_w4(x2, sw[4][ln], sw[5][ln], sc));
  st_y8_keep(yr + 1536, norm8_w4(x3, sw[6][ln], sw[7][ln], sc));
}
#else
template <int P> DI void s256_pref_body(CU, CU, U16* __restrict__, int) {}
DI void s256_inplace_body(CU, CU, U16* __restrict__) {}
DI void w256_smem8_body(CU, CU, U16* __restrict__, int) {}
#endif

extern "C" __global__ __launch_bounds__(256) void rn_p256_4(CU x, CU w, U16* __restrict__ y, int B) { s256_pref_body<4>(x, w, y, B); }
extern "C" __global__ __launch_bounds__(256) void rn_p256_2(CU x, CU w, U16* __restrict__ y, int B) { s256_pref_body<2>(x, w, y, B); }
extern "C" __global__ __launch_bounds__(256) void rn_p256_1(CU x, CU w, U16* __restrict__ y, int B) { s256_pref_body<1>(x, w, y, B); }
extern "C" __global__ __launch_bounds__(256) void rn_s256_inplace(CU x, CU w, U16* __restrict__ y) { s256_inplace_body(x, w, y); }
extern "C" __global__ __launch_bounds__(256, 4) void w256_smem8_keep(CU x, CU w, U16* __restrict__ y, int rows) { w256_smem8_body(x, w, y, rows); }

DI U32 norm_pair_f32(U32 xv, U32 wv, float inv) {
  const float xl = __uint_as_float(xv << 16), xh = __uint_as_float(xv & 0xffff0000u);
  const float wl = __uint_as_float(wv << 16), wh = __uint_as_float(wv & 0xffff0000u);
  return f2x2(__fmul_rn(__fmul_rn(xl, inv), wl), __fmul_rn(__fmul_rn(xh, inv), wh));
}

extern "C" __global__ __launch_bounds__(128) void rmsnorm_a16(
    CU x, CU w, U16* __restrict__ y, I64 rows) {
  const int tid = threadIdx.x, wid = tid >> 5, ln = tid & 31, col = tid * 16;
  __shared__ __align__(16) float ws[4];
  for (I64 r = (I64)blockIdx.x; r < rows; r += (I64)gridDim.x) {
    const size_t off = (size_t)r * kH + col;
    V4 x0 = ld_v4(x + off), x1 = ld_v4(x + off + 8);
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float l0 = __uint_as_float(x0.x[i] << 16), h0 = __uint_as_float(x0.x[i] & 0xffff0000u);
      const float l1 = __uint_as_float(x1.x[i] << 16), h1 = __uint_as_float(x1.x[i] & 0xffff0000u);
      s0 = __fmaf_rn(l0, l0, s0); s1 = __fmaf_rn(h0, h0, s1);
      s0 = __fmaf_rn(l1, l1, s0); s1 = __fmaf_rn(h1, h1, s1);
    }
    const float sum = shfl5(__fadd_rn(s0, s1));
    if (ln == 0) ws[wid] = sum;
    __syncthreads();
    const float inv = rsq(__fmaf_rn(sum4(ws), kInvH, kEps));
    const V4 w0 = ld_v4(w + col), w1 = ld_v4(w + col + 8);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      x0.x[i] = norm_pair_f32(x0.x[i], w0.x[i], inv);
      x1.x[i] = norm_pair_f32(x1.x[i], w1.x[i], inv);
    }
    st_v4(y + off, x0); st_v4(y + off + 8, x1);
    __syncthreads();
  }
}

extern "C" __global__ __launch_bounds__(128) void rmsnorm_strided(
    CU x, CU w, U16* __restrict__ y,
    I64 rows, I64 xs0, I64 xs1, I64 ws0, I64 ys0, I64 ys1) {
  const int tid = threadIdx.x, wid = tid >> 5, ln = tid & 31;
  __shared__ __align__(16) float ws[4];
  for (I64 r = (I64)blockIdx.x; r < rows; r += (I64)gridDim.x) {
    const U16* xr = x + r * xs0;
    U16* yr = y + r * ys0;
    float xv[16], s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const I64 c = (I64)(tid + k * 128);
      xv[k] = bf2f(xr[c * xs1]);
      s = __fmaf_rn(xv[k], xv[k], s);
    }
    const float sum = shfl5(s);
    if (ln == 0) ws[wid] = sum;
    __syncthreads();
    const float inv = rsq(__fmaf_rn(sum4(ws), kInvH, kEps));
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const I64 c = (I64)(tid + k * 128);
      yr[c * ys1] = f2bf(__fmul_rn(__fmul_rn(xv[k], inv), bf2f(w[c * ws0])));
    }
    __syncthreads();
  }
}
"""

_KNAMES = (
    b"rn_p256_4",
    b"rn_p256_2",
    b"rn_p256_1",
    b"rn_s256_inplace",
    b"w256_smem8_keep",
    b"rmsnorm_a16",
    b"rmsnorm_strided",
)
_TP3 = (c_void_p, c_void_p, c_void_p)
_TP3I = (c_void_p, c_void_p, c_void_p, c_int)
_TP3L = (c_void_p, c_void_p, c_void_p, c_int64)
_TSTR = (c_void_p, c_void_p, c_void_p, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64)


def _ck(res):
    code, *vals = res
    if int(code):
        raise RuntimeError(f"CUDA error {code}")
    return vals[0] if len(vals) == 1 else vals


@lru_cache(maxsize=None)
def _load(idx):
    dev = torch.device("cuda", idx)
    with torch.cuda.device(dev):
        maj, min_ = torch.cuda.get_device_capability(dev)
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _ck(driver.cuCtxGetCurrent())
        prog = _ck(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"r024_g9v1.cu", 0, [], []))
        try:
            flags = [
                f"--gpu-architecture=sm_{maj}{min_}".encode(),
                b"--std=c++17",
                b"-ftz=true",
                b"-prec-div=false",
                b"-prec-sqrt=false",
            ]
            if int(nvrtc.nvrtcCompileProgram(prog, len(flags), flags)[0]):
                log = bytearray(_ck(nvrtc.nvrtcGetProgramLogSize(prog)))
                _ck(nvrtc.nvrtcGetProgramLog(prog, log))
                raise RuntimeError(log.decode(errors="replace").strip("\x00"))
            cubin = bytearray(_ck(nvrtc.nvrtcGetCUBINSize(prog)))
            _ck(nvrtc.nvrtcGetCUBIN(prog, cubin))
        finally:
            _ck(nvrtc.nvrtcDestroyProgram(prog))
        mod = _ck(driver.cuModuleLoadData(cubin))
        fns = tuple(_ck(driver.cuModuleGetFunction(mod, n)) for n in _KNAMES)
        return mod, maj, (sms - 1) // 2, fns


def run(hidden_states, weight, output):
    rows = hidden_states.shape[0]
    if rows == 0:
        return
    dev = hidden_states.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    _, maj, t2, (kp4, kp2, kp1, kinp, kw8, ka16, kstr) = _load(idx)
    stream = torch.cuda.current_stream(dev).cuda_stream
    xp, wp, yp = hidden_states.data_ptr(), weight.data_ptr(), output.data_ptr()
    xs0, xs1 = hidden_states.stride()
    ws0 = weight.stride(0)
    ys0, ys1 = output.stride()
    contig = xs1 == 1 and ys1 == 1 and ws0 == 1 and (rows == 1 or (xs0 == 2048 and ys0 == 2048))
    mask = xp | wp | yp
    launch = driver.cuLaunchKernel
    if maj < 10 or not contig or (mask & 15) != 0:
        g = rows if rows < 1048576 else 1048576
        _ck(launch(kstr, g, 1, 1, 128, 1, 1, 0, stream, ((xp, wp, yp, rows, xs0, xs1, ws0, ys0, ys1), _TSTR), 0))
    elif (mask & 31) != 0:
        g = rows if rows < 1048576 else 1048576
        _ck(launch(ka16, g, 1, 1, 128, 1, 1, 0, stream, ((xp, wp, yp, rows), _TP3L), 0))
    elif rows < 256:
        if xp == yp:
            _ck(launch(kinp, rows, 1, 1, 256, 1, 1, 0, stream, ((xp, wp, yp), _TP3), 0))
        elif rows == 1:
            _ck(launch(kp4, 1 + rows * 4, 1, 1, 256, 1, 1, 0, stream, ((xp, wp, yp, rows), _TP3I), 0))
        elif rows <= t2:
            _ck(launch(kp2, 1 + rows * 2, 1, 1, 256, 1, 1, 0, stream, ((xp, wp, yp, rows), _TP3I), 0))
        else:
            _ck(launch(kp1, 1 + rows, 1, 1, 256, 1, 1, 0, stream, ((xp, wp, yp, rows), _TP3I), 0))
    else:
        _ck(launch(kw8, (rows + 7) >> 3, 1, 1, 256, 1, 1, 0, stream, ((xp, wp, yp, rows), _TP3I), 0))
