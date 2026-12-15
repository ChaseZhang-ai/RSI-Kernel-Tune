# SPDX-License-Identifier: Apache-2.0
"""Destination-passing BF16 RMSNorm at hidden size 7168 (gen6_v3).

Adapted from RSI-Kernel-Tune FlashInfer entries (023_rmsnorm_h1536,
025_rmsnorm_h4096, 026_rmsnorm_h7168, and 003_fused_add_rmsnorm_h7168).
"""

from ctypes import c_int, c_void_p
from functools import lru_cache

import torch
import triton
import triton.language as tl
from cuda.bindings import driver, nvrtc

_H = 7168
_T3 = (c_void_p, c_void_p, c_void_p)
_T5 = (c_void_p, c_void_p, c_void_p, c_int, c_int)
_SKS = ("small224_p14", "small224_p7", "small224_p4", "small224_p2", "small224_p1")
_KS = _SKS + ("med_224_p2_nocluster", "pipe2_224_rev")
_SMAP = {
    1: ("small224_p14", 14, 14, 14),
    7: ("small224_p7", 7, 7, 49),
    18: ("small224_p7", 7, 7, 126),
    32: ("small224_p4", 4, 4, 128),
    64: ("small224_p2", 2, 2, 128),
}

_CUDA = r"""
using U16=unsigned short;using U32=unsigned int;using U64=unsigned long long;
constexpr int H=7168,VEC=16;constexpr float INV_H=1.0f/(float)H,EPS=1.0e-6f;
struct alignas(32) V8{U32 w[8];};
#define DF __device__ __forceinline__
#define CP const U16* __restrict__
#define LG "ld.global.nc."
#define NA "L1::no_allocate."
#define EL "L1::evict_last."
#define O4 "=r"(v.w[0]),"=r"(v.w[1]),"=r"(v.w[2]),"=r"(v.w[3])
#define I4 "r"(v.w[0]),"r"(v.w[1]),"r"(v.w[2]),"r"(v.w[3])
#define O8 O4,"=r"(v.w[4]),"=r"(v.w[5]),"=r"(v.w[6]),"=r"(v.w[7])
#define I8 I4,"r"(v.w[4]),"r"(v.w[5]),"r"(v.w[6]),"r"(v.w[7])
#define L8(OP,P,v) asm volatile(OP" {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":O8:"l"(P))
#define S8(OP,P,v) asm volatile(OP" [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(P),I8:"memory")
#define PF(P) asm volatile("prefetch.global.L2 [%0];"::"l"(P))
#define PDL_L asm volatile("griddepcontrol.launch_dependents;":::"memory")
#define PDL_W(d) U64 d=0ULL;asm volatile("griddepcontrol.wait; mov.u64 %0,0;":"=l"(d)::"memory")
#define U(j,n) _Pragma("unroll") for(int j=0;j<n;++j)
#define A8(x,a) U(j,8) acc_pair(a[(j&1)*2],a[(j&1)*2+1],x.w[j]);
#define N8(x,g,s) U(j,8) x.w[j]=nwm(x.w[j],g.w[j],s);

template<int Pol> DF V8 ld8(const U16* p){
 V8 v;
 if constexpr(Pol==0) L8(LG EL"v8.b32",p,v);
 else if constexpr(Pol==1) L8(LG NA"v8.b32",p,v);
 else if constexpr(Pol==2) L8(LG NA"L2::evict_first.v8.b32",p,v);
 else L8(LG NA"L2::evict_last.v8.b32",p,v);
 return v;
}
template<int Pol> DF void st8(U16* p,const V8& v){
 if constexpr(Pol==0) S8("st.global.v8.b32",p,v);
 else S8("st.global." NA"v8.b32",p,v);
}

DF void acc_pair(float& a0,float& a1,U32 word){
 asm("{ .reg .b16 lo,hi; mov.b32 {lo,hi},%2; fma.rn.f32.bf16 %0,lo,lo,%0; fma.rn.f32.bf16 %1,hi,hi,%1; }":"+f"(a0),"+f"(a1):"r"(word));
}
DF U32 nwm(U32 xw,U32 ww,U64 sc){
 U32 out;
 asm("{ .reg .b16 x0,x1,w0,w1; .reg .f32 p0,p1,z; .reg .b64 pv,y; "
     "mov.f32 z,0F00000000; mov.b32 {x0,x1},%1; mov.b32 {w0,w1},%2; "
     "fma.rn.f32.bf16 p0,x0,w0,z; fma.rn.f32.bf16 p1,x1,w1,z; "
     "mov.b64 pv,{p0,p1}; mul.rn.f32x2 y,pv,%3; "
     "mov.b64 {p0,p1},y; cvt.rn.bf16x2.f32 %0,p1,p0; }"
     :"=r"(out):"r"(xw),"r"(ww),"l"(sc));
 return out;
}
DF U64 irms(float tot){
 float inv;asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(inv):"f"(__fmaf_rn(tot,INV_H,EPS)));
 U32 u=__float_as_uint(inv);U64 r;asm("mov.b64 %0,{%1,%2};":"=l"(r):"r"(u),"r"(u));return r;
}
DF float shw(float v){
 float a=__shfl_xor_sync(0xffffffffu,v,2),b=__shfl_xor_sync(0xffffffffu,v,4),c=__shfl_xor_sync(0xffffffffu,v,6);
 v=(v+a)+(b+c);
 a=__shfl_xor_sync(0xffffffffu,v,8);b=__shfl_xor_sync(0xffffffffu,v,16);c=__shfl_xor_sync(0xffffffffu,v,24);
 return (v+a)+(b+c);
}
template<int Slots> DF float rshm(const float* sm,int ln){
 constexpr int Mask=(Slots>>2)-1;
 const U32 a=(U32)__cvta_generic_to_shared(sm+(ln&Mask)*4);
 float p0,p1,p2,p3;
 asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(p0),"=f"(p1),"=f"(p2),"=f"(p3):"r"(a):"memory");
 float t=(p0+p1)+(p2+p3);
 t+=__shfl_xor_sync(0xffffffffu,t,1);
 if constexpr(Slots>8) t+=__shfl_xor_sync(0xffffffffu,t,2);
 if constexpr(Slots>16) t+=__shfl_xor_sync(0xffffffffu,t,4);
 return t;
}
template<int Warps> DF float rcta(float v){
 constexpr int Slots=(Warps>8)?32:((Warps>4)?16:8);
 __shared__ __align__(16) float sm[Slots];
 const int tid=threadIdx.x,ln=tid&31,wp=tid>>5;
 v=shw(v);if(ln<2) sm[2*wp+ln]=v;
 if constexpr(2*Warps<Slots){if(tid>=2*Warps&&tid<Slots) sm[tid]=0.f;}
 __syncthreads();
 return rshm<Slots>(sm,ln);
}

template<int Parts> DF void s224(CP x,CP w,U16* __restrict__ y){
 constexpr int Slice=H/Parts;static_assert(H%Parts==0&&Slice%VEC==0);
 const int tid=threadIdx.x,row=(int)blockIdx.x/Parts,part=(int)blockIdx.x-row*Parts;
 const size_t base=(size_t)row*(size_t)H;
 if(part==0&&tid<112){PF(x+base+(size_t)tid*64ULL);if(row==0) PF(w+(size_t)tid*64ULL);}
 const int l0=tid*VEC,l1=l0+3584,r0=l0+part*Slice,r1=l1+part*Slice;
 const int c0=r0<H?r0:r0-H,c1=r1<H?r1:r1-H;
 PDL_W(dep);
 const U16* xp=(const U16*)((U64)x+dep)+base;const U16* wp=(const U16*)((U64)w+dep);
 V8 x0=ld8<3>(xp+c0),x1=ld8<3>(xp+c1);
 if constexpr(Parts==1){
  float a[4]={};A8(x0,a);A8(x1,a);
  const float tot=rcta<7>((a[0]+a[1])+(a[2]+a[3]));
  const U64 sc=irms(tot);
  const V8 w0=ld8<0>(wp+c0),w1=ld8<0>(wp+c1);
  N8(x0,w0,sc);st8<0>(y+base+c0,x0);
  N8(x1,w1,sc);st8<0>(y+base+c1,x1);
 }else{
  const bool owns=(l0<Slice);
  V8 wo;if(owns) wo=ld8<0>(wp+c0);
  float a[4]={};A8(x0,a);A8(x1,a);
  const float tot=rcta<7>((a[0]+a[1])+(a[2]+a[3]));
  if(owns){const U64 sc=irms(tot);N8(x0,wo,sc);st8<0>(y+base+c0,x0);}
 }
 PDL_L;
}

#define SK2(P) extern "C" __global__ __launch_bounds__(224,4) void small224_p##P(CP x,CP w,U16* __restrict__ y){s224<P>(x,w,y);}
SK2(14) SK2(7) SK2(4) SK2(2) SK2(1)

extern "C" __global__ __launch_bounds__(224,6) void med_224_p2_nocluster(CP x,CP w,U16* __restrict__ y){
 const int tid=threadIdx.x,row=(int)blockIdx.x>>1,part=(int)blockIdx.x&1;
 const size_t base=(size_t)row*(size_t)H;
 if(part==0&&tid<112){PF(x+base+(size_t)tid*64ULL);if(row==0) PF(w+(size_t)tid*64ULL);}
 const int s=part*3584,c0=tid*VEC+s,c1=tid*VEC+(3584-s);
 PDL_W(dep);
 const U16* xp=(const U16*)((U64)x+dep)+base;const U16* wp=(const U16*)((U64)w+dep);
 V8 x0=ld8<1>(xp+c0),x1=ld8<1>(xp+c1);
 float a[4]={};A8(x0,a);A8(x1,a);
 const U64 sc=irms(rcta<7>((a[0]+a[1])+(a[2]+a[3])));
 const V8 w0=ld8<0>(wp+c0);
 N8(x0,w0,sc);st8<1>(y+base+c0,x0);
 PDL_L;
}

extern "C" __global__ __launch_bounds__(224,4) void pipe2_224_rev(CP x,CP w,U16* __restrict__ y,int batch,int pf_tiles){
 const int tid=threadIdx.x,ln=tid&31,wp=tid>>5,c0=tid*VEC,c1=c0+3584;
 const int tile=(int)gridDim.x-1-(int)blockIdx.x,r0=tile*2,r1=r0+1,pt=tile-pf_tiles;
 if(tid==0&&pt>=0&&(pt*2+1)<batch)
  asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;"::"l"(x+(size_t)pt*(size_t)(2*H)),"r"(28672):"memory");
 const size_t b0=(size_t)r0*(size_t)H;
 V8 x0a=ld8<2>(x+b0+c0),x0b=ld8<2>(x+b0+c1);
 V8 x1a,x1b;
 if(r1<batch){x1a=ld8<2>(x+b0+(size_t)H+c0);x1b=ld8<2>(x+b0+(size_t)H+c1);}
 __shared__ __align__(16) float sm[2][16];
 if(tid>=14&&tid<16){sm[0][tid]=0.f;sm[1][tid]=0.f;}
 float a[4]={};A8(x0a,a);A8(x0b,a);
 float h0=shw((a[0]+a[1])+(a[2]+a[3]));
 if(ln<2) sm[0][2*wp+ln]=h0;
 __syncthreads();
 const U64 s0=irms(rshm<16>(sm[0],ln));
 const V8 w0=ld8<0>(w+c0);
 N8(x0a,w0,s0);st8<1>(y+b0+c0,x0a);
 const V8 w1=ld8<0>(w+c1);
 N8(x0b,w1,s0);st8<1>(y+b0+c1,x0b);
 if(r1<batch){
  a[0]=0.f;a[1]=0.f;a[2]=0.f;a[3]=0.f;A8(x1a,a);A8(x1b,a);
  float h1=shw((a[0]+a[1])+(a[2]+a[3]));
  if(ln<2) sm[1][2*wp+ln]=h1;
  __syncthreads();
  const U64 s1=irms(rshm<16>(sm[1],ln));
  N8(x1a,w0,s1);st8<1>(y+b0+(size_t)H+c0,x1a);
  N8(x1b,w1,s1);st8<1>(y+b0+(size_t)H+c1,x1b);
 }
}
"""


def _ok(r):
    code, *vals = r
    if int(code):
        raise RuntimeError(f"CUDA error {code}")
    return vals[0] if len(vals) == 1 else vals


@lru_cache(maxsize=None)
def _dev(idx: int):
    cap = torch.cuda.get_device_capability(idx)
    return cap[0], cap[1], max(1, int(torch.cuda.get_device_properties(idx).multi_processor_count))


@lru_cache(maxsize=None)
def _compile(major: int, minor: int, ctx: int):
    prog = _ok(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm7168.cu", 0, [], []))
    try:
        fl = [
            f"--gpu-architecture=sm_{major}{minor}".encode(),
            b"--std=c++17",
            b"-ftz=true",
            b"-prec-div=false",
            b"-prec-sqrt=false",
        ]
        if int(nvrtc.nvrtcCompileProgram(prog, len(fl), fl)[0]):
            log = bytearray(_ok(nvrtc.nvrtcGetProgramLogSize(prog)))
            _ok(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode(errors="replace").strip("\x00"))
        cb = bytearray(_ok(nvrtc.nvrtcGetCUBINSize(prog)))
        _ok(nvrtc.nvrtcGetCUBIN(prog, cb))
    finally:
        _ok(nvrtc.nvrtcDestroyProgram(prog))
    mod = _ok(driver.cuModuleLoadData(cb))
    fns = {k: _ok(driver.cuModuleGetFunction(mod, k.encode())) for k in _KS}
    fa = driver.CUfunction_attribute
    for k in _SKS:
        fn = fns[k]
        _ok(driver.cuFuncSetAttribute(fn, fa.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1))
        _ok(driver.cuFuncSetAttribute(fn, fa.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 49152))
        _ok(driver.cuFuncSetAttribute(fn, fa.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100))
    return mod, fns


@lru_cache(maxsize=None)
def _attrs(cl: int, pdl: bool):
    at, ids = [], driver.CUlaunchAttributeID
    if cl > 1:
        a = driver.CUlaunchAttribute()
        a.id = ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = cl, 1, 1
        at.append(a)
    if pdl:
        a = driver.CUlaunchAttribute()
        a.id = ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a.value.programmaticStreamSerializationAllowed = 1
        at.append(a)
    return at


@lru_cache(maxsize=64)
def _cfg(gx: int, bx: int, sm: int, cl: int, pdl: bool, st: int):
    at = _attrs(cl, pdl)
    cfg = driver.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = gx, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = bx, 1, 1
    cfg.sharedMemBytes, cfg.hStream, cfg.attrs, cfg.numAttrs = sm, st, at, len(at)
    return cfg


def _lex(fn, gx: int, bx: int, sm: int, st: int, ptrs, cl: int, pdl: bool):
    _ok(driver.cuLaunchKernelEx(_cfg(gx, bx, sm, cl, pdl, st), fn, (ptrs, _T3), 0))


@triton.jit
def _fb_row(X, W, Y, X0, X1, W0, Y0, Y1, N: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, B)
    m = c < N
    x = tl.load(X + r * X0 + c * X1, mask=m, other=0.0).to(tl.float32)
    s = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / N) + 1.0e-6)
    w = tl.load(W + c * W0, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + r * Y0 + c * Y1, ((x * s) * w).to(Y.dtype.element_ty), mask=m)


def _fb(x, w, y):
    if (x.is_cuda and w.is_cuda and y.is_cuda and x.device == y.device and w.device == y.device
            and x.ndim == 2 and w.ndim == 1 and y.ndim == 2 and y.shape == x.shape
            and 0 < x.shape[1] <= 8192 and w.shape[0] == x.shape[1] and w.data_ptr() != y.data_ptr()):
        b, h = x.shape
        with torch.cuda.device(y.device):
            _fb_row[(b,)](x, w, y, *x.stride(), w.stride(0), *y.stride(),
                          N=h, B=triton.next_power_of_2(h), num_warps=8)
        return
    xf = x.to(torch.float32)
    y.copy_(((xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1.0e-6)) * w.to(torch.float32)).to(y.dtype))


def run(hidden_states, weight, output):
    """Compute BF16 RMSNorm into pre-allocated output (DPS)."""
    x, w, y = hidden_states, weight, output
    if x.numel() == 0:
        return
    ptrs = (x.data_ptr(), w.data_ptr(), y.data_ptr())
    if (x.ndim != 2 or w.ndim != 1 or y.ndim != 2 or x.shape[1] != _H or w.shape[0] != _H or y.shape != x.shape
            or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or y.dtype != torch.bfloat16
            or not x.is_cuda or not w.is_cuda or not y.is_cuda or x.device != y.device or w.device != y.device
            or not x.is_contiguous() or not w.is_contiguous() or not y.is_contiguous()
            or any(p % 32 for p in ptrs) or ptrs[0] == ptrs[2] or ptrs[1] == ptrs[2]):
        _fb(x, w, y)
        return

    dev = y.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    major, minor, n_sms = _dev(idx)
    if major != 10:
        _fb(x, w, y)
        return

    b = x.shape[0]
    with torch.cuda.device(dev):
        st = torch.cuda.current_stream(dev).cuda_stream
        _, fns = _compile(major, minor, int(_ok(driver.cuCtxGetCurrent())))
        if b <= 64:
            e = _SMAP.get(b)
            if e is not None and n_sms >= e[3]:
                kn, parts, cl, sm = e[0], e[1], e[2], 49152
            else:
                parts = 1
                for p in (7, 4, 2):
                    if b * p <= n_sms:
                        parts = p
                        break
                kn = f"small224_p{parts}"
                cl = parts if parts > 1 else 1
                sm = 49152 if cl > 1 else 0
            _lex(fns[kn], b * parts, 224, sm, st, ptrs, cl, True)
        elif b < 1024:
            _lex(fns["med_224_p2_nocluster"], b * 2, 224, 0, st, ptrs, 1, True)
        else:
            _ok(driver.cuLaunchKernel(
                fns["pipe2_224_rev"], (b + 1) >> 1, 1, 1, 224, 1, 1, 0, st, ((*ptrs, b, 6 * n_sms), _T5), 0))
