# SPDX-License-Identifier: Apache-2.0
"""Destination-passing BF16 RMSNorm at hidden size 7168 (gen4_v3).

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
_PARTS = (14, 7, 4, 2, 1)
_T3 = (c_void_p, c_void_p, c_void_p)
_T5 = (c_void_p, c_void_p, c_void_p, c_int, c_int)
_KS = ("small_p14", "small_p7", "small_p4", "small_p2", "small_p1", "med_224_p2", "large_224")

_CUDA = r"""
using U16=unsigned short;using U32=unsigned int;using U64=unsigned long long;
constexpr int H=7168,VEC=16;
struct alignas(32) V8{U32 w[8];};
#define DF __device__ __forceinline__
#define LD_V8(OP,P,V) asm volatile(OP " {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":"=r"(V.w[0]),"=r"(V.w[1]),"=r"(V.w[2]),"=r"(V.w[3]),"=r"(V.w[4]),"=r"(V.w[5]),"=r"(V.w[6]),"=r"(V.w[7]):"l"(P))
#define ST_V8(OP,P,V) asm volatile(OP " [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(P),"r"(V.w[0]),"r"(V.w[1]),"r"(V.w[2]),"r"(V.w[3]),"r"(V.w[4]),"r"(V.w[5]),"r"(V.w[6]),"r"(V.w[7]):"memory")

template<int Pol> DF V8 ld_v8(const U16* p){
 V8 v;
 if constexpr(Pol==0) LD_V8("ld.global.nc.L1::evict_last.v8.u32",p,v);
 else if constexpr(Pol==1) LD_V8("ld.global.nc.L1::no_allocate.L2::128B.v8.u32",p,v);
 else LD_V8("ld.global.nc.L1::no_allocate.L2::128B.L2::evict_first.v8.u32",p,v);
 return v;
}
template<int Pol> DF void st_v8(U16* p,const V8& v){
 if constexpr(Pol==0) ST_V8("st.global.v8.u32",p,v);
 else ST_V8("st.global.L1::no_allocate.L2::evict_first.v8.u32",p,v);
}

DF U64 join_u32(U32 lo,U32 hi){U64 r;asm("mov.b64 %0,{%1,%2};":"=l"(r):"r"(lo),"r"(hi));return r;}
DF U64 widen(U32 w){return join_u32(w<<16,w&0xffff0000u);}
DF U32 norm_pair(U32 x,U32 w,U64 sc){
 U64 s,p;
 asm("mul.rn.f32x2 %0,%1,%2;":"=l"(s):"l"(widen(x)),"l"(sc));
 asm("mul.rn.f32x2 %0,%1,%2;":"=l"(p):"l"(s),"l"(widen(w)));
 float lo,hi;U32 r;
 asm("mov.b64 {%0,%1},%2;":"=f"(lo),"=f"(hi):"l"(p));
 asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(r):"f"(hi),"f"(lo));
 return r;
}
DF void acc_pair(float& a0,float& a1,U32 word){
 asm("{ .reg .b16 lo,hi; mov.b32 {lo,hi},%2; fma.rn.f32.bf16 %0,lo,lo,%0; fma.rn.f32.bf16 %1,hi,hi,%1; }":"+f"(a0),"+f"(a1):"r"(word));
}
DF float shw(float v){
 float a=__shfl_xor_sync(0xffffffffu,v,2),b=__shfl_xor_sync(0xffffffffu,v,4),c=__shfl_xor_sync(0xffffffffu,v,6);
 v=(v+a)+(b+c);
 a=__shfl_xor_sync(0xffffffffu,v,8);b=__shfl_xor_sync(0xffffffffu,v,16);c=__shfl_xor_sync(0xffffffffu,v,24);
 return (v+a)+(b+c);
}
template<int Warps> DF float rcta(float v){
 constexpr int Slots=(Warps>8)?32:16,Mask=(Warps>8)?7:3;
 __shared__ __align__(16) float sm[Slots];
 const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
 v=shw(v);
 if(lane<2) sm[2*warp+lane]=v;
 if(tid>=2*Warps&&tid<Slots) sm[tid]=0.0f;
 __syncthreads();
 const U32 addr=(U32)__cvta_generic_to_shared(sm+(lane&Mask)*4);
 float p0,p1,p2,p3;
 asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(p0),"=f"(p1),"=f"(p2),"=f"(p3):"r"(addr):"memory");
 float t=(p0+p1)+(p2+p3);
 t+=__shfl_xor_sync(0xffffffffu,t,1);
 t+=__shfl_xor_sync(0xffffffffu,t,2);
 if constexpr(Warps>8) t+=__shfl_xor_sync(0xffffffffu,t,4);
 return t;
}
DF U64 irms(float tot){
 U32 inv=__float_as_uint(rsqrtf(__fmaf_rn(tot,1.0f/(float)H,1.0e-6f)));
 return join_u32(inv,inv);
}

template<int Parts>
DF void small_impl(const U16* __restrict__ x,const U16* __restrict__ w,U16* __restrict__ y){
 constexpr int Slice=H/Parts;
 static_assert(H%Parts==0&&Slice%VEC==0);
 const int tid=threadIdx.x,row=(int)blockIdx.x/Parts,part=(int)blockIdx.x-row*Parts;
 const size_t base=(size_t)row*(size_t)H;
 if(tid<112) asm volatile("prefetch.global.L2 [%0];"::"l"(x+base+(size_t)tid*64ULL));
 else if(tid<224) asm volatile("prefetch.global.L2 [%0];"::"l"(w+(size_t)(tid-112)*64ULL));
 asm volatile("griddepcontrol.launch_dependents;":::"memory");
 const int local=tid*VEC,rot=local+part*Slice;
 const int col=rot<H?rot:rot-H;
 const bool owns=(Parts==1)?true:(local<Slice);
 U64 dep=0ULL;
 asm volatile("griddepcontrol.wait; mov.u64 %0,0;":"=l"(dep)::"memory");
 const U16* xp=(const U16*)((U64)x+dep)+base;
 const U16* wp=(const U16*)((U64)w+dep);
 V8 w_own;
 if(owns) w_own=ld_v8<0>(wp+col);
 V8 x_raw=ld_v8<0>(xp+col);
 float acc[4]={0.f,0.f,0.f,0.f};
 #pragma unroll
 for(int j=0;j<8;++j) acc_pair(acc[(j&1)*2],acc[(j&1)*2+1],x_raw.w[j]);
 const float tot=rcta<14>((acc[0]+acc[1])+(acc[2]+acc[3]));
 if(owns){
  const U64 sc=irms(tot);
  #pragma unroll
  for(int j=0;j<8;++j) x_raw.w[j]=norm_pair(x_raw.w[j],w_own.w[j],sc);
  st_v8<0>(y+base+col,x_raw);
 }
}

#define SK(P) extern "C" __global__ __launch_bounds__(448,4) void small_p##P(const U16* __restrict__ x,const U16* __restrict__ w,U16* __restrict__ y){small_impl<P>(x,w,y);}
SK(14) SK(7) SK(4) SK(2) SK(1)

extern "C" __global__ __launch_bounds__(224,8) void med_224_p2(const U16* __restrict__ x,const U16* __restrict__ w,U16* __restrict__ y){
 const int tid=threadIdx.x,row=(int)blockIdx.x>>1,part=(int)blockIdx.x&1;
 const size_t base=(size_t)row*(size_t)H;
 if(tid<112) asm volatile("prefetch.global.L2 [%0];"::"l"(w+(size_t)tid*64ULL));
 asm volatile("griddepcontrol.launch_dependents;":::"memory");
 const int s=part*3584,c0=tid*VEC+s,c1=tid*VEC+(3584-s);
 U64 dep=0ULL;
 asm volatile("griddepcontrol.wait; mov.u64 %0,0;":"=l"(dep)::"memory");
 const U16* xp=(const U16*)((U64)x+dep)+base;
 const U16* wp=(const U16*)((U64)w+dep);
 V8 x0=ld_v8<1>(xp+c0),x1=ld_v8<1>(xp+c1);
 float acc[4]={0.f,0.f,0.f,0.f};
 #pragma unroll
 for(int j=0;j<8;++j) acc_pair(acc[(j&1)*2],acc[(j&1)*2+1],x0.w[j]);
 #pragma unroll
 for(int j=0;j<8;++j) acc_pair(acc[(j&1)*2],acc[(j&1)*2+1],x1.w[j]);
 const U64 sc=irms(rcta<7>((acc[0]+acc[1])+(acc[2]+acc[3])));
 const V8 w0=ld_v8<0>(wp+c0);
 #pragma unroll
 for(int j=0;j<8;++j) x0.w[j]=norm_pair(x0.w[j],w0.w[j],sc);
 st_v8<1>(y+base+c0,x0);
}

extern "C" __global__ __launch_bounds__(224,4) void large_224(const U16* __restrict__ x,const U16* __restrict__ w,U16* __restrict__ y,int batch,int pf_off){
 const int tid=threadIdx.x,row=blockIdx.x,col0=tid*VEC;
 const size_t base=(size_t)row*(size_t)H;
 V8 x0=ld_v8<2>(x+base+col0),x1=ld_v8<2>(x+base+col0+3584);
 if(tid==0&&(size_t)row+(size_t)pf_off<(size_t)batch){
  const U16* fut=x+((size_t)row+(size_t)pf_off)*(size_t)H;
  asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;"::"l"(fut),"r"(14336):"memory");
 }
 float acc[4]={0.f,0.f,0.f,0.f};
 #pragma unroll
 for(int j=0;j<8;++j) acc_pair(acc[(j&1)*2],acc[(j&1)*2+1],x0.w[j]);
 #pragma unroll
 for(int j=0;j<8;++j) acc_pair(acc[(j&1)*2],acc[(j&1)*2+1],x1.w[j]);
 const U64 sc=irms(rcta<7>((acc[0]+acc[1])+(acc[2]+acc[3])));
 const V8 w0=ld_v8<0>(w+col0),w1=ld_v8<0>(w+col0+3584);
 #pragma unroll
 for(int j=0;j<8;++j) x0.w[j]=norm_pair(x0.w[j],w0.w[j],sc);
 st_v8<1>(y+base+col0,x0);
 #pragma unroll
 for(int j=0;j<8;++j) x1.w[j]=norm_pair(x1.w[j],w1.w[j],sc);
 st_v8<1>(y+base+col0+3584,x1);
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
        fl = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17"]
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
    for p in _PARTS:
        fn = fns[f"small_p{p}"]
        _ok(driver.cuFuncSetAttribute(fn, fa.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1))
        _ok(driver.cuFuncSetAttribute(fn, fa.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 102400))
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
            if b == 1 and n_sms >= 14:
                parts, cl, sm = 14, 14, 102400
            elif b == 7 and 49 <= n_sms:
                parts, cl, sm = 7, 7, 49152
            elif b == 18 and 72 <= n_sms:
                parts, cl, sm = 4, 8, 49152
            elif b == 32 and 128 <= n_sms:
                parts, cl, sm = 4, 8, 49152
            elif b == 64 and 128 <= n_sms:
                parts, cl, sm = 2, 8, 49152
            else:
                parts = 1
                for p in (7, 4, 2):
                    if b * p <= n_sms:
                        parts = p
                        break
                grid = b * parts
                cl = 1
                for c in (8, 7, 6, 4, 2):
                    if grid % c == 0 and c <= n_sms:
                        cl = c
                        break
                sm = 49152 if cl > 1 else 0
            _lex(fns[f"small_p{parts}"], b * parts, 448, sm, st, ptrs, cl, True)
        elif b < 1024:
            cl = 2 if n_sms >= 2 else 1
            _lex(fns["med_224_p2"], b * 2, 224, 0, st, ptrs, cl, True)
        else:
            _ok(driver.cuLaunchKernel(
                fns["large_224"], b, 1, 1, 224, 1, 1, 0, st, ((*ptrs, b, 8 * n_sms), _T5), 0))
