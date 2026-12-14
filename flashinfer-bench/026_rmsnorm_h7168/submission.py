# SPDX-License-Identifier: Apache-2.0
"""BF16 RMSNorm at hidden size 7168 (gen3_v3c).

decision_id: D0.3(PDL+cluster) + D0.4(nvrtc-drv + 896t-small + 448t-med-cl7 + 128t-pipe-w)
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
_DIVS = (8, 7, 6, 4, 2)
_T3 = (c_void_p, c_void_p, c_void_p)
_T5 = (c_void_p, c_void_p, c_void_p, c_int, c_int)
_KS = ("small896_p2", "small896_p1", "small_448", "med_448", "large_128")

_CUDA = r"""
using U16=unsigned short;using U32=unsigned int;using U64=unsigned long long;
constexpr int H=7168;
template<int W> struct V{U32 w[W];};
#define DF __device__ __forceinline__
#define R __restrict__
#define GK(A) extern "C" __global__ __launch_bounds__ A
#define _L8(O,P,V) asm volatile(O " {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":"=r"(V.w[0]),"=r"(V.w[1]),"=r"(V.w[2]),"=r"(V.w[3]),"=r"(V.w[4]),"=r"(V.w[5]),"=r"(V.w[6]),"=r"(V.w[7]):"l"(P))
#define _S8(O,P,V) asm volatile(O " [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(P),"r"(V.w[0]),"r"(V.w[1]),"r"(V.w[2]),"r"(V.w[3]),"r"(V.w[4]),"r"(V.w[5]),"r"(V.w[6]),"r"(V.w[7]):"memory")
#define _L4(O,P,V) asm volatile(O " {%0,%1,%2,%3},[%4];":"=r"(V.w[0]),"=r"(V.w[1]),"=r"(V.w[2]),"=r"(V.w[3]):"l"(P))
#define _S4(O,P,V) asm volatile(O " [%0],{%1,%2,%3,%4};"::"l"(P),"r"(V.w[0]),"r"(V.w[1]),"r"(V.w[2]),"r"(V.w[3]):"memory")

template<int W,int P> DF V<W> ld(const U16* p){
 V<W> v;
 if constexpr(W==8){
  if constexpr(P==0){_L8("ld.global.nc.L1::evict_last.v8.u32",p,v);}
  else if constexpr(P==1){_L8("ld.global.nc.L1::no_allocate.L2::256B.v8.u32",p,v);}
  else{_L8("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32",p,v);}
 }else{
  if constexpr(P==0){_L4("ld.global.nc.L1::evict_last.v4.u32",p,v);}
  else if constexpr(P==1){_L4("ld.global.nc.L1::no_allocate.L2::256B.v4.u32",p,v);}
  else{_L4("ld.global.nc.L1::no_allocate.L2::256B.v4.u32",p,v);}
 }
 return v;
}
template<int W,int P> DF void st(U16* p,const V<W>& v){
 if constexpr(W==8){
  if constexpr(P==0){_S8("st.global.v8.u32",p,v);}else{_S8("st.global.L1::no_allocate.v8.u32",p,v);}
 }else{
  if constexpr(P==0){_S4("st.global.v4.u32",p,v);}else{_S4("st.global.L1::no_allocate.v4.u32",p,v);}
 }
}

DF U64 p64(U32 l,U32 h){U64 r;asm("mov.b64 %0,{%1,%2};":"=l"(r):"r"(l),"r"(h));return r;}
DF U64 ws(U32 v){U64 p;asm volatile("{.reg .b32 l,h;shl.b32 l,%1,16;and.b32 h,%1,0xffff0000;mov.b64 %0,{l,h};}":"=l"(p):"r"(v));return p;}
DF U64 wp(U32 v){U64 p;asm volatile("{.reg .b32 l,h;prmt.b32 l,%1,%2,0x1044;prmt.b32 h,%1,%2,0x3244;mov.b64 %0,{l,h};}":"=l"(p):"r"(v),"r"(0u));return p;}
DF U64 a2(U64 a,U64 b){U64 p;asm("add.rn.f32x2 %0,%1,%2;":"=l"(p):"l"(a),"l"(b));return p;}
DF U64 m2(U64 a,U64 b){U64 p;asm("mul.rn.f32x2 %0,%1,%2;":"=l"(p):"l"(a),"l"(b));return p;}
DF U64 sq(U64 a,U64 c){U64 p;asm("fma.rn.f32x2 %0,%1,%1,%2;":"=l"(p):"l"(a),"l"(c));return p;}
DF float hz(U64 v){float l,h;asm("mov.b64 {%0,%1},%2;":"=f"(l),"=f"(h):"l"(v));return l+h;}
DF U32 pk(U64 v){float l,h;U32 r;asm("mov.b64 {%0,%1},%2;":"=f"(l),"=f"(h):"l"(v));asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(r):"f"(h),"f"(l));return r;}
DF U64 irms(float t){U32 i=__float_as_uint(rsqrtf(__fmaf_rn(t,1.0f/(float)H,1.0e-6f)));return p64(i,i);}
template<int W> DF void nrm(V<W>& x,const V<W>& w,U64 sc){
 #pragma unroll
 for(int j=0;j<W;++j) x.w[j]=pk(m2(m2(ws(x.w[j]),sc),ws(w.w[j])));
}

DF float shw(float v){
 float a=__shfl_xor_sync(0xffffffffu,v,2),b=__shfl_xor_sync(0xffffffffu,v,4),c=__shfl_xor_sync(0xffffffffu,v,6);
 v=(v+a)+(b+c);
 a=__shfl_xor_sync(0xffffffffu,v,8);b=__shfl_xor_sync(0xffffffffu,v,16);c=__shfl_xor_sync(0xffffffffu,v,24);
 return (v+a)+(b+c);
}

template<int W> DF float rcta(float val){
 static_assert(W%2==0);
 __shared__ __align__(16) float sm[2*W];
 const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
 float hw=shw(val);
 if(lane<2) sm[warp*2+lane]=hw;
 __syncthreads();
 const U32 sa=(U32)__cvta_generic_to_shared(sm);
 float t0=0.0f,t1=0.0f;
 #pragma unroll
 for(int i=0;i<W/2;++i){
  float p0,p1,p2,p3;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(p0),"=f"(p1),"=f"(p2),"=f"(p3):"r"(sa+(U32)(i*16)):"memory");
  float s=(p0+p1)+(p2+p3);
  if(i&1) t1+=s; else t0+=s;
 }
 return t0+t1;
}

template<int PT>
DF void r896(const U16* R x,const U16* R w,U16* R y){
 constexpr int SL=H/PT;
 static_assert(H%PT==0&&SL%8==0);
 const int tid=threadIdx.x,row=(int)blockIdx.x/PT,part=(int)blockIdx.x%PT;
 const size_t ro=(size_t)row*(size_t)H;
 if(tid<112) asm volatile("prefetch.global.L2 [%0];"::"l"(x+ro+(size_t)tid*64ULL));
 asm volatile("griddepcontrol.launch_dependents;":::"memory");
 int col=tid*8;
 if constexpr(PT>1){col+=part*SL;if(col>=H) col-=H;}
 const bool owns=(PT==1)?true:(tid*8<SL);
 U64 dep=0ULL;
 asm volatile("griddepcontrol.wait;mov.u64 %0,0;":"=l"(dep)::"memory");
 const U16* xp=(const U16*)((U64)x+dep)+ro;
 const U16* wq=(const U16*)((U64)w+dep);
 V<4> xv=ld<4,0>(xp+col),wv;
 if(owns) wv=ld<4,0>(wq+col);
 U64 a0=sq(wp(xv.w[0]),0ULL),a1=sq(wp(xv.w[1]),0ULL);
 a0=sq(wp(xv.w[2]),a0);a1=sq(wp(xv.w[3]),a1);
 const U64 sc=irms(rcta<28>(hz(a2(a0,a1))));
 if(owns){nrm<4>(xv,wv,sc);st<4,0>(y+ro+col,xv);}
}

template<bool ST>
DF void r448(const U16* R x,const U16* R w,U16* R y){
 const int tid=threadIdx.x,row=(int)blockIdx.x;
 const size_t ro=(size_t)row*(size_t)H;
 if constexpr(!ST){if(tid<112) asm volatile("prefetch.global.L2 [%0];"::"l"(x+ro+(size_t)tid*64ULL));}
 asm volatile("griddepcontrol.launch_dependents;":::"memory");
 const int col=tid*16;
 U64 dep=0ULL;
 asm volatile("griddepcontrol.wait;mov.u64 %0,0;":"=l"(dep)::"memory");
 const U16* xp=(const U16*)((U64)x+dep)+ro;
 const U16* wq=(const U16*)((U64)w+dep);
 V<8> xv=ld<8,ST?1:0>(xp+col);
 V<8> wv=ld<8,0>(wq+col);
 U64 acc[4]={0ULL,0ULL,0ULL,0ULL};
 #pragma unroll
 for(int j=0;j<8;++j) acc[j&3]=sq(wp(xv.w[j]),acc[j&3]);
 const U64 sc=irms(rcta<14>(hz(a2(a2(acc[0],acc[1]),a2(acc[2],acc[3])))));
 nrm<8>(xv,wv,sc);
 st<8,ST?1:0>(y+ro+col,xv);
}

GK((896,1)) void small896_p2(const U16* R x,const U16* R w,U16* R y){r896<2>(x,w,y);}
GK((896,1)) void small896_p1(const U16* R x,const U16* R w,U16* R y){r896<1>(x,w,y);}
GK((448)) void small_448(const U16* R x,const U16* R w,U16* R y){r448<false>(x,w,y);}
GK((448,3)) void med_448(const U16* R x,const U16* R w,U16* R y){r448<true>(x,w,y);}

GK((128,8)) void large_128(const U16* R x,const U16* R w,U16* R y,int batch,int pf){
 const int tid=threadIdx.x,row=(int)blockIdx.x;
 const size_t ro=(size_t)row*(size_t)H,nr=(size_t)row+(size_t)pf;
 asm volatile("griddepcontrol.launch_dependents;":::"memory");
 if(tid==0&&nr<(size_t)batch){
  asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;"::"l"(x+nr*(size_t)H),"r"(14336):"memory");
 }
 const int c0=tid*16,c1=2048+c0,c2=4096+c0,c3=6144+tid*8;
 U64 dep=0ULL;
 asm volatile("griddepcontrol.wait;mov.u64 %0,0;":"=l"(dep)::"memory");
 const U16* xp=(const U16*)((U64)x+dep)+ro;
 const U16* wq=(const U16*)((U64)w+dep);
 V<8> x0=ld<8,2>(xp+c0),x1=ld<8,2>(xp+c1),x2=ld<8,2>(xp+c2);
 V<4> x3=ld<4,2>(xp+c3);
 U64 acc[4]={0ULL,0ULL,0ULL,0ULL};
 #pragma unroll
 for(int j=0;j<8;++j) acc[j&3]=sq(wp(x0.w[j]),acc[j&3]);
 #pragma unroll
 for(int j=0;j<8;++j) acc[j&3]=sq(wp(x1.w[j]),acc[j&3]);
 #pragma unroll
 for(int j=0;j<8;++j) acc[j&3]=sq(wp(x2.w[j]),acc[j&3]);
 #pragma unroll
 for(int j=0;j<4;++j) acc[j]=sq(wp(x3.w[j]),acc[j]);
 const U64 sc=irms(rcta<4>(hz(a2(a2(acc[0],acc[1]),a2(acc[2],acc[3])))));
 U16* yp=y+ro;
 V<8> w0=ld<8,0>(wq+c0),w1=ld<8,0>(wq+c1);
 nrm<8>(x0,w0,sc);
 V<8> w2=ld<8,0>(wq+c2);
 V<4> w3=ld<4,0>(wq+c3);
 st<8,1>(yp+c0,x0);
 nrm<8>(x1,w1,sc);
 st<8,1>(yp+c1,x1);
 nrm<8>(x2,w2,sc);
 st<8,1>(yp+c2,x2);
 nrm<4>(x3,w3,sc);
 st<4,1>(yp+c3,x3);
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
    for k in _KS[:3]:
        fn = fns[k]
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


@lru_cache(maxsize=128)
def _cfg(gx: int, bx: int, sm: int, cl: int, pdl: bool):
    at = _attrs(cl, pdl)
    cfg = driver.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = gx, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = bx, 1, 1
    cfg.sharedMemBytes, cfg.attrs, cfg.numAttrs = sm, at, len(at)
    return cfg


def _lex(fn, gx: int, bx: int, sm: int, st, args, cl: int, pdl: bool):
    cfg = _cfg(gx, bx, sm, cl, pdl)
    cfg.hStream = st
    _ok(driver.cuLaunchKernelEx(cfg, fn, args, 0))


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
            and 0 < x.shape[1] <= 8192 and w.shape[0] == x.shape[1]):
        b, h = x.shape
        with torch.cuda.device(y.device):
            _fb_row[(b,)](x, w, y, *x.stride(), w.stride(0), *y.stride(),
                          N=h, B=triton.next_power_of_2(h), num_warps=8)
        return
    xf = x.to(torch.float32)
    y.copy_((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1.0e-6) * w.to(torch.float32)).to(y.dtype))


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
        if b == 1:
            _lex(fns["small896_p2"], 2, 896, 49152, st, (ptrs, _T3), 2, True)
        elif b == 7:
            _lex(fns["small896_p1"], 7, 896, 49152, st, (ptrs, _T3), 7, True)
        elif b <= 64:
            cl = next((d for d in _DIVS if b % d == 0), 1)
            _lex(fns["small_448"], b, 448, 49152 if cl > 1 else 0, st, (ptrs, _T3), cl, True)
        elif b < 1024:
            _lex(fns["med_448"], b, 448, 0, st, (ptrs, _T3), 7 if b % 7 == 0 else 1, True)
        else:
            _lex(fns["large_128"], b, 128, 0, st, ((*ptrs, b, 8 * n_sms), _T5), 1, True)
