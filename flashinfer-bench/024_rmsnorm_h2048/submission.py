"""Destination-passing BF16 RMSNorm for hidden size 2048 (gen2_v2).

Wide vectorization, warp-only reductions, and SMEM/cache-policy ideas informed by
QianQu's CompoundingKernel Explorer (FlashInfer/024_rmsnorm_h2048).
"""

from ctypes import c_int64, c_void_p

import torch
from cuda.bindings import driver, nvrtc

_CUDA = r"""
typedef unsigned short U16;
typedef unsigned int U32;
typedef unsigned long long U64;
typedef long long I64;
#define DI __device__ __forceinline__
#define RR __restrict__
#define V8O(v) "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]),"=r"(v[4]),"=r"(v[5]),"=r"(v[6]),"=r"(v[7])
#define V8I(v) "r"(v[0]),"r"(v[1]),"r"(v[2]),"r"(v[3]),"r"(v[4]),"r"(v[5]),"r"(v[6]),"r"(v[7])

namespace {
constexpr int kH=2048;
constexpr float kInvH=0.00048828125f, kEps=1e-6f;

DI float bf2f(U16 u){return __uint_as_float(((U32)u)<<16);}
DI U16 f2bf(float v){U16 o;asm("cvt.rn.bf16.f32 %0,%1;":"=h"(o):"f"(v));return o;}
DI U32 f2x2(float lo,float hi){U32 o;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(o):"f"(hi),"f"(lo));return o;}
DI float rsq(float x){float y;asm("rsqrt.approx.f32 %0,%1;":"=f"(y):"f"(x));return y;}
DI float wsum(float v){
 #pragma unroll
 for(int s=16;s>0;s>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,s));
 return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
DI U32 su32(const void* p){return (U32)(__cvta_generic_to_shared(p));}
DI U64 pel(){U64 p;asm("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(p));return p;}
DI U64 pef(){U64 p;asm("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(p));return p;}

DI void ld4_el(const void* p,U32(&v)[4],U64 pol){
 asm volatile("ld.global.nc.L1::evict_last.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
  :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"l"(p),"l"(pol));
}
DI void st4_ef(void* p,const U32(&v)[4],U64 pol){
 asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;"
  ::"l"(p),"r"(v[0]),"r"(v[1]),"r"(v[2]),"r"(v[3]),"l"(pol):"memory");
}
template<bool Stream>
DI void ld8_h(const void* p,U32(&v)[8],U64 pol){
 if constexpr(!Stream)
  asm volatile("ld.global.nc.L1::evict_last.L2::cache_hint.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8],%9;":V8O(v):"l"(p),"l"(pol));
 else
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8],%9;":V8O(v):"l"(p),"l"(pol));
}
DI void st8_ef(void* p,const U32(&v)[8],U64 pol){
 asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.u32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8},%9;"::"l"(p),V8I(v),"l"(pol):"memory");
}
DI void acc8_prmt(const U32(&x)[8],U64& ev,U64& od){
 const U32 z=0u;
 #pragma unroll
 for(int i=0;i<8;i+=2){
  U64 a,b;
  asm volatile("{\n.reg .b32 l0,h0,l1,h1;\nprmt.b32 l0,%2,%4,0x1044;\nprmt.b32 h0,%2,%4,0x3244;\nmov.b64 %0,{l0,h0};\n"
   "prmt.b32 l1,%3,%4,0x1044;\nprmt.b32 h1,%3,%4,0x3244;\nmov.b64 %1,{l1,h1};\n}\n"
   :"=l"(a),"=l"(b):"r"(x[i]),"r"(x[i+1]),"r"(z));
  asm("fma.rn.f32x2 %0,%1,%1,%0;":"+l"(ev):"l"(a));
  asm("fma.rn.f32x2 %0,%1,%1,%0;":"+l"(od):"l"(b));
 }
}
DI float fin_sum(U64 ev,U64 od){
 U64 pr;asm("add.rn.f32x2 %0,%1,%2;":"=l"(pr):"l"(ev),"l"(od));
 float s0,s1;asm("mov.b64 {%0,%1},%2;":"=f"(s0),"=f"(s1):"l"(pr));
 return __fadd_rn(s0,s1);
}
DI void norm4_shl(U32* x,const U32* w,float inv){
 U64 sc;asm("mov.b64 %0,{%1,%1};":"=l"(sc):"f"(inv));
 #pragma unroll
 for(int i=0;i<4;++i){
  asm volatile("{\n.reg .b32 xl,xh,wl,wh;\n.reg .b64 xf,wf,p,q;\n.reg .f32 r0,r1;\n"
   "shl.b32 xl,%1,16;\nand.b32 xh,%1,0xffff0000;\nmov.b64 xf,{xl,xh};\n"
   "shl.b32 wl,%2,16;\nand.b32 wh,%2,0xffff0000;\nmov.b64 wf,{wl,wh};\n"
   "mul.rn.f32x2 p,xf,%3;\nmul.rn.f32x2 q,p,wf;\nmov.b64 {r0,r1},q;\ncvt.rn.bf16x2.f32 %0,r1,r0;\n}\n"
   :"=r"(x[i]):"r"(x[i]),"r"(w[i]),"l"(sc));
 }
}
DI void norm8_shl(U32(&x)[8],const U32(&w)[8],float inv){norm4_shl(x,w,inv);norm4_shl(x+4,w+4,inv);}
#endif
}

extern "C" __global__ void __launch_bounds__(256) rmsnorm_strided_fallback(
 const U16* RR xp,const U16* RR wp,U16* RR yp,I64 B,I64 xs0,I64 xs1,I64 ws0,I64 ys0,I64 ys1
){
 const int tid=threadIdx.x,wid=tid>>5,lane=tid&31;
 __shared__ __align__(16) float sr[8];
 for(I64 r=(I64)blockIdx.x;r<B;r+=(I64)gridDim.x){
  const U16* xr=xp+r*xs0;U16* yr=yp+r*ys0;
  float xv[8],s=0.0f;
  #pragma unroll
  for(int k=0;k<8;++k){const I64 c=(I64)(tid+k*256);xv[k]=bf2f(xr[c*xs1]);s=__fmaf_rn(xv[k],xv[k],s);}
  s=wsum(s);if(lane==0)sr[wid]=s;
  __syncthreads();
  const float tot=__fadd_rn(__fadd_rn(__fadd_rn(sr[0],sr[1]),__fadd_rn(sr[2],sr[3])),__fadd_rn(__fadd_rn(sr[4],sr[5]),__fadd_rn(sr[6],sr[7])));
  const float inv=rsq(__fmaf_rn(tot,kInvH,kEps));
  #pragma unroll
  for(int k=0;k<8;++k){const I64 c=(I64)(tid+k*256);yr[c*ys1]=f2bf(__fmul_rn(__fmul_rn(xv[k],inv),bf2f(wp[c*ws0])));}
  __syncthreads();
 }
}

extern "C" __global__ void __launch_bounds__(128) rmsnorm_align16_fallback(
 const U16* RR xp,const U16* RR wp,U16* RR yp,I64 B
){
 const int tid=threadIdx.x,wid=tid>>5,lane=tid&31,col=tid*16;
 __shared__ __align__(16) float sr[4];
 for(I64 r=(I64)blockIdx.x;r<B;r+=(I64)gridDim.x){
  const uint4* xv=(const uint4*)(xp+r*kH+col);
  const uint4 x0=xv[0],x1=xv[1];
  U32 xu[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w};
  float s0=0.0f,s1=0.0f;
  #pragma unroll
  for(int i=0;i<8;++i){
   const float lo=__uint_as_float(xu[i]<<16),hi=__uint_as_float(xu[i]&0xffff0000u);
   s0=__fmaf_rn(lo,lo,s0);s1=__fmaf_rn(hi,hi,s1);
  }
  const float ws=wsum(__fadd_rn(s0,s1));
  if(lane==0)sr[wid]=ws;
  __syncthreads();
  const float tot=__fadd_rn(__fadd_rn(sr[0],sr[1]),__fadd_rn(sr[2],sr[3]));
  const float inv=rsq(__fmaf_rn(tot,kInvH,kEps));
  const uint4* wv=(const uint4*)(wp+col);
  const uint4 w0=wv[0],w1=wv[1];
  const U32 wu[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
  #pragma unroll
  for(int i=0;i<8;++i){
   const float xl=__uint_as_float(xu[i]<<16),xh=__uint_as_float(xu[i]&0xffff0000u);
   const float wl=__uint_as_float(wu[i]<<16),wh=__uint_as_float(wu[i]&0xffff0000u);
   xu[i]=f2x2(__fmul_rn(__fmul_rn(xl,inv),wl),__fmul_rn(__fmul_rn(xh,inv),wh));
  }
  uint4* yv=(uint4*)(yp+r*kH+col);
  yv[0]=make_uint4(xu[0],xu[1],xu[2],xu[3]);yv[1]=make_uint4(xu[4],xu[5],xu[6],xu[7]);
  __syncthreads();
 }
}

extern "C" __global__ void __launch_bounds__(32) rmsnorm_w32_p8(
 const U16* RR xp,const U16* RR wp,U16* RR yp
){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
 const int part=blockIdx.x,lane=threadIdx.x;
 const U64 kl=pel();
 U32 x0[8],x1[8],x2[8],x3[8],wu[4];
 ld8_h<false>(xp+lane*16,x0,kl);
 ld8_h<false>(xp+512+lane*16,x1,kl);
 ld8_h<false>(xp+1024+lane*16,x2,kl);
 ld8_h<false>(xp+1536+lane*16,x3,kl);
 const int woff=(part>>1)*512+lane*16+(part&1)*8;
 ld4_el(wp+woff,wu,kl);
 U64 ev=0,od=0;
 acc8_prmt(x0,ev,od);acc8_prmt(x1,ev,od);acc8_prmt(x2,ev,od);acc8_prmt(x3,ev,od);
 const float inv=rsq(__fmaf_rn(wsum(fin_sum(ev,od)),kInvH,kEps));
 U32 xo[4];
 switch(part){
  case 0: for(int i=0;i<4;++i)xo[i]=x0[i]; break;
  case 1: for(int i=0;i<4;++i)xo[i]=x0[i+4]; break;
  case 2: for(int i=0;i<4;++i)xo[i]=x1[i]; break;
  case 3: for(int i=0;i<4;++i)xo[i]=x1[i+4]; break;
  case 4: for(int i=0;i<4;++i)xo[i]=x2[i]; break;
  case 5: for(int i=0;i<4;++i)xo[i]=x2[i+4]; break;
  case 6: for(int i=0;i<4;++i)xo[i]=x3[i]; break;
  default: for(int i=0;i<4;++i)xo[i]=x3[i+4]; break;
 }
 norm4_shl(xo,wu,inv);
 st4_ef(yp+woff,xo,pef());
#endif
}

extern "C" __global__ void __launch_bounds__(32) rmsnorm_w32_p4(
 const U16* RR xp,const U16* RR wp,U16* RR yp
){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
 const I64 row=(I64)(blockIdx.x>>2);
 const int part=blockIdx.x&3,lane=threadIdx.x,col=part*512+lane*16;
 const U16* xr=xp+row*kH;const U64 kl=pel();
 U32 x0[8],x1[8],x2[8],x3[8],wu[8];
 ld8_h<false>(xr+lane*16,x0,kl);
 ld8_h<false>(xr+512+lane*16,x1,kl);
 ld8_h<false>(xr+1024+lane*16,x2,kl);
 ld8_h<false>(xr+1536+lane*16,x3,kl);
 ld8_h<false>(wp+col,wu,kl);
 U64 ev=0,od=0;
 acc8_prmt(x0,ev,od);acc8_prmt(x1,ev,od);acc8_prmt(x2,ev,od);acc8_prmt(x3,ev,od);
 const float inv=rsq(__fmaf_rn(wsum(fin_sum(ev,od)),kInvH,kEps));
 U32 xo[8];
 switch(part){
  case 0: for(int i=0;i<8;++i)xo[i]=x0[i]; break;
  case 1: for(int i=0;i<8;++i)xo[i]=x1[i]; break;
  case 2: for(int i=0;i<8;++i)xo[i]=x2[i]; break;
  default: for(int i=0;i<8;++i)xo[i]=x3[i]; break;
 }
 norm8_shl(xo,wu,inv);
 st8_ef(yp+row*kH+col,xo,pef());
#endif
}

extern "C" __global__ void __launch_bounds__(32) rmsnorm_w32_p2(
 const U16* RR xp,const U16* RR wp,U16* RR yp
){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
 const I64 row=(I64)(blockIdx.x>>1);
 const int part=blockIdx.x&1,lane=threadIdx.x,c0=(part*2)*512+lane*16,c1=c0+512;
 const U16* xr=xp+row*kH;U16* yr=yp+row*kH;const U64 kl=pel();
 U32 x0[8],x1[8],x2[8],x3[8],wu0[8],wu1[8];
 ld8_h<false>(xr+lane*16,x0,kl);
 ld8_h<false>(xr+512+lane*16,x1,kl);
 ld8_h<false>(xr+1024+lane*16,x2,kl);
 ld8_h<false>(xr+1536+lane*16,x3,kl);
 ld8_h<false>(wp+c0,wu0,kl);
 ld8_h<false>(wp+c1,wu1,kl);
 U64 ev=0,od=0;
 acc8_prmt(x0,ev,od);acc8_prmt(x1,ev,od);acc8_prmt(x2,ev,od);acc8_prmt(x3,ev,od);
 const float inv=rsq(__fmaf_rn(wsum(fin_sum(ev,od)),kInvH,kEps));
 const U64 pf=pef();
 if(part==0){
  norm8_shl(x0,wu0,inv);st8_ef(yr+c0,x0,pf);
  norm8_shl(x1,wu1,inv);st8_ef(yr+c1,x1,pf);
 }else{
  norm8_shl(x2,wu0,inv);st8_ef(yr+c0,x2,pf);
  norm8_shl(x3,wu1,inv);st8_ef(yr+c1,x3,pf);
 }
#endif
}

extern "C" __global__ void __launch_bounds__(128) rmsnorm_s128_p1(
 const U16* RR xp,const U16* RR wp,U16* RR yp
){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
 const I64 row=(I64)blockIdx.x;
 const int tid=threadIdx.x,wid=tid>>5,lid=tid&31,col=tid*16;
 const U64 kl=pel();
 U32 xu[8],wu[8];
 ld8_h<false>(xp+row*kH+col,xu,kl);
 ld8_h<false>(wp+col,wu,kl);
 U64 ev=0,od=0;acc8_prmt(xu,ev,od);
 const float ws=wsum(fin_sum(ev,od));
 __shared__ __align__(16) float sr[4];
 if(lid==0)sr[wid]=ws;
 __syncthreads();
 float4 f4;
 asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(f4.x),"=f"(f4.y),"=f"(f4.z),"=f"(f4.w):"r"(su32(sr)));
 const float tot=__fadd_rn(__fadd_rn(f4.x,f4.y),__fadd_rn(f4.z,f4.w));
 const float inv=rsq(__fmaf_rn(tot,kInvH,kEps));
 norm8_shl(xu,wu,inv);
 st8_ef(yp+row*kH+col,xu,pef());
#endif
}

extern "C" __global__ void __launch_bounds__(256,5) rmsnorm_w256_smem8(
 const U16* RR xp,const U16* RR wp,U16* RR yp,I64 B
){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
 __shared__ __align__(16) uint4 sw4[256];
 const int tid=threadIdx.x,kw=tid>>6,hu=(tid>>5)&1,ln=tid&31;
 U32 tmp[4];ld4_el(wp+kw*512+ln*16+hu*8,tmp,pel());
 sw4[tid]=make_uint4(tmp[0],tmp[1],tmp[2],tmp[3]);
 __syncthreads();
 const I64 row=(I64)blockIdx.x*8+(tid>>5);
 if(row<B){
  const U16* xr=xp+row*kH;U16* yr=yp+row*kH;const U64 pf=pef();
  U32 x0[8],x1[8],x2[8],x3[8];
  ld8_h<true>(xr+ln*16,x0,pf);
  ld8_h<true>(xr+512+ln*16,x1,pf);
  ld8_h<true>(xr+1024+ln*16,x2,pf);
  ld8_h<true>(xr+1536+ln*16,x3,pf);
  U64 ev=0,od=0;
  acc8_prmt(x0,ev,od);acc8_prmt(x1,ev,od);acc8_prmt(x2,ev,od);acc8_prmt(x3,ev,od);
  const float inv=rsq(__fmaf_rn(wsum(fin_sum(ev,od)),kInvH,kEps));
  auto emit=[&](int k,U32(&x)[8]){
   const uint4 wl=sw4[(k*2)*32+ln];
   const U32 w0[4]={wl.x,wl.y,wl.z,wl.w};norm4_shl(x,w0,inv);
   const uint4 wh=sw4[(k*2+1)*32+ln];
   const U32 w1[4]={wh.x,wh.y,wh.z,wh.w};norm4_shl(x+4,w1,inv);
   st8_ef(yr+k*512+ln*16,x,pf);
  };
  emit(0,x0);emit(1,x1);emit(2,x2);emit(3,x3);
 }
#endif
}
"""

_CACHE = {}
_KNAMES = (
    b"rmsnorm_strided_fallback",
    b"rmsnorm_align16_fallback",
    b"rmsnorm_w32_p8",
    b"rmsnorm_w32_p4",
    b"rmsnorm_w32_p2",
    b"rmsnorm_s128_p1",
    b"rmsnorm_w256_smem8",
)


def _ck(res):
    code, *vals = res
    if int(code):
        raise RuntimeError(f"CUDA error {code}")
    return vals[0] if len(vals) == 1 else vals


def _init_device(dev):
    with torch.cuda.device(dev):
        major, minor = torch.cuda.get_device_capability(dev)
        sm_cnt = torch.cuda.get_device_properties(dev).multi_processor_count
        _ck(driver.cuCtxGetCurrent())
        prog = _ck(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"r024.cu", 0, [], []))
        try:
            opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17"]
            if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]):
                log = bytearray(_ck(nvrtc.nvrtcGetProgramLogSize(prog)))
                _ck(nvrtc.nvrtcGetProgramLog(prog, log))
                raise RuntimeError(log.decode(errors="replace").strip("\x00"))
            cubin = bytearray(_ck(nvrtc.nvrtcGetCUBINSize(prog)))
            _ck(nvrtc.nvrtcGetCUBIN(prog, cubin))
        finally:
            _ck(nvrtc.nvrtcDestroyProgram(prog))
        mod = _ck(driver.cuModuleLoadData(cubin))
        fns = tuple(_ck(driver.cuModuleGetFunction(mod, n)) for n in _KNAMES)
        ts = (c_void_p, c_void_p, c_void_p, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64)
        tb = (c_void_p, c_void_p, c_void_p, c_int64)
        tp = (c_void_p, c_void_p, c_void_p)
        ent = (mod, sm_cnt, major, fns, (ts, tb, tp))
        _CACHE[dev.index if dev.index is not None else 0] = ent
        return ent


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return
    dev = hidden_states.device
    idx = dev.index if dev.index is not None else 0
    ent = _CACHE.get(idx)
    if ent is None:
        ent = _init_device(dev)
    _, sm_cnt, cc_major, (k_str, k_a16, k_p8, k_p4, k_p2, k_p1, k_lg), (ts, tb, tp) = ent
    stream = torch.cuda.current_stream(dev).cuda_stream
    xp, wp, yp = hidden_states.data_ptr(), weight.data_ptr(), output.data_ptr()
    xs0, xs1 = hidden_states.stride()
    ws0 = weight.stride(0)
    ys0, ys1 = output.stride()
    contig = xs1 == 1 and ys1 == 1 and ws0 == 1 and (batch == 1 or (xs0 == 2048 and ys0 == 2048))
    mask = xp | wp | yp
    if cc_major < 10 or not contig or (mask & 15) != 0:
        g = batch if batch < 1048576 else 1048576
        _ck(driver.cuLaunchKernel(k_str, g, 1, 1, 256, 1, 1, 0, stream, ((xp, wp, yp, batch, xs0, xs1, ws0, ys0, ys1), ts), 0))
    elif (mask & 31) != 0:
        g = batch if batch < 1048576 else 1048576
        _ck(driver.cuLaunchKernel(k_a16, g, 1, 1, 128, 1, 1, 0, stream, ((xp, wp, yp, batch), tb), 0))
    elif batch <= 256:
        ptrs = (xp, wp, yp)
        if xp == yp or batch > sm_cnt:
            _ck(driver.cuLaunchKernel(k_p1, batch, 1, 1, 128, 1, 1, 0, stream, (ptrs, tp), 0))
        elif batch == 1:
            _ck(driver.cuLaunchKernel(k_p8, 8, 1, 1, 32, 1, 1, 0, stream, (ptrs, tp), 0))
        elif batch <= sm_cnt // 4:
            _ck(driver.cuLaunchKernel(k_p4, batch * 4, 1, 1, 32, 1, 1, 0, stream, (ptrs, tp), 0))
        else:
            _ck(driver.cuLaunchKernel(k_p2, batch * 2, 1, 1, 32, 1, 1, 0, stream, (ptrs, tp), 0))
    else:
        _ck(driver.cuLaunchKernel(k_lg, (batch + 7) // 8, 1, 1, 256, 1, 1, 0, stream, ((xp, wp, yp, batch), tb), 0))
