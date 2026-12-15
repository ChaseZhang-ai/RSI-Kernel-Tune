# SPDX-License-Identifier: Apache-2.0
"""Destination-passing BF16 RMSNorm for rows of width 1536."""

# Adapted from flashinfer-bench/023_rmsnorm_h1536/submission.py.
# CTA/prefetch ideas: QianQu/CompoundingKernel-Explorer; SM100 PTX & loop-pinning: RSI-Kernel-Tune.
from ctypes import c_int, c_longlong, c_void_p
from functools import lru_cache
import torch
from cuda.bindings import driver, nvrtc

_CUDA = r"""
using U16=unsigned short;using U32=unsigned int;using U64=unsigned long long;
constexpr int H=1536;constexpr float INV_H=1.0f/1536.0f,EPS=1.0e-6f;
struct Vec4{U32 v[4];};struct Vec8{U32 v[8];};
#define DF __device__ __forceinline__
#define KG(n) extern "C" __global__ __launch_bounds__(n)
using CU = const U16*;
#define F(i,n) _Pragma("unroll") for(int i=0;i<n;++i)
#define O4 "=r"(v.v[0]),"=r"(v.v[1]),"=r"(v.v[2]),"=r"(v.v[3])
#define I4 "r"(v.v[0]),"r"(v.v[1]),"r"(v.v[2]),"r"(v.v[3])
#define O8 O4,"=r"(v.v[4]),"=r"(v.v[5]),"=r"(v.v[6]),"=r"(v.v[7])
#define I8 I4,"r"(v.v[4]),"r"(v.v[5]),"r"(v.v[6]),"r"(v.v[7])
#define R4 "{%0,%1,%2,%3}"
#define W4 "{%1,%2,%3,%4}"
#define R8 "{%0,%1,%2,%3,%4,%5,%6,%7}"
#define W8 "{%1,%2,%3,%4,%5,%6,%7,%8}"
#define LG "ld.global.nc."
#define SG "st.global."
#define NA "L1::no_allocate."
#define EL "L1::evict_last."
#define EF2 "L2::evict_first."
#define B128 "L2::128B."
#define L4V(fn,op) DF Vec4 fn(CU p){Vec4 v;asm volatile(op" " R4 ",[%4];":O4:"l"(p));return v;}
#define S4V(fn,op) DF void fn(U16* p,const Vec4& v){asm volatile(op" [%0]," W4 ";"::"l"(p),I4:"memory");}
#define L8V(fn,op) DF Vec8 fn(CU p){Vec8 v;asm volatile(op" " R8 ",[%8];":O8:"l"(p));return v;}
#define S8V(fn,op) DF void fn(U16* p,const Vec8& v){asm volatile(op" [%0]," W8 ";"::"l"(p),I8:"memory");}
DF U64 pair_u32(U32 lo,U32 hi){U64 p;asm("mov.b64 %0,{%1,%2};":"=l"(p):"r"(lo),"r"(hi));return p;}
DF float warp_sum(float v){F(k,5)v+=__shfl_xor_sync(0xffffffffu,v,16>>k);return v;}
DF float shw(float v){
float s=(v+__shfl_xor_sync(0xffffffffu,v,2))+(__shfl_xor_sync(0xffffffffu,v,4)+__shfl_xor_sync(0xffffffffu,v,6));
return (s+__shfl_xor_sync(0xffffffffu,s,8))+(__shfl_xor_sync(0xffffffffu,s,16)+__shfl_xor_sync(0xffffffffu,s,24));}
DF float sum6(const float* s){
U32 a=(U32)__cvta_generic_to_shared(s);float x0,x1,x2,x3,y0,y1;
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(x0),"=f"(x1),"=f"(x2),"=f"(x3):"r"(a):"memory");
asm volatile("ld.shared.v2.f32 {%0,%1},[%2+16];":"=f"(y0),"=f"(y1):"r"(a):"memory");
return ((x0+x1)+(x2+x3))+(y0+y1);}
DF float sum12(const float* s){
U32 a=(U32)__cvta_generic_to_shared(s);float a0,a1,a2,a3,b0,b1,b2,b3,c0,c1,c2,c3;
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(a0),"=f"(a1),"=f"(a2),"=f"(a3):"r"(a):"memory");
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4+16];":"=f"(b0),"=f"(b1),"=f"(b2),"=f"(b3):"r"(a):"memory");
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4+32];":"=f"(c0),"=f"(c1),"=f"(c2),"=f"(c3):"r"(a):"memory");
return (((a0+a1)+(a2+a3))+((b0+b1)+(b2+b3)))+((c0+c1)+(c2+c3));}
#define RN(b) (((b)&0x7fffffffu)>0x7f800000u?((b)>>16)|0x40u:(((b)+0x7fffu+(((b)>>16)&1u))>>16)&0xffffu)
DF U32 pk2(float f0,float f1){
#if __CUDA_ARCH__>=800
U32 b;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(b):"f"(f1),"f"(f0));return b;
#else
U32 b0=__float_as_uint(f0),b1=__float_as_uint(f1);return RN(b0)|(RN(b1)<<16);
#endif
}
L4V(ld4g,LG"v4.u32") S4V(st4g,SG"v4.u32")
#if __CUDA_ARCH__>=1000
DF float rms_inv(float s){float inv;asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(inv):"f"(__fmaf_rn(s,INV_H,EPS)));return inv;}
DF U64 rsc(float s){U32 u=__float_as_uint(rms_inv(s));return pair_u32(u,u);}
DF float ssq(U32 w,float acc){
asm("{\n\t.reg .b16 h0,h1;\n\tmov.b32 {h0,h1},%1;\n\t"
    "fma.rn.f32.bf16 %0,h0,h0,%0;\n\tfma.rn.f32.bf16 %0,h1,h1,%0;\n\t}":"+f"(acc):"r"(w));return acc;}
DF U32 norm_word_mixed(U32 xw,U32 ww,U64 sc){
U32 out;
asm("{\n\t.reg .b16 x0,x1,w0,w1;\n\t.reg .f32 p0,p1,z;\n\t.reg .b64 pv,y;\n\t"
    "mov.f32 z,0F00000000;\n\tmov.b32 {x0,x1},%1;\n\tmov.b32 {w0,w1},%2;\n\t"
    "fma.rn.f32.bf16 p0,x0,w0,z;\n\tfma.rn.f32.bf16 p1,x1,w1,z;\n\t"
    "mov.b64 pv,{p0,p1};\n\tmul.rn.f32x2 y,pv,%3;\n\t"
    "mov.b64 {p0,p1},y;\n\tcvt.rn.bf16x2.f32 %0,p1,p0;\n\t}"
    :"=r"(out):"r"(xw),"r"(ww),"l"(sc));return out;}
L8V(ld8k,LG EL"v8.b32") L8V(ld8s,LG NA EF2"v8.b32")
S8V(st8s,SG NA EF2"v8.b32") S4V(st4s,SG NA"v4.u32")
DF void acc8(const Vec8& x,float* a){F(j,8)a[j&3]=ssq(x.v[j],a[j&3]);}
KG(96) void rmsnorm_split2_96_lp(CU x,CU w,U16* y,int ztok){
int row=blockIdx.x,pt=blockIdx.y,tid=threadIdx.x,wp=tid>>5,ln=tid&31;
int own=pt*768+tid*8,oth=(1-pt)*768+tid*8;CU xr=x+(size_t)row*H;
Vec4 xo,xr2,wt;
asm volatile(
  "{\n\t.reg .pred q;\n\t.reg .s32 c;\n\tmov.s32 c,%15;\n"
  "PIN_S2:\n\t"
  LG B128"v4.u32 {%0,%1,%2,%3},[%12];\n\t"
  LG B128"v4.u32 {%4,%5,%6,%7},[%13];\n\t"
  LG EL"v4.u32 {%8,%9,%10,%11},[%14];\n\t"
  "sub.s32 c,c,1;\n\tsetp.ge.s32 q,c,0;\n\t@q bra PIN_S2;\n\t}"
  :"=r"(xo.v[0]),"=r"(xo.v[1]),"=r"(xo.v[2]),"=r"(xo.v[3]),
   "=r"(xr2.v[0]),"=r"(xr2.v[1]),"=r"(xr2.v[2]),"=r"(xr2.v[3]),
   "=r"(wt.v[0]),"=r"(wt.v[1]),"=r"(wt.v[2]),"=r"(wt.v[3])
  :"l"(xr+own),"l"(xr+oth),"l"(w+own),"r"(ztok):"memory");
float a[4]={};
F(j,4){a[j]=ssq(xo.v[j],a[j]);a[j]=ssq(xr2.v[j],a[j]);}
float h=shw((a[0]+a[1])+(a[2]+a[3]));
__align__(16) __shared__ float sm[6];
if(ln<2)sm[wp*2+ln]=h;
__syncthreads();
U64 sc=rsc(sum6(sm));
Vec4 out;F(j,4)out.v[j]=norm_word_mixed(xo.v[j],wt.v[j],sc);
st4g(y+(size_t)row*H+own,out);
}
KG(192) void rmsnorm_row192_lp(CU x,CU w,U16* y,int ztok){
int row=blockIdx.x,tid=threadIdx.x,wp=tid>>5,ln=tid&31,col=tid*8;CU xr=x+(size_t)row*H;
Vec4 xv,wt;
asm volatile(
  "{\n\t.reg .pred q;\n\t.reg .s32 c;\n\tmov.s32 c,%10;\n"
  "PIN_R192:\n\t"
  LG NA B128"v4.u32 {%0,%1,%2,%3},[%8];\n\t"
  LG EL"v4.u32 {%4,%5,%6,%7},[%9];\n\t"
  "sub.s32 c,c,1;\n\tsetp.ge.s32 q,c,0;\n\t@q bra PIN_R192;\n\t}"
  :"=r"(xv.v[0]),"=r"(xv.v[1]),"=r"(xv.v[2]),"=r"(xv.v[3]),
   "=r"(wt.v[0]),"=r"(wt.v[1]),"=r"(wt.v[2]),"=r"(wt.v[3])
  :"l"(xr+col),"l"(w+col),"r"(ztok):"memory");
float a0=ssq(xv.v[0],0.f),a1=ssq(xv.v[1],0.f),a2=ssq(xv.v[2],0.f),a3=ssq(xv.v[3],0.f);
float h=shw((a0+a1)+(a2+a3));
__align__(16) __shared__ float sm[12];
if(ln<2)sm[wp*2+ln]=h;
__syncthreads();
U64 sc=rsc(sum12(sm));
Vec4 out;F(j,4)out.v[j]=norm_word_mixed(xv.v[j],wt.v[j],sc);
st4s(y+(size_t)row*H+col,out);
}
extern "C" __global__ __launch_bounds__(96,16)
void rmsnorm_pipe2_96_rev(CU x,CU w,U16* y,int rows,int la){
int tile=(int)gridDim.x-1-(int)blockIdx.x,r0=tile*2,r1=r0+1;
int tid=threadIdx.x,wp=tid>>5,ln=tid&31,col=tid*16;
int pt=tile-la;
if(tid==0&&pt>=0)asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;"::"l"(x+(size_t)pt*(2*H)),"r"(6144):"memory");
Vec8 x0=ld8s(x+(size_t)r0*H+col),wt=ld8k(w+col),x1;
if(r1<rows)x1=ld8s(x+(size_t)r1*H+col);
__align__(16) __shared__ float sm[2][8];
float a0[4]={};acc8(x0,a0);
float h0=shw((a0[0]+a0[1])+(a0[2]+a0[3]));
if(ln<2)sm[0][wp*2+ln]=h0;
__syncthreads();
U64 sc0=rsc(sum6(sm[0]));
Vec8 o0;F(j,8)o0.v[j]=norm_word_mixed(x0.v[j],wt.v[j],sc0);
st8s(y+(size_t)r0*H+col,o0);
if(r1<rows){
  float a1[4]={};acc8(x1,a1);
  float h1=shw((a1[0]+a1[1])+(a1[2]+a1[3]));
  if(ln<2)sm[1][wp*2+ln]=h1;
  __syncthreads();
  U64 sc1=rsc(sum6(sm[1]));
  Vec8 o1;F(j,8)o1.v[j]=norm_word_mixed(x1.v[j],wt.v[j],sc1);
  st8s(y+(size_t)r1*H+col,o1);
}
}
#else
DF float ssq(U32 w,float a){float f0=__uint_as_float(w<<16),f1=__uint_as_float(w&0xffff0000u);return __fmaf_rn(f1,f1,__fmaf_rn(f0,f0,a));}
DF U32 npair(U32 xw,U32 ww,float inv){
float x0=__uint_as_float(xw<<16),x1=__uint_as_float(xw&0xffff0000u),w0=__uint_as_float(ww<<16),w1=__uint_as_float(ww&0xffff0000u);
return pk2(__fmul_rn(__fmul_rn(x0,inv),w0),__fmul_rn(__fmul_rn(x1,inv),w1));}
#endif
KG(192) void rmsnorm_row192_v4(CU x,CU w,U16* y){
int row=blockIdx.x,tid=threadIdx.x,wp=tid>>5,ln=tid&31,col=tid*8;
Vec4 xv=ld4g(x+(size_t)row*H+col),wt=ld4g(w+col);
float a0=ssq(xv.v[0],0.f),a1=ssq(xv.v[1],0.f),a2=ssq(xv.v[2],0.f),a3=ssq(xv.v[3],0.f);
float h=shw((a0+a1)+(a2+a3));
__align__(16) __shared__ float sm[12];
if(ln<2)sm[wp*2+ln]=h;
__syncthreads();
Vec4 out;
#if __CUDA_ARCH__>=1000
U64 sc=rsc(sum12(sm));F(j,4)out.v[j]=norm_word_mixed(xv.v[j],wt.v[j],sc);
#else
float inv=rsqrtf(__fmaf_rn(sum12(sm),INV_H,EPS));F(j,4)out.v[j]=npair(xv.v[j],wt.v[j],inv);
#endif
st4g(y+(size_t)row*H+col,out);
}
KG(128) void rmsnorm_strided(CU x,CU w,U16* y,long long xs0,long long xs1,long long ws,long long ys0,long long ys1){
long long row=(long long)blockIdx.x;int tid=threadIdx.x,wp=tid>>5,ln=tid&31;
CU xr=x+row*xs0;U16* yr=y+row*ys0;float xv0[6],xv1[6],a0=0.f,a1=0.f;
F(k,6){long long c=(long long)(tid*2+k*256);float f0=__uint_as_float((U32)xr[c*xs1]<<16),f1=__uint_as_float((U32)xr[(c+1)*xs1]<<16);
xv0[k]=f0;xv1[k]=f1;a0=__fmaf_rn(f0,f0,a0);a1=__fmaf_rn(f1,f1,a1);}
float sum=warp_sum(a0+a1);__shared__ float sm[4];if(ln==0)sm[wp]=sum;__syncthreads();
float inv=rsqrtf(__fmaf_rn((sm[0]+sm[1])+(sm[2]+sm[3]),INV_H,EPS));
F(k,6){long long c=(long long)(tid*2+k*256);
float w0=__uint_as_float((U32)w[c*ws]<<16),w1=__uint_as_float((U32)w[(c+1)*ws]<<16);
U32 pk=pk2(__fmul_rn(__fmul_rn(xv0[k],inv),w0),__fmul_rn(__fmul_rn(xv1[k],inv),w1));
yr[c*ys1]=(U16)(pk&0xffffu);yr[(c+1)*ys1]=(U16)(pk>>16);}
}
"""

_T3 = (c_void_p, c_void_p, c_void_p)
_T4 = (c_void_p, c_void_p, c_void_p, c_int)
_T5 = (c_void_p, c_void_p, c_void_p, c_int, c_int)
_T8 = (c_void_p, c_void_p, c_void_p, c_longlong, c_longlong, c_longlong, c_longlong, c_longlong)


def _chk(res):
    st, *vals = res
    if int(st):
        raise RuntimeError(f"CUDA error {st}")
    return vals[0] if len(vals) == 1 else vals


@lru_cache(maxsize=None)
def _state(dev):
    with torch.cuda.device(dev):
        torch.cuda.current_stream(dev)
        maj, min_ = torch.cuda.get_device_capability(dev)
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        prog = _chk(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm_h1536_g3v1.cu", 0, [], []))
        try:
            flags = [f"--gpu-architecture=sm_{maj}{min_}".encode(), b"--std=c++17"]
            if int(nvrtc.nvrtcCompileProgram(prog, len(flags), flags)[0]):
                log = bytearray(_chk(nvrtc.nvrtcGetProgramLogSize(prog)))
                _chk(nvrtc.nvrtcGetProgramLog(prog, log))
                raise RuntimeError(log.decode(errors="replace").rstrip("\x00"))
            cubin = bytearray(_chk(nvrtc.nvrtcGetCUBINSize(prog)))
            _chk(nvrtc.nvrtcGetCUBIN(prog, cubin))
        finally:
            _chk(nvrtc.nvrtcDestroyProgram(prog))
        mod = _chk(driver.cuModuleLoadData(cubin))
        def gf(n): return _chk(driver.cuModuleGetFunction(mod, n))
        v4, st = gf(b"rmsnorm_row192_v4"), gf(b"rmsnorm_strided")
        s2, r192, p2 = (
            (gf(b"rmsnorm_split2_96_lp"), gf(b"rmsnorm_row192_lp"), gf(b"rmsnorm_pipe2_96_rev"))
            if maj >= 10 else (None, None, None)
        )
    return mod, maj, sms, s2, r192, p2, v4, st


def _launch(dev, x, w, y, r):
    bf = torch.bfloat16
    if (
        x.dtype != bf or w.dtype != bf or y.dtype != bf
        or x.shape != (r, 1536) or y.shape != (r, 1536) or w.shape != (1536,)
    ):
        xf = x.float()
        y.copy_((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(y.dtype))
        return
    _, maj, sms, s2, r192, p2, v4, st = _state(dev)
    stm = torch.cuda.current_stream(dev).cuda_stream
    xp, wp, yp = x.data_ptr(), w.data_ptr(), y.data_ptr()
    al = xp | wp | yp
    lk = driver.cuLaunchKernel
    if (al & 15) or not (x.is_contiguous() and w.is_contiguous() and y.is_contiguous()):
        _chk(lk(st, r, 1, 1, 128, 1, 1, 0, stm, ((xp, wp, yp, x.stride(0), x.stride(1), w.stride(0), y.stride(0), y.stride(1)), _T8), 0))
        return
    if maj >= 10 and (al & 31) == 0:
        if r <= 18 and abs(xp - yp) >= r * 3072:
            _chk(lk(s2, r, 2, 1, 96, 1, 1, 0, stm, ((xp, wp, yp, 0), _T4), 0))
            return
        if r <= 1024:
            _chk(lk(r192, r, 1, 1, 192, 1, 1, 0, stm, ((xp, wp, yp, 0), _T4), 0))
            return
        _chk(lk(p2, (r + 1) >> 1, 1, 1, 96, 1, 1, 0, stm, ((xp, wp, yp, r, 16 * sms), _T5), 0))
        return
    _chk(lk(v4, r, 1, 1, 192, 1, 1, 0, stm, ((xp, wp, yp), _T3), 0))


def run(hidden_states, weight, output):
    """Compute BF16 RMSNorm (eps=1e-6, H=1536) into pre-allocated output."""
    x, w, y = hidden_states, weight, output
    rows = x.shape[0]
    if rows == 0:
        return
    dev = y.device.index
    if dev is None:
        dev = torch.cuda.current_device()
    if torch.cuda.current_device() != dev:
        with torch.cuda.device(dev):
            _launch(dev, x, w, y, rows)
        return
    _launch(dev, x, w, y, rows)
