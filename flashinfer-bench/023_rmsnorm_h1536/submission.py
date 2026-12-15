# SPDX-License-Identifier: Apache-2.0
"""Destination-passing BF16 RMSNorm for rows of width 1536."""

# Adapted from flashinfer-bench/023_rmsnorm_h1536/submission.py.
# CTA/prefetch/PTX/PDL ideas: QianQu/CompoundingKernel-Explorer; RSI-Kernel-Tune.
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
using CU=const U16*;
#define F(i,n) _Pragma("unroll") for(int i=0;i<n;++i)
#define O4(a) "=r"(a.v[0]),"=r"(a.v[1]),"=r"(a.v[2]),"=r"(a.v[3])
#define I4(a) "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3])
#define O8(a) O4(a),"=r"(a.v[4]),"=r"(a.v[5]),"=r"(a.v[6]),"=r"(a.v[7])
#define I8(a) I4(a),"r"(a.v[4]),"r"(a.v[5]),"r"(a.v[6]),"r"(a.v[7])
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
DF U64 pair_u32(U32 lo,U32 hi){U64 p;asm("mov.b64 %0,{%1,%2};":"=l"(p):"r"(lo),"r"(hi));return p;}
DF float sum_hw(float v){
float a=__shfl_xor_sync(0xffffffffu,v,2),b=__shfl_xor_sync(0xffffffffu,v,4),c=__shfl_xor_sync(0xffffffffu,v,6);
v=(v+a)+(b+c);
a=__shfl_xor_sync(0xffffffffu,v,8);b=__shfl_xor_sync(0xffffffffu,v,16);c=__shfl_xor_sync(0xffffffffu,v,24);
return (v+a)+(b+c);
}
DF float rms_inv(float s){float inv;asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(inv):"f"(__fmaf_rn(s,INV_H,EPS)));return inv;}
DF U64 rsc(float s){U32 u=__float_as_uint(rms_inv(s));return pair_u32(u,u);}
#define RN(b) (((b)&0x7fffffffu)>0x7f800000u?((b)>>16)|0x40u:(((b)+0x7fffu+(((b)>>16)&1u))>>16)&0xffffu)
DF U32 pk2(float f0,float f1){
#if __CUDA_ARCH__>=800
U32 b;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(b):"f"(f1),"f"(f0));return b;
#else
U32 b0=__float_as_uint(f0),b1=__float_as_uint(f1);return RN(b0)|(RN(b1)<<16);
#endif
}
DF Vec4 ld4g(CU p){Vec4 v;asm volatile(LG"v4.b32 " R4 ",[%4];":O4(v):"l"(p));return v;}
DF void st4g(U16* p,const Vec4& v){asm volatile(SG"v4.b32 [%0]," W4 ";"::"l"(p),I4(v):"memory");}
DF float sm6_tot(const float* sm){
float4 s0=*(const float4*)sm;float2 s1=*(const float2*)(sm+4);
return ((s0.x+s0.y)+(s0.z+s0.w))+(s1.x+s1.y);
}
DF float sm12_tot(const float* sm){
float4 s0=*(const float4*)sm,s1=*(const float4*)(sm+4),s2=*(const float4*)(sm+8);
return ((s0.x+s0.y)+(s0.z+s0.w))+((s1.x+s1.y)+(s1.z+s1.w))+((s2.x+s2.y)+(s2.z+s2.w));
}
#if __CUDA_ARCH__>=1000
DF float ssq(U32 w,float acc){
asm("{\n.reg .b16 h0,h1;\nmov.b32 {h0,h1},%1;\nfma.rn.f32.bf16 %0,h0,h0,%0;\nfma.rn.f32.bf16 %0,h1,h1,%0;\n}":"+f"(acc):"r"(w));
return acc;
}
DF U32 norm_word_mixed(U32 xw,U32 ww,U64 sc){
U32 out;
asm("{\n.reg .b16 x0,x1,w0,w1;\n.reg .f32 p0,p1,z;\n.reg .b64 pv,y;\n"
    "mov.f32 z,0F00000000;\nmov.b32 {x0,x1},%1;\nmov.b32 {w0,w1},%2;\n"
    "fma.rn.f32.bf16 p0,x0,w0,z;\nfma.rn.f32.bf16 p1,x1,w1,z;\n"
    "mov.b64 pv,{p0,p1};\nmul.rn.f32x2 y,pv,%3;\n"
    "mov.b64 {p0,p1},y;\ncvt.rn.bf16x2.f32 %0,p1,p0;\n}"
    :"=r"(out):"r"(xw),"r"(ww),"l"(sc));
return out;
}
#else
DF float ssq(U32 w,float a){
float f0=__uint_as_float(w<<16),f1=__uint_as_float(w&0xffff0000u);
return __fmaf_rn(f1,f1,__fmaf_rn(f0,f0,a));
}
DF U32 norm_word_mixed(U32 xw,U32 ww,U64 sc){
float inv=__uint_as_float((U32)sc),x0=__uint_as_float(xw<<16),x1=__uint_as_float(xw&0xffff0000u);
float w0=__uint_as_float(ww<<16),w1=__uint_as_float(ww&0xffff0000u);
return pk2(__fmul_rn(__fmul_rn(x0,inv),w0),__fmul_rn(__fmul_rn(x1,inv),w1));
}
#endif
DF Vec4 r192_norm(const Vec4& xv,const Vec4& wt,int wp,int ln){
float a[4]={};F(j,4)a[j]=ssq(xv.v[j],a[j]);
float v=sum_hw((a[0]+a[1])+(a[2]+a[3]));
__shared__ __align__(16) float sm[12];
if(ln<2)sm[wp*2+ln]=v;
__syncthreads();
U64 sc=rsc(sm12_tot(sm));
Vec4 out;F(j,4)out.v[j]=norm_word_mixed(xv.v[j],wt.v[j],sc);
return out;
}
#if __CUDA_ARCH__>=1000
DF Vec8 ld8xs(CU p){Vec8 v;asm volatile(LG NA EF2"v8.b32 " R8 ",[%8];":O8(v):"l"(p));return v;}
DF Vec8 ld8wk(CU p){Vec8 v;asm(LG EL"v8.b32 " R8 ",[%8];":O8(v):"l"(p));return v;}
DF void st4s(U16* p,const Vec4& v){asm volatile(SG NA"v4.b32 [%0]," W4 ";"::"l"(p),I4(v):"memory");}
DF void st8s(U16* p,const Vec8& v){asm volatile(SG NA EF2"v8.b32 [%0]," W8 ";"::"l"(p),I8(v):"memory");}
DF void acc8(const Vec8& x,float* a){F(j,8)a[j&3]=ssq(x.v[j],a[j&3]);}
DF void s2_tail(const Vec4& x0,const Vec4& x1,const Vec4& wt,U16* yp,int wp,int ln){
float a[4]={};F(j,4){a[j]=ssq(x0.v[j],a[j]);a[j]=ssq(x1.v[j],a[j]);}
float v=sum_hw((a[0]+a[1])+(a[2]+a[3]));
__shared__ __align__(16) float sm[6];
if(ln<2)sm[wp*2+ln]=v;
__syncthreads();
U64 sc=rsc(sm6_tot(sm));
Vec4 out;F(j,4)out.v[j]=norm_word_mixed(x0.v[j],wt.v[j],sc);
st4g(yp,out);
}
#define PIN_S2(L) asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q,%15,0;\n@!q bra " #L ";\n" LG B128"v4.b32 {%4,%5,%6,%7},[%13];\n" LG B128"v4.b32 {%8,%9,%10,%11},[%14];\n" LG EL"v4.b32 {%0,%1,%2,%3},[%12];\n" #L ":\n}":O4(wt),O4(x0),O4(x1):"l"(pw),"l"(p0),"l"(p1),"r"(guard):"memory")
KG(96) void rmsnorm_split2_96_fp(CU x,CU w,U16* y,int rows,int guard){
int pt=(int)blockIdx.x>=rows?1:0,row=(int)blockIdx.x-pt*rows,tid=threadIdx.x;
int own=pt*768+tid*8,oth=(1-pt)*768+tid*8;
CU xr=x+(U64)row*H,pw=w+own,p0=xr+own,p1=xr+oth;
Vec4 wt,x0,x1;PIN_S2(SKIP_S2F);
s2_tail(x0,x1,wt,y+(U64)row*H+own,tid>>5,tid&31);
}
KG(96) void rmsnorm_split2_96_pdl(CU x,CU w,U16* y,int rows,int guard){
int pt=(int)blockIdx.x>=rows?1:0,row=(int)blockIdx.x-pt*rows,tid=threadIdx.x;
int own=pt*768+tid*8,oth=(1-pt)*768+tid*8;
CU xr=x+(U64)row*H;
if(tid<24)asm volatile("prefetch.global.L2 [%0];"::"l"(xr+tid*64));
if(tid>=24&&tid<36)asm volatile("prefetch.global.L2 [%0];"::"l"(w+pt*768+(tid-24)*64));
asm volatile("griddepcontrol.launch_dependents;":::"memory");
U64 dep=0;asm volatile("griddepcontrol.wait; mov.u64 %0,0;":"=l"(dep)::"memory");
CU pw=w+own+dep,p0=xr+own+dep,p1=xr+oth+dep;
Vec4 wt,x0,x1;PIN_S2(SKIP_S2P);
s2_tail(x0,x1,wt,y+(U64)row*H+own,tid>>5,tid&31);
}
KG(192) void rmsnorm_row192_pdl(CU x,CU w,U16* y,int guard){
int row=blockIdx.x,tid=threadIdx.x,col=tid*8;
CU xr=x+(U64)row*H;
if(tid<24)asm volatile("prefetch.global.L2 [%0];"::"l"(xr+tid*64));
if(tid>=24&&tid<48)asm volatile("prefetch.global.L2 [%0];"::"l"(w+(tid-24)*64));
asm volatile("griddepcontrol.launch_dependents;":::"memory");
U64 dep=0;
asm volatile("griddepcontrol.wait; mov.u64 %0,0;":"=l"(dep)::"memory");
CU pw=w+col+dep,px=xr+col+dep;
Vec4 wt,xv;
asm volatile(
  "{\n.reg .pred q;\nsetp.ne.b32 q,%10,0;\n@!q bra SKIP_R192;\n"
  LG NA B128"v4.b32 {%4,%5,%6,%7},[%9];\n"
  LG EL"v4.b32 {%0,%1,%2,%3},[%8];\n"
  "SKIP_R192:\n}"
  :O4(wt),O4(xv):"l"(pw),"l"(px),"r"(guard):"memory");
st4s(y+(U64)row*H+col,r192_norm(xv,wt,tid>>5,tid&31));
}
extern "C" __global__ __launch_bounds__(96,20)
void rmsnorm_row96_stream_maxocc_v2(CU x,CU w,U16* y,int rows,int la){
int row=rows-1-(int)blockIdx.x,tid=threadIdx.x,wp=tid>>5,ln=tid&31,col=tid*16;
Vec8 xv=ld8xs(x+(U64)row*H+col);
if(tid==0&&row>=la)asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;"::"l"(x+(U64)(row-la)*H),"r"(H*2):"memory");
Vec8 wt=ld8wk(w+col);
float a[4]={};acc8(xv,a);
float v=sum_hw((a[0]+a[1])+(a[2]+a[3]));
__shared__ __align__(16) float sm[6];
if(ln<2)sm[wp*2+ln]=v;
__syncthreads();
U64 sc=rsc(sm6_tot(sm));
Vec8 out;F(j,8)out.v[j]=norm_word_mixed(xv.v[j],wt.v[j],sc);
st8s(y+(U64)row*H+col,out);
}
#endif
KG(192) void rmsnorm_row192_v4(CU x,CU w,U16* y,int){
int row=blockIdx.x,tid=threadIdx.x,col=tid*8;
st4g(y+(U64)row*H+col,r192_norm(ld4g(x+(U64)row*H+col),ld4g(w+col),tid>>5,tid&31));
}
KG(128) void rmsnorm_strided(CU x,CU w,U16* y,long long xs0,long long xs1,long long ws,long long ys0,long long ys1){
long long row=(long long)blockIdx.x;int tid=threadIdx.x,wp=tid>>5,ln=tid&31;
CU xr=x+row*xs0;U16* yr=y+row*ys0;float xv0[6],xv1[6],a0=0.f,a1=0.f;
F(k,6){long long c=tid*2+k*256;
float f0=__uint_as_float((U32)xr[c*xs1]<<16),f1=__uint_as_float((U32)xr[(c+1)*xs1]<<16);
xv0[k]=f0;xv1[k]=f1;a0=__fmaf_rn(f0,f0,a0);a1=__fmaf_rn(f1,f1,a1);}
float v=sum_hw(a0+a1);__shared__ __align__(16) float sm[8];if(ln<2)sm[wp*2+ln]=v;__syncthreads();
float4 s0=*(const float4*)sm,s1=*(const float4*)(sm+4);
float inv=rms_inv(((s0.x+s0.y)+(s0.z+s0.w))+((s1.x+s1.y)+(s1.z+s1.w)));
F(k,6){long long c=tid*2+k*256;
float w0=__uint_as_float((U32)w[c*ws]<<16),w1=__uint_as_float((U32)w[(c+1)*ws]<<16);
U32 pk=pk2(__fmul_rn(__fmul_rn(xv0[k],inv),w0),__fmul_rn(__fmul_rn(xv1[k],inv),w1));
yr[c*ys1]=(U16)(pk&0xffffu);yr[(c+1)*ys1]=(U16)(pk>>16);}
}
"""

_SMEM = 100 * 1024
_T4 = (c_void_p, c_void_p, c_void_p, c_int)
_T5 = (c_void_p, c_void_p, c_void_p, c_int, c_int)
_T8 = (c_void_p, c_void_p, c_void_p, c_longlong, c_longlong, c_longlong, c_longlong, c_longlong)


def _chk(res):
    st, *vals = res
    if int(st): raise RuntimeError(f"CUDA error {st}")
    return vals[0] if len(vals) == 1 else vals


@lru_cache(maxsize=None)
def _lcfg(pref, pdl, blk, smem):
    ids, LA, attrs = driver.CUlaunchAttributeID, driver.CUlaunchAttribute, []
    if pref > 0:
        a0, a1 = LA(), LA()
        a0.id = ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a0.value.clusterDim.x = a0.value.clusterDim.y = a0.value.clusterDim.z = 1
        a1.id = ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
        a1.value.clusterSchedulingPolicyPreference = driver.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
        attrs.extend((a0, a1))
        if pref > 1:
            a2 = LA()
            a2.id = ids.CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
            a2.value.preferredClusterDim.x, a2.value.preferredClusterDim.y, a2.value.preferredClusterDim.z = pref, 1, 1
            attrs.append(a2)
    if pdl:
        ap = LA(); ap.id = ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        ap.value.programmaticStreamSerializationAllowed = 1; attrs.append(ap)
    c = driver.CUlaunchConfig(); c.gridDimY = c.gridDimZ = c.blockDimY = c.blockDimZ = 1
    c.blockDimX, c.sharedMemBytes, c.attrs, c.numAttrs = blk, smem, attrs, len(attrs)
    return c, attrs


@lru_cache(maxsize=None)
def _state(dev):
    with torch.cuda.device(dev):
        torch.cuda.current_stream(dev)
        maj, min_ = torch.cuda.get_device_capability(dev)
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        prog = _chk(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm_h1536_g4v3.cu", 0, [], []))
        try:
            flags = [f"--gpu-architecture=sm_{maj}{min_}".encode(), b"--std=c++17", b"--ftz=true", b"--prec-div=false", b"--prec-sqrt=false"]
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
        if maj >= 10:
            s2f, s2p = gf(b"rmsnorm_split2_96_fp"), gf(b"rmsnorm_split2_96_pdl")
            r192, mo = gf(b"rmsnorm_row192_pdl"), gf(b"rmsnorm_row96_stream_maxocc_v2")
            fa = driver.CUfunction_attribute
            for fn in (s2f, s2p):
                _chk(driver.cuFuncSetAttribute(fn, fa.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _SMEM))
                _chk(driver.cuFuncSetAttribute(fn, fa.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100))
        else:
            s2f = s2p = r192 = mo = None
    return mod, maj, sms, s2f, s2p, r192, mo, v4, st


def _launch(dev, x, w, y, r):
    _, maj, sms, s2f, s2p, r192, mo, v4, st = _state(dev)
    stm = torch.cuda.current_stream(dev).cuda_stream
    xp, wp, yp = x.data_ptr(), w.data_ptr(), y.data_ptr()
    al, bf, lk, lx = xp | wp | yp, torch.bfloat16, driver.cuLaunchKernel, driver.cuLaunchKernelEx
    if (al & 15) or not (x.is_contiguous() and w.is_contiguous() and y.is_contiguous()) or x.dtype != bf or w.dtype != bf or y.dtype != bf or x.shape != (r, 1536) or y.shape != (r, 1536) or w.shape != (1536,):
        _chk(lk(st, r, 1, 1, 128, 1, 1, 0, stm, ((xp, wp, yp, x.stride(0), x.stride(1), w.stride(0), y.stride(0), y.stride(1)), _T8), 0))
        return
    if maj >= 10 and (al & 31) == 0:
        na = abs(xp - yp) >= r * 3072
        if r == 1 and na:
            c, _ = _lcfg(2, False, 96, _SMEM); c.gridDimX, c.hStream = 2, stm
            _chk(lx(c, s2f, ((xp, wp, yp, 1, 1), _T5), 0)); return
        if r <= 64 and na:
            b = 2 * r; c, _ = _lcfg(4 if (b & 3) == 0 else 2, True, 96, _SMEM); c.gridDimX, c.hStream = b, stm
            _chk(lx(c, s2p, ((xp, wp, yp, r, 1), _T5), 0)); return
        if r <= 1024:
            c, _ = _lcfg(0, True, 192, 0); c.gridDimX, c.hStream = r, stm
            _chk(lx(c, r192, ((xp, wp, yp, 1), _T4), 0)); return
        _chk(lk(mo, r, 1, 1, 96, 1, 1, 0, stm, ((xp, wp, yp, r, 16 * sms), _T5), 0)); return
    _chk(lk(v4, r, 1, 1, 192, 1, 1, 0, stm, ((xp, wp, yp, r), _T4), 0))


def run(hidden_states, weight, output):
    """Compute BF16 RMSNorm (eps=1e-6, H=1536) into pre-allocated output."""
    x, w, y = hidden_states, weight, output
    rows = x.shape[0]
    if rows == 0: return
    dev = y.device.index
    if dev is None: dev = torch.cuda.current_device()
    if torch.cuda.current_device() != dev:
        with torch.cuda.device(dev): _launch(dev, x, w, y, rows)
        return
    _launch(dev, x, w, y, rows)
