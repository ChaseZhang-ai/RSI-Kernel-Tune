# SPDX-License-Identifier: Apache-2.0
"""Destination-passing BF16 RMSNorm for rows of width 1536."""

# Adapted from flashinfer-bench/023_rmsnorm_h1536/submission.py.
# CTA/prefetch/cluster ideas: QianQu/CompoundingKernel-Explorer; PTX arithmetic: RSI-Kernel-Tune.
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
#define CU const U16*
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
#define CH "L2::cache_hint."
#define B128 "L2::128B."
#define L4V(fn,op) DF Vec4 fn(CU p){Vec4 v;asm volatile(op" " R4 ",[%4];":O4:"l"(p));return v;}
#define S4V(fn,op) DF void fn(U16* p,const Vec4& v){asm volatile(op" [%0]," W4 ";"::"l"(p),I4:"memory");}
DF U64 pair_u32(U32 lo,U32 hi){U64 p;asm("mov.b64 %0,{%1,%2};":"=l"(p):"r"(lo),"r"(hi));return p;}
DF float warp_sum(float v){for(int d=16;d>0;d>>=1)v+=__shfl_xor_sync(0xffffffffu,v,d);return v;}
DF float wsum4(const float* a){return warp_sum((a[0]+a[1])+(a[2]+a[3]));}
#define RN(b) (((b)&0x7fffffffu)>0x7f800000u?((b)>>16)|0x40u:(((b)+0x7fffu+(((b)>>16)&1u))>>16)&0xffffu)
DF U32 pk2(float f0,float f1){
#if __CUDA_ARCH__>=800
U32 b;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(b):"f"(f1),"f"(f0));return b;
#else
U32 b0=__float_as_uint(f0),b1=__float_as_uint(f1);return RN(b0)|(RN(b1)<<16);
#endif
}
L4V(ld4g,LG"v4.u32") S4V(st4g,SG"v4.u32")
#if __CUDA_ARCH__>=900
DF void pf4(CU p,int nr,int rows){
if(threadIdx.x==0&&nr<rows){int r=rows-nr;if(r>4)r=4;
asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;"::"l"(p+(size_t)nr*H),"r"(r*(H*2)):"memory");}}
#endif
#if __CUDA_ARCH__>=1000
DF U64 kp(){U64 p;asm("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(p));return p;}
DF U64 sp(){U64 p;asm("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(p));return p;}
DF U64 mk_sc(float inv){U32 u=__float_as_uint(inv);return pair_u32(u,u);}
DF U64 rsc(float s){return mk_sc(rsqrtf(__fmaf_rn(s,INV_H,EPS)));}
// Volatile widening prevents NVVM/ptxas from hoisting weight widening out of persistent loops.
DF U64 widen_tr(U32 u){U64 p;asm volatile("{\n.reg .b32 lo,hi;\nshl.b32 lo,%1,16;\nand.b32 hi,%1,0xffff0000;\nmov.b64 %0,{lo,hi};\n}":"=l"(p):"r"(u));return p;}
DF float ssq(U32 w,float acc){asm("{\n.reg .b16 h0,h1;\nmov.b32 {h0,h1},%1;\nfma.rn.f32.bf16 %0,h0,h0,%0;\nfma.rn.f32.bf16 %0,h1,h1,%0;\n}":"+f"(acc):"r"(w));return acc;}
DF U32 npair(U32 xw,U32 ww,U64 sc,float){
U64 xf=widen_tr(xw),wf=widen_tr(ww),s,p;
asm("mul.rn.f32x2 %0,%1,%2;":"=l"(s):"l"(xf),"l"(sc));
asm("mul.rn.f32x2 %0,%1,%2;":"=l"(p):"l"(s),"l"(wf));
float lo,hi;U32 o;asm("mov.b64 {%0,%1},%2;":"=f"(lo),"=f"(hi):"l"(p));
asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(o):"f"(hi),"f"(lo));return o;
}
#define L8P(fn,op) DF Vec8 fn(CU p,U64 q){Vec8 v;asm volatile(op" " R8 ",[%8],%9;":O8:"l"(p),"l"(q));return v;}
#define L8N(fn,op) DF Vec8 fn(CU p){Vec8 v;asm(op" " R8 ",[%8];":O8:"l"(p));return v;}
#define S8P(fn,op) DF void fn(U16* p,const Vec8& v,U64 q){asm volatile(op" [%0]," W8 ",%9;"::"l"(p),I8,"l"(q):"memory");}
#define S8V(fn,op) DF void fn(U16* p,const Vec8& v){asm volatile(op" [%0]," W8 ";"::"l"(p),I8:"memory");}
#define L4P(fn,op) DF Vec4 fn(CU p,U64 q){Vec4 v;asm volatile(op" " R4 ",[%4],%5;":O4:"l"(p),"l"(q));return v;}
#define L4N(fn,op) DF Vec4 fn(CU p){Vec4 v;asm(op" " R4 ",[%4];":O4:"l"(p));return v;}
#define S4P(fn,op) DF void fn(U16* p,const Vec4& v,U64 q){asm volatile(op" [%0]," W4 ",%5;"::"l"(p),I4,"l"(q):"memory");}
L8P(ld8k,LG EL CH"v8.u32") L8P(ld8s,LG NA CH B128"v8.u32") S8P(st8s,SG NA CH"v8.u32")
L8N(ld8wc,LG EL"v8.u32") L8N(ld8xc,LG B128"v8.u32") L8N(ld8xn,LG NA B128"v8.u32")
S8V(st8p,SG"v8.u32") S8V(st8n,SG NA"v8.u32")
L4P(ld4k,LG EL CH"v4.u32") L4P(ld4s,LG NA CH B128"v4.u32") S4P(st4s,SG NA CH"v4.u32")
L4N(ld4wc,LG EL"v4.u32") L4N(ld4xc,LG B128"v4.u32") L4N(ld4xn,LG NA B128"v4.u32")
S4V(st4p,SG"v4.u32") S4V(st4n,SG NA"v4.u32")
DF void acc8(const Vec8& x,float* a){F(j,8)a[j&3]=ssq(x.v[j],a[j&3]);}
DF void nst8(U16* d,const Vec8& x,const Vec8& w,U64 sc,U64 st){Vec8 o;F(j,8)o.v[j]=npair(x.v[j],w.v[j],sc,0.f);st8s(d,o,st);}
KG(96) void rmsnorm_split2_96(CU x,CU w,U16* y,int rows){
int pt=blockIdx.x>=rows?1:0,row=blockIdx.x-pt*rows,tid=threadIdx.x,wp=tid>>5,ln=tid&31;
int own=pt*768+tid*8,oth=(1-pt)*768+tid*8;CU xr=x+(size_t)row*H;
Vec4 wt=ld4wc(w+own),xo=ld4xc(xr+own),xr2=ld4xc(xr+oth);float a[4]={};
F(j,4){a[j]=ssq(xo.v[j],a[j]);a[j]=ssq(xr2.v[j],a[j]);}
float sum=wsum4(a);__shared__ float sm[3];if(ln==0)sm[wp]=sum;__syncthreads();
U64 sc=rsc((sm[0]+sm[1])+sm[2]);Vec4 out;F(j,4)out.v[j]=npair(xo.v[j],wt.v[j],sc,0.f);
st4p(y+(size_t)row*H+own,out);
}
KG(96) void rmsnorm_full_96(CU x,CU w,U16* y,int){
int row=blockIdx.x,tid=threadIdx.x,wp=tid>>5,ln=tid&31,col=tid*16;
Vec8 wt=ld8wc(w+col),xv=ld8xc(x+(size_t)row*H+col);float a[4]={};acc8(xv,a);
float sum=wsum4(a);__shared__ float sm[3];if(ln==0)sm[wp]=sum;__syncthreads();
U64 sc=rsc((sm[0]+sm[1])+sm[2]);Vec8 out;F(j,8)out.v[j]=npair(xv.v[j],wt.v[j],sc,0.f);
st8p(y+(size_t)row*H+col,out);
}
KG(64) void rmsnorm_warp2_64(CU x,CU w,U16* y,int ztok){
int row=blockIdx.x,tid=threadIdx.x,wp=tid>>5,ln=tid&31,c0=tid*16,c1=1024+tid*8;CU xr=x+(size_t)row*H;
Vec8 w0=ld8wc(w+c0),x0=ld8xn(xr+c0);Vec4 w1=ld4wc(w+c1),x1=ld4xn(xr+c1);
U32 tok=0;F(j,8)tok^=w0.v[j];F(j,4)tok^=w1.v[j];tok&=(U32)ztok;
F(j,8)x0.v[j]|=tok;F(j,4)x1.v[j]|=tok;
float a[4]={};acc8(x0,a);F(j,4)a[j]=ssq(x1.v[j],a[j]);
float sum=wsum4(a);__shared__ float sm[2];if(ln==0)sm[wp]=sum;__syncthreads();
U64 sc=rsc(sm[0]+sm[1]);Vec8 o0;Vec4 o1;
F(j,8)o0.v[j]=npair(x0.v[j],w0.v[j],sc,0.f);F(j,4)o1.v[j]=npair(x1.v[j],w1.v[j],sc,0.f);
U16* yr=y+(size_t)row*H;st8n(yr+c0,o0);st4n(yr+c1,o1);
}
extern "C" __global__ __launch_bounds__(128,4)
void rmsnorm_persistent_regw(CU x,CU w,U16* y,int rows){
int wp=threadIdx.x>>5,ln=threadIdx.x&31,c0=ln*16,c1=c0+512,c2=c0+1024,str=gridDim.x*4;
U64 keep=kp(),strm=sp();Vec8 w0=ld8k(w+c0,keep),w1=ld8k(w+c1,keep),w2=ld8k(w+c2,keep);
for(int br=blockIdx.x*4;br<rows;br+=str){
int row=br+wp;
if(row<rows){
CU xr=x+(size_t)row*H;Vec8 x0=ld8s(xr+c0,strm),x1=ld8s(xr+c1,strm),x2=ld8s(xr+c2,strm);
pf4(x,br+str,rows);float a[4]={};acc8(x0,a);acc8(x1,a);acc8(x2,a);
U64 sc=rsc(wsum4(a));U16* yr=y+(size_t)row*H;
nst8(yr+c0,x0,w0,sc,strm);nst8(yr+c1,x1,w1,sc,strm);nst8(yr+c2,x2,w2,sc,strm);
}}}
#else
DF U64 kp(){return 0;}DF U64 sp(){return 0;}DF U64 mk_sc(float){return 0;}
DF float ssq(U32 w,float a){float f0=__uint_as_float(w<<16),f1=__uint_as_float(w&0xffff0000u);return __fmaf_rn(f1,f1,__fmaf_rn(f0,f0,a));}
DF U32 npair(U32 xw,U32 ww,U64,float inv){
float x0=__uint_as_float(xw<<16),x1=__uint_as_float(xw&0xffff0000u),w0=__uint_as_float(ww<<16),w1=__uint_as_float(ww&0xffff0000u);
return pk2(__fmul_rn(__fmul_rn(x0,inv),w0),__fmul_rn(__fmul_rn(x1,inv),w1));}
DF Vec4 ld4k(CU p,U64){return ld4g(p);}DF Vec4 ld4s(CU p,U64){return ld4g(p);}DF void st4s(U16* p,const Vec4& v,U64){st4g(p,v);}
#endif
extern "C" __global__ __launch_bounds__(128,4)
void rmsnorm_persistent_v4(CU x,CU w,U16* y,int rows){
int wp=threadIdx.x>>5,ln=threadIdx.x&31,str=gridDim.x*4;U64 keep=kp(),strm=sp();Vec4 wc[6];
F(k,6)wc[k]=ld4k(w+ln*8+k*256,keep);
for(int br=blockIdx.x*4;br<rows;br+=str){
int row=br+wp;
if(row<rows){
CU xr=x+(size_t)row*H;Vec4 xc[6];F(k,6)xc[k]=ld4s(xr+ln*8+k*256,strm);
#if __CUDA_ARCH__>=900
pf4(x,br+str,rows);
#endif
float a[4]={};F(k,6){F(j,4)a[j]=ssq(xc[k].v[j],a[j]);}
float inv=rsqrtf(__fmaf_rn(wsum4(a),INV_H,EPS));U64 sc=mk_sc(inv);U16* yr=y+(size_t)row*H;
F(k,6){Vec4 out;F(j,4)out.v[j]=npair(xc[k].v[j],wc[k].v[j],sc,inv);st4s(yr+ln*8+k*256,out,strm);}
}}}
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

_T4 = (c_void_p, c_void_p, c_void_p, c_int)
_T8 = (c_void_p, c_void_p, c_void_p, c_longlong, c_longlong, c_longlong, c_longlong, c_longlong)


def _chk(res):
    st, *vals = res
    if int(st):
        raise RuntimeError(f"CUDA error {st}")
    return vals[0] if len(vals) == 1 else vals


@lru_cache(maxsize=None)
def _lcfg(pref):
    ids = driver.CUlaunchAttributeID
    a0, a1 = driver.CUlaunchAttribute(), driver.CUlaunchAttribute()
    a0.id = ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a0.value.clusterDim.x = a0.value.clusterDim.y = a0.value.clusterDim.z = 1
    a1.id = ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
    a1.value.clusterSchedulingPolicyPreference = driver.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
    attrs = [a0, a1]
    if pref > 1:
        a2 = driver.CUlaunchAttribute()
        a2.id = ids.CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
        a2.value.preferredClusterDim.x = pref
        a2.value.preferredClusterDim.y = a2.value.preferredClusterDim.z = 1
        attrs.append(a2)
    c = driver.CUlaunchConfig()
    c.gridDimY = c.gridDimZ = c.blockDimY = c.blockDimZ = 1
    c.blockDimX, c.sharedMemBytes, c.attrs, c.numAttrs = 96, 0, attrs, len(attrs)
    return c, attrs


@lru_cache(maxsize=None)
def _state(dev):
    with torch.cuda.device(dev):
        torch.cuda.current_stream(dev)
        maj, min_ = torch.cuda.get_device_capability(dev)
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        prog = _chk(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm_h1536_v3.cu", 0, [], []))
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
        v4, st = gf(b"rmsnorm_persistent_v4"), gf(b"rmsnorm_strided")
        s2, f96, w2, rw = (
            (gf(b"rmsnorm_split2_96"), gf(b"rmsnorm_full_96"), gf(b"rmsnorm_warp2_64"), gf(b"rmsnorm_persistent_regw"))
            if maj >= 10 else (None, None, None, None)
        )
    return mod, maj, sms, s2, f96, w2, rw, v4, st


def _launch(dev, x, w, y, r):
    _, maj, sms, s2, f96, w2, rw, v4, st = _state(dev)
    stm = torch.cuda.current_stream(dev).cuda_stream
    xp, wp, yp = x.data_ptr(), w.data_ptr(), y.data_ptr()
    al, bf = xp | wp | yp, torch.bfloat16
    lk, lx = driver.cuLaunchKernel, driver.cuLaunchKernelEx
    if (
        (al & 15) or not (x.is_contiguous() and w.is_contiguous() and y.is_contiguous())
        or x.dtype != bf or w.dtype != bf or y.dtype != bf
        or x.shape != (r, 1536) or y.shape != (r, 1536) or w.shape != (1536,)
    ):
        _chk(lk(st, r, 1, 1, 128, 1, 1, 0, stm, ((xp, wp, yp, x.stride(0), x.stride(1), w.stride(0), y.stride(0), y.stride(1)), _T8), 0))
        return
    if maj >= 10 and (al & 31) == 0:
        if r <= 18 and xp != yp:
            b = 2 * r
            p = 2 if (r <= 7 or (b & 3)) else 4
            cfg, _ = _lcfg(p if b % p == 0 else 1)
            cfg.gridDimX, cfg.hStream = b, stm
            _chk(lx(cfg, s2, ((xp, wp, yp, r), _T4), 0))
            return
        if r <= 64:
            cfg, _ = _lcfg(4 if (r & 3) == 0 else 1)
            cfg.gridDimX, cfg.hStream = r, stm
            _chk(lx(cfg, f96, ((xp, wp, yp, r), _T4), 0))
            return
        if r <= 1024:
            _chk(lk(w2, r, 1, 1, 64, 1, 1, 0, stm, ((xp, wp, yp, 0), _T4), 0))
            return
        _chk(lk(rw, min((r + 3) >> 2, 2 * sms), 1, 1, 128, 1, 1, 0, stm, ((xp, wp, yp, r), _T4), 0))
        return
    _chk(lk(v4, min((r + 3) >> 2, 2 * sms), 1, 1, 128, 1, 1, 0, stm, ((xp, wp, yp, r), _T4), 0))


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
