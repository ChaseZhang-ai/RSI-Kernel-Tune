"""Destination-passing BF16 RMSNorm for hidden size 2048 (Gen 1 Variant 3, NVRTC).

Packed BF16x2 arithmetic and FP32 variance-reduction ideas adapted from
QianQu's CompoundingKernel Explorer (FlashInfer/024_rmsnorm_h2048).
"""

from ctypes import c_int64, c_void_p

from cuda.bindings import driver, nvrtc
import torch


_CUDA = r"""
using U16=unsigned short;using U32=unsigned int;using U64=unsigned long long;using I64=long long;
#define D __device__ __forceinline__
#define R __restrict__
D float rsq(float x){float y;asm("rsqrt.approx.f32 %0,%1;":"=f"(y):"f"(x));return y;}
D float wsum(float v){
#pragma unroll
for(int s=16;s>0;s>>=1)v+=__shfl_xor_sync(0xffffffffu,v,s);
return v;
}
D float b2f(U16 u){return __uint_as_float(((U32)u)<<16);}
D U16 f2b(float v){U16 o;asm("cvt.rn.bf16.f32 %0,%1;":"=h"(o):"f"(v));return o;}
D float wsq(U32 w,float a){return __fmaf_rn(__uint_as_float(w&0xffff0000u),__uint_as_float(w&0xffff0000u),__fmaf_rn(__uint_as_float(w<<16),__uint_as_float(w<<16),a));}
D U32 wnrm(U32 x,U32 w,float inv){
float ol=__fmul_rn(__fmul_rn(__uint_as_float(x<<16),inv),__uint_as_float(w<<16));
float oh=__fmul_rn(__fmul_rn(__uint_as_float(x&0xffff0000u),inv),__uint_as_float(w&0xffff0000u));
U32 o;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(o):"f"(oh),"f"(ol));return o;
}
D float sq4(uint4 v,float s){return wsq(v.w,wsq(v.z,wsq(v.y,wsq(v.x,s))));}
D uint4 nrm4(uint4 x,uint4 w,float inv){return make_uint4(wnrm(x.x,w.x,inv),wnrm(x.y,w.y,inv),wnrm(x.z,w.z,inv),wnrm(x.w,w.w,inv));}
#if __CUDA_ARCH__ >= 1000
D U32 su32(const void*p){return(U32)(__cvta_generic_to_shared(p));}
D U32 elect1(){
U32 p=0,l=0;
asm volatile("{\n.reg .b32 %%rx;\n.reg .pred %%px;\nelect.sync %%rx|%%px,%2;\n@%%px mov.s32 %1,1;\nmov.s32 %0,%%rx;\n}\n":"+r"(l),"+r"(p):"r"(0xffffffffu));
return p;
}
D void binit(U64*b){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(su32(b)):"memory");}
D void btx(U64*b,U32 n){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(su32(b)),"r"(n):"memory");}
D U32 bwait(U64*b,U32 ph){
U32 ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;\nselp.u32 %0,1,0,p;\n}\n":"=r"(ok):"r"(su32(b)),"r"(ph):"memory");return ok;
}
D void g2s(U32 d,const void*s,U32 n,U32 b){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(d),"l"(s),"r"(n),"r"(b):"memory");}
D void g2sh(U32 d,const void*s,U32 n,U32 b,U64 pol){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"::"r"(d),"l"(s),"r"(n),"r"(b),"l"(pol):"memory");}
D U64 pef(){U64 p;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(p));return p;}
D U64 pel(){U64 p;asm volatile("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(p));return p;}
template<int P>D void ld8(const void*p,U32(&w)[8]){
if constexpr(P)asm volatile("ld.global.nc.L1::evict_last.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":"=r"(w[0]),"=r"(w[1]),"=r"(w[2]),"=r"(w[3]),"=r"(w[4]),"=r"(w[5]),"=r"(w[6]),"=r"(w[7]):"l"(p));
else asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":"=r"(w[0]),"=r"(w[1]),"=r"(w[2]),"=r"(w[3]),"=r"(w[4]),"=r"(w[5]),"=r"(w[6]),"=r"(w[7]):"l"(p));
}
template<int M>D void st8(void*p,const U32(&w)[8],U64 pol=0){
if constexpr(M==2)asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.u32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8},%9;"::"l"(p),"r"(w[0]),"r"(w[1]),"r"(w[2]),"r"(w[3]),"r"(w[4]),"r"(w[5]),"r"(w[6]),"r"(w[7]),"l"(pol):"memory");
else if constexpr(M==1)asm volatile("st.global.L1::no_allocate.v8.u32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(p),"r"(w[0]),"r"(w[1]),"r"(w[2]),"r"(w[3]),"r"(w[4]),"r"(w[5]),"r"(w[6]),"r"(w[7]):"memory");
else asm volatile("st.global.v8.u32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(p),"r"(w[0]),"r"(w[1]),"r"(w[2]),"r"(w[3]),"r"(w[4]),"r"(w[5]),"r"(w[6]),"r"(w[7]):"memory");
}
D U64 wprmt(U32 p){U32 l,h;U64 r;asm volatile("prmt.b32 %0,%1,%2,0x1044;":"=r"(l):"r"(p),"r"(0u));asm volatile("prmt.b32 %0,%1,%2,0x3244;":"=r"(h):"r"(p),"r"(0u));asm("mov.b64 %0,{%1,%2};":"=l"(r):"r"(l),"r"(h));return r;}
D U64 wshl(U32 p){U32 l,h;U64 r;asm volatile("shl.b32 %0,%1,16;":"=r"(l):"r"(p));asm volatile("and.b32 %0,%1,0xffff0000;":"=r"(h):"r"(p));asm("mov.b64 %0,{%1,%2};":"=l"(r):"r"(l),"r"(h));return r;}
template<int K>D float sqK(const U32(&x)[K][8]){
U64 e=0,o=0;
#pragma unroll
for(int k=0;k<K;++k){
#pragma unroll
for(int i=0;i<8;i+=2){
U64 a=wprmt(x[k][i]),b=wprmt(x[k][i+1]);
asm("fma.rn.f32x2 %0,%1,%1,%0;":"+l"(e):"l"(a));
asm("fma.rn.f32x2 %0,%1,%1,%0;":"+l"(o):"l"(b));
}}
U64 p;float a,b;asm("add.rn.f32x2 %0,%1,%2;":"=l"(p):"l"(e),"l"(o));asm("mov.b64 {%0,%1},%2;":"=f"(a),"=f"(b):"l"(p));return a+b;
}
D void norm8(U32(&x)[8],const U32(&w)[8],float inv){
U64 sc;U32 ib=__float_as_uint(inv);asm("mov.b64 %0,{%1,%1};":"=l"(sc):"r"(ib));
#pragma unroll
for(int i=0;i<8;++i){
U64 p,q;float a,b;
asm("mul.rn.f32x2 %0,%1,%2;":"=l"(p):"l"(wshl(x[i])),"l"(sc));
asm("mul.rn.f32x2 %0,%1,%2;":"=l"(q):"l"(p),"l"(wshl(w[i])));
asm("mov.b64 {%0,%1},%2;":"=f"(a),"=f"(b):"l"(q));
asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(x[i]):"f"(b),"f"(a));
}}
D void issue_tile(U32(&sx)[2][4][1024],U64(&bar)[2],const U16*xp,I64 B,int s,I64 ti,U64 pol){
I64 r0=ti*4,rem=B-r0;U32 nb=(U32)(rem<4?rem:4)*4096u;
btx(&bar[s],nb);g2sh(su32(&sx[s][0][0]),xp+r0*2048LL,nb,su32(&bar[s]),pol);
}
#endif
extern "C" __global__ __launch_bounds__(256)
void rmsnorm_strided_scalar_kernel(const U16*R xp,const U16*R wp,U16*R yp,I64 B,I64 xrs,I64 xcs,I64 ws,I64 yrs,I64 ycs){
int tid=threadIdx.x,wid=tid>>5,lane=tid&31;__shared__ float sr[8];
for(I64 r=(I64)blockIdx.x;r<B;r+=(I64)gridDim.x){
const U16*xr=xp+r*xrs;U16*yr=yp+r*yrs;float xv[8],ss=0.0f;
#pragma unroll
for(int k=0;k<8;++k){float v=b2f(xr[((I64)(tid+k*256))*xcs]);xv[k]=v;ss=__fmaf_rn(v,v,ss);}
ss=wsum(ss);if(lane==0)sr[wid]=ss;__syncthreads();
float inv=rsq(((sr[0]+sr[1])+(sr[2]+sr[3])+(sr[4]+sr[5])+(sr[6]+sr[7]))*(1.0f/2048.0f)+1e-6f);
#pragma unroll
for(int k=0;k<8;++k){I64 c=(I64)(tid+k*256);yr[c*ycs]=f2b(__fmul_rn(__fmul_rn(xv[k],inv),b2f(wp[c*ws])));}
__syncthreads();
}}
extern "C" __global__ __launch_bounds__(128)
void rmsnorm_contig_u4_kernel(const U16*R xp,const U16*R wp,U16*R yp,I64 B){
int tid=threadIdx.x,wid=tid>>5,lane=tid&31;__shared__ float sr[4];
const uint4*xu=(const uint4*)xp,*wu=(const uint4*)wp;uint4*yu=(uint4*)yp;
for(I64 r=(I64)blockIdx.x;r<B;r+=(I64)gridDim.x){
I64 ro=r*256LL;uint4 x0=xu[ro+tid],x1=xu[ro+tid+128];
float ss=wsum(sq4(x1,sq4(x0,0.0f)));if(lane==0)sr[wid]=ss;__syncthreads();
float inv=rsq(((sr[0]+sr[1])+(sr[2]+sr[3]))*(1.0f/2048.0f)+1e-6f);
yu[ro+tid]=nrm4(x0,wu[tid],inv);yu[ro+tid+128]=nrm4(x1,wu[tid+128],inv);__syncthreads();
}}
extern "C" __global__ __launch_bounds__(128)
void rmsnorm_b1_bulk_kernel(const U16*R xp,const U16*R wp,U16*R yp){
#if __CUDA_ARCH__ >= 1000
int tid=threadIdx.x,wid=tid>>5,lane=tid&31;
__shared__ __align__(16) U32 sx[1024],sw[1024];__shared__ __align__(8) U64 bar;__shared__ float sr[4];
if(wid==0&&elect1()){binit(&bar);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
__syncthreads();
if(wid==0&&elect1()){btx(&bar,8192u);g2s(su32(sx),xp,4096u,su32(&bar));g2s(su32(sw),wp,4096u,su32(&bar));}
while(!bwait(&bar,0)){}
const uint4*sx4=(const uint4*)sx;uint4 x0=sx4[tid*2],x1=sx4[tid*2+1];
U32 xu[1][8]={{x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w}};
float ss=wsum(sqK<1>(xu));if(lane==0)sr[wid]=ss;__syncthreads();
float inv=rsq(((sr[0]+sr[1])+(sr[2]+sr[3]))*(1.0f/2048.0f)+1e-6f);
const uint4*sw4=(const uint4*)sw;uint4 w0=sw4[tid*2],w1=sw4[tid*2+1];
U32 wu[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
norm8(xu[0],wu,inv);st8<0>(yp+tid*16,xu[0]);
#endif
}
extern "C" __global__ __launch_bounds__(32)
void rmsnorm_small_p4_warp_kernel(const U16*R xp,const U16*R wp,U16*R yp){
#if __CUDA_ARCH__ >= 1000
int row=blockIdx.x>>2,part=blockIdx.x&3,lane=threadIdx.x;I64 ro=((I64)row)*2048LL;
U32 t[4][8],wu[8];
#pragma unroll
for(int k=0;k<4;++k)ld8<0>(xp+ro+k*512+lane*16,t[k]);
ld8<1>(wp+part*512+lane*16,wu);
float inv=rsq(wsum(sqK<4>(t))*(1.0f/2048.0f)+1e-6f);
U32 xo[8];
#pragma unroll
for(int k=0;k<4;++k)if(k==part){
#pragma unroll
for(int i=0;i<8;++i)xo[i]=t[k][i];
}
norm8(xo,wu,inv);st8<0>(yp+ro+part*512+lane*16,xo);
#endif
}
extern "C" __global__ __launch_bounds__(32)
void rmsnorm_small_p1_warp_kernel(const U16*R xp,const U16*R wp,U16*R yp){
#if __CUDA_ARCH__ >= 1000
int lane=threadIdx.x;I64 ro=((I64)blockIdx.x)*2048LL;U32 xu[4][8];
#pragma unroll
for(int k=0;k<4;++k)ld8<0>(xp+ro+k*512+lane*16,xu[k]);
float inv=rsq(wsum(sqK<4>(xu))*(1.0f/2048.0f)+1e-6f);
#pragma unroll
for(int k=0;k<4;++k){U32 wu[8];ld8<1>(wp+k*512+lane*16,wu);norm8(xu[k],wu,inv);st8<1>(yp+ro+k*512+lane*16,xu[k]);}
#endif
}
extern "C" __global__ __launch_bounds__(128, 6)
void rmsnorm_large_bulk_kernel(const U16*R xp,const U16*R wp,U16*R yp,I64 B){
#if __CUDA_ARCH__ >= 1000
int tid=threadIdx.x,wid=tid>>5,lane=tid&31;I64 tt=(B+3)/4;if((I64)blockIdx.x>=tt)return;
I64 mt=(tt-(I64)blockIdx.x+(I64)gridDim.x-1)/(I64)gridDim.x;
__shared__ __align__(16) U32 sw[1024],sx[2][4][1024];__shared__ __align__(8) U64 bar[2],bar_w;
U64 pol_s=pef();
if(wid==0&&elect1()){binit(&bar_w);binit(&bar[0]);binit(&bar[1]);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
__syncthreads();
if(wid==0&&elect1()){U64 pol_k=pel();btx(&bar_w,4096u);g2sh(su32(sw),wp,4096u,su32(&bar_w),pol_k);issue_tile(sx,bar,xp,B,0,(I64)blockIdx.x,pol_s);}
while(!bwait(&bar_w,0)){}
__syncthreads();
const uint4*sw4=(const uint4*)sw;
for(I64 idx=0;idx<mt;++idx){
int cur=(int)(idx&1),par=(int)((idx>>1)&1);
if(idx+1<mt&&wid==0&&elect1())issue_tile(sx,bar,xp,B,cur^1,(I64)blockIdx.x+(idx+1)*(I64)gridDim.x,pol_s);
while(!bwait(&bar[cur],par)){}
I64 row=((I64)blockIdx.x+idx*(I64)gridDim.x)*4+wid;
if(row<B){
const uint4*sx4=(const uint4*)(&sx[cur][wid][0]);U32 xu[4][8];
#pragma unroll
for(int k=0;k<4;++k){
uint4 a=sx4[k*64+lane*2],b=sx4[k*64+lane*2+1];
xu[k][0]=a.x;xu[k][1]=a.y;xu[k][2]=a.z;xu[k][3]=a.w;xu[k][4]=b.x;xu[k][5]=b.y;xu[k][6]=b.z;xu[k][7]=b.w;
}
float inv=rsq(wsum(sqK<4>(xu))*(1.0f/2048.0f)+1e-6f);
U16*yr=yp+row*2048LL;
#pragma unroll
for(int k=0;k<4;++k){
uint4 w0=sw4[k*64+lane*2],w1=sw4[k*64+lane*2+1];
U32 wu[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
norm8(xu[k],wu,inv);st8<2>(yr+k*512+lane*16,xu[k],pol_s);
}}
asm volatile("fence.proxy.async.shared::cta;":::"memory");
__syncthreads();
}
#endif
}
"""


_KERNELS = (
    "rmsnorm_strided_scalar_kernel",
    "rmsnorm_contig_u4_kernel",
    "rmsnorm_b1_bulk_kernel",
    "rmsnorm_small_p4_warp_kernel",
    "rmsnorm_small_p1_warp_kernel",
    "rmsnorm_large_bulk_kernel",
)
_T3P = (c_void_p, c_void_p, c_void_p)
_T3PI = (c_void_p, c_void_p, c_void_p, c_int64)
_TSTR = (c_void_p, c_void_p, c_void_p, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64)
_TYPES = (_TSTR, _T3PI, _T3P, _T3P, _T3P, _T3PI)
_CACHE = {}


def _chk(res):
    code, *vals = res
    if int(code):
        raise RuntimeError(f"CUDA error {code}")
    return vals[0] if len(vals) == 1 else vals


def _init_dev(dev):
    with torch.cuda.device(dev):
        major, minor = torch.cuda.get_device_capability(dev)
        sm_cnt = torch.cuda.get_device_properties(dev).multi_processor_count
        _chk(driver.cuCtxGetCurrent())
        prog = _chk(nvrtc.nvrtcCreateProgram(_CUDA.encode(), b"rmsnorm.cu", 0, [], []))
        try:
            opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17"]
            st = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
            if int(st):
                log = bytearray(_chk(nvrtc.nvrtcGetProgramLogSize(prog)))
                _chk(nvrtc.nvrtcGetProgramLog(prog, log))
                raise RuntimeError(log.decode(errors="replace").strip("\x00"))
            cubin = bytearray(_chk(nvrtc.nvrtcGetCUBINSize(prog)))
            _chk(nvrtc.nvrtcGetCUBIN(prog, cubin))
        finally:
            _chk(nvrtc.nvrtcDestroyProgram(prog))
        mod = _chk(driver.cuModuleLoadData(cubin))
        fns = tuple(_chk(driver.cuModuleGetFunction(mod, k.encode())) for k in _KERNELS)
    return major, sm_cnt, fns, mod


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return
    dev = hidden_states.device
    didx = dev.index if dev.index is not None else 0
    ent = _CACHE.get(didx)
    if ent is None:
        ent = _init_dev(dev)
        _CACHE[didx] = ent
    cc_major, sm_cnt, fns, _ = ent

    stream = torch.cuda.current_stream(dev).cuda_stream
    xp, wp, yp = hidden_states.data_ptr(), weight.data_ptr(), output.data_ptr()
    xs0, xs1 = hidden_states.stride()
    ys0, ys1 = output.stride()
    ws0 = weight.stride(0)
    is_contig = xs1 == 1 and ys1 == 1 and ws0 == 1 and (batch == 1 or (xs0 == 2048 and ys0 == 2048))
    amask = xp | wp | yp

    if cc_major < 10 or not is_contig or (amask & 15):
        g = batch if batch < 1048576 else 1048576
        vals = (xp, wp, yp, batch, xs0, xs1, ws0, ys0, ys1)
        _chk(driver.cuLaunchKernel(fns[0], g, 1, 1, 256, 1, 1, 0, stream, (vals, _TYPES[0]), 0))
        return
    if amask & 31:
        g = batch if batch < 1048576 else 1048576
        _chk(driver.cuLaunchKernel(fns[1], g, 1, 1, 128, 1, 1, 0, stream, ((xp, wp, yp, batch), _TYPES[1]), 0))
        return
    if batch == 1:
        _chk(driver.cuLaunchKernel(fns[2], 1, 1, 1, 128, 1, 1, 0, stream, ((xp, wp, yp), _TYPES[2]), 0))
        return
    if batch <= (sm_cnt // 4):
        _chk(driver.cuLaunchKernel(fns[3], batch * 4, 1, 1, 32, 1, 1, 0, stream, ((xp, wp, yp), _TYPES[3]), 0))
        return
    if batch <= 256:
        _chk(driver.cuLaunchKernel(fns[4], batch, 1, 1, 32, 1, 1, 0, stream, ((xp, wp, yp), _TYPES[4]), 0))
        return
    tot = (batch + 3) >> 2
    mc = sm_cnt * 6
    g = tot if tot < mc else mc
    _chk(driver.cuLaunchKernel(fns[5], g, 1, 1, 128, 1, 1, 0, stream, ((xp, wp, yp, batch), _TYPES[5]), 0))
