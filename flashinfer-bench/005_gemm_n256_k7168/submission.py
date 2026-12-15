# SPDX-License-Identifier: Apache-2.0
"""FP16 GEMM 005_gemm_n256_k7168 (NVRTC PTX tcgen05 cta_group::1 + DSMEM).
Small-M DSMEM: QianQu CompoundingKernel Explorer; TMA/tcgen05: RSI-Kernel-Tune.
"""
from ctypes import CDLL,POINTER as P,addressof as ao,c_byte,c_int as ci,c_uint32 as u32,c_uint64 as u64,c_void_p as vp
from functools import lru_cache
import torch,triton,triton.language as tl
from cuda.bindings import driver as D,nvrtc as N

_CUDA=r"""
#define DI __device__ __forceinline__
#define UR _Pragma("unroll")
#define AV asm volatile
#define A0(s) AV(s:::"memory")
#define F(i,n) UR for(int i=0;i<(n);++i)
#define IC if constexpr
#define SH __shared__
#define SY __syncthreads()
#define SW __syncwarp()
#define SA ".sync.aligned"
#define SC ".shared::cluster"
#define ST ".shared::cta"
#define MB "mbarrier"
#define TG "tcgen05."
#define CB "cp.async.bulk."
#define GM const __grid_constant__ M
#define TB (*(volatile U*)&th)
#define FU __float_as_uint
#define UF __uint_as_float
#define LD32(o,v,p) asm(o ".v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":"=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3]),"=r"(v.x[4]),"=r"(v.x[5]),"=r"(v.x[6]),"=r"(v.x[7]):"l"(p))
#define MBW(s,b,p) AV("{.reg .pred q;W:" MB ".try_wait.parity.acquire." s ST ".b64 q,[%0],%1;@!q bra W;}"::"r"(su(b)),"r"(p):"memory")
#define MC(b,p) MBW("cluster",b,p)
#define MT(b,p) MBW("cta",b,p)
#define U1 _Pragma("unroll 1")
#define B1 A0("bar.sync 1,128;")
#define MBA(b) AV(MB ".arrive" ST ".b64 _,[%0];"::"r"(su(b)):"memory")
#define O(k) "=r"((v)[k])
#define O8(k) O(k),O(k+1),O(k+2),O(k+3),O(k+4),O(k+5),O(k+6),O(k+7)
#define TML32(a,v) AV(TG "ld" SA ".32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},[%32];":O8(0),O8(8),O8(16),O8(24):"r"(a):"memory")
#define TLD(d,t,x,y,b) AV(CB "tensor.2d" SC ".global.tile." MB "::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(d),"l"(t),"r"(x),"r"(y),"r"(b):"memory")
#define TMMA(d,a,b,i,c) AV("{.reg .pred p;setp.ne.b32 p,%4,0;" TG "mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p;}"::"r"(d),"l"(a),"l"(b),"r"(i),"r"((U)(c)):"memory")
#define TALL(n) AV(TG "alloc.cta_group::1" SA ST ".b32 [%0],%1;" TG "relinquish_alloc_permit.cta_group::1" SA ";"::"r"(su(&th)),"r"(n):"memory")
#define TDE(t,n) AV(TG "dealloc.cta_group::1" SA ".b32 %0,%1;"::"r"(t),"r"(n):"memory")
#define MBI(b,c) AV(MB ".init" ST ".b64 [%0],%1;"::"r"(su(b)),"r"(c):"memory")
#define MBTX(b,n) AV(MB ".arrive.expect_tx" ST ".b64 _,[%0],%1;"::"r"(su(b)),"r"(n):"memory")
#define CA A0("barrier.cluster.arrive.relaxed.aligned;")
#define CW A0("barrier.cluster.wait.acquire.aligned;")
#define TFB A0(TG "fence::before_thread_sync;")
#define TFA A0(TG "fence::after_thread_sync;")
#define TWL A0(TG "wait::ld" SA ";")
#define PF(p) AV("prefetch.tensormap [%0];"::"l"(p):"memory")
#define SG2(p,a,b) AV("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(a),"r"(b):"memory")
#define SG4(p,a,b,c,d) AV("st.global.v4.b32 [%0],{%1,%2,%3,%4};"::"l"(p),"r"(a),"r"(b),"r"(c),"r"(d):"memory")
#define TCM1(b) AV(TG "commit.cta_group::1." MB "::arrive::one" SC ".b64 [%0];"::"r"(su(b)):"memory")
using U=unsigned;using L=unsigned long long;using H=unsigned short;
constexpr int K=7168,N=256;constexpr U HI=0x40004040u;
struct alignas(64) M{L b[16];};
struct V{U x[8];};
struct alignas(16) Q{float x,y,z,w;DI void a(const Q&r){x+=r.x;y+=r.y;z+=r.z;w+=r.w;}};
DI U su(const void*p){return(U)__cvta_generic_to_shared(p);}
DI U dl(U s){return((s>>4)&0x3FFFu)|(1u<<16);}
DI U mp(U a,U r){U d;asm("mapa" SC ".u32 %0,%1,%2;":"=r"(d):"r"(a),"r"(r));return d;}
DI U e1(){U p;AV("{.reg .b32 x;.reg .pred q;elect.sync x|q,%1;selp.b32 %0,1,0,q;}":"=r"(p):"r"(~0u));return p;}
DI U pk(float a,float b){U r;asm("cvt.rn.f16x2.f32 %0,%2,%1;":"=r"(r):"f"(a),"f"(b));return r;}
template<int W>DI V ld(const H*p){V v;IC(W)LD32("ld.global.nc.L1::no_allocate.L2::256B",v,p);else LD32("ld.global.nc.L1::evict_last",v,p);return v;}
DI void m2(float&a,float&b,U x,U y){asm("{.reg .b16 a0,a1,b0,b1;mov.b32 {a0,a1},%2;mov.b32 {b0,b1},%3;fma.rn.f32.f16 %0,a0,b0,%0;fma.rn.f32.f16 %1,a1,b1,%1;}":"+f"(a),"+f"(b):"r"(x),"r"(y));}
DI void s4(U d,U a,U b,U c,U e,U m){AV("st.async" SC "." MB "::complete_tx::bytes.v4.b32 [%0],{%1,%2,%3,%4},[%5];"::"r"(d),"r"(a),"r"(b),"r"(c),"r"(e),"r"(m):"memory");}
DI void mm(float*d,const V&l0,const V&l1,const V&rh){UR for(int w=0;w<8;w+=2)asm("mma" SA ".m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(l0.x[w]),"r"(l1.x[w]),"r"(l0.x[w+1]),"r"(l1.x[w+1]),"r"(rh.x[w]),"r"(rh.x[w+1]));}
DI void arm(L*b,U n){MBI(b,1);A0("fence.mbarrier_init.release.cluster;");MBTX(b,n);}

__global__ __launch_bounds__(224,2)
void gemv(const H*A,const H*B,H*C,int){
SH float pt[7];int x=threadIdx.x,w0=blockIdx.x,k0=16*x,k1=k0+3584;
V a0=ld<0>(A+k0),a1=ld<0>(A+k1),b0=ld<1>(B+(L)w0*K+k0),b1=ld<1>(B+(L)w0*K+k1);
float s0=0,s1=0,s2=0,s3=0;
F(i,8){m2(s0,s1,a0.x[i],b0.x[i]);m2(s2,s3,a1.x[i],b1.x[i]);}
float r=(s0+s1)+(s2+s3);
UR for(int o=16;o>=1;o>>=1)r+=__shfl_down_sync(~0u,r,o);
if((x&31)==0)pt[x>>5]=r;
SY;if(x==0){float u=0.f;F(w,7)u+=pt[w];H h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(u));C[w0]=h;}}

template<int TM,int TN,int C_,int W,int Sw>__global__ __cluster_dims__(C_,1,1) __launch_bounds__(32*W,2)
void gcl(const H*A,const H*B,H*C,int m){
constexpr int PN=TN+8,Q4=TN/4,G=TM*Q4,PO=(G+C_-1)/C_,KR=K/C_,KW=KR/W,MM=Sw?TN/16:TM/16,MN=Sw?TM/8:TN/8;
int gp=blockIdx.x/C_,rk=blockIdx.x%C_,m0=blockIdx.y*TM,n0=gp*TN,x=threadIdx.x,wp=x>>5,g=(x&31)>>2,t=x&3;
int k=((rk+gp)%C_)*KR+wp*KW+t*16,os=rk*PO,vg=min(m-m0,TM)*Q4,oe=min(os+PO,vg),rt=os<vg?os:0;
SH L bar;extern SH __align__(16) char sh[];auto R=(float(*)[TM][PN])sh;SH Q pt[C_][PO];
float ac[MM][MN][4]={};
auto fa=[&](int r,int o){return r<m?ld<0>(A+(L)r*K+k+o):V{};};
auto fb=[&](int j,int o){return ld<1>(B+(L)(n0+j*8+g)*K+k+o);};
auto ca0=[&](){if(x==0&&os<oe)arm(&bar,(U)(oe-os)*(C_-1)*16u);CA;};
IC(TM==64){
V b0=fb(0,0);ca0();V b1=fb(0,64);
F(i,4){int r=m0+i*16+g;mm(ac[i][0],fa(r,0),fa(r+8,0),b0);}
F(i,4){int r=m0+i*16+g;mm(ac[i][0],fa(r,64),fa(r+8,64),b1);}
}else IC(TM<=16){
V a0[TM/8],b0[TN/8],a1[TM/8],b1[TN/8];
F(j,TN/8)b0[j]=fb(j,0);F(i,TM/8)a0[i]=fa(m0+i*8+g,0);
ca0();
F(j,TN/8)b1[j]=fb(j,64);F(i,TM/8)a1[i]=fa(m0+i*8+g,64);
F(i,MM)F(j,MN)mm(ac[i][j],Sw?b0[2*i]:a0[2*i],Sw?b0[2*i+1]:a0[2*i+1],Sw?a0[j]:b0[j]);
F(i,MM)F(j,MN)mm(ac[i][j],Sw?b1[2*i]:a1[2*i],Sw?b1[2*i+1]:a1[2*i+1],Sw?a1[j]:b1[j]);
}else{
UR for(int st=0;st<KW;st+=64){
V a0[TM/8],b0[TN/8];
F(j,TN/8)b0[j]=fb(j,st);F(i,TM/8)a0[i]=fa(m0+i*8+g,st);
if(st==0)ca0();
F(i,MM)F(j,MN)mm(ac[i][j],a0[2*i],a0[2*i+1],b0[j]);}}
F(i,MM)F(j,MN)F(l,4){int r=i*16+g+8*(l>>1),c=j*8+2*t+(l&1);IC(Sw)R[wp][c][r]=ac[i][j][l];else R[wp][r][c]=ac[i][j][l];}
SY;CW;Q ow{};
for(int j=x;j<vg;j+=32*W){int i=j+rt;if(i>=vg)i-=vg;int r=i/Q4,c=(i%Q4)*4;Q s{};F(w,W)s.a(*(const Q*)&R[w][r][c]);int d=i/PO;if(d==rk)ow=s;else s4(mp(su(&pt[rk][i%PO]),d),FU(s.x),FU(s.y),FU(s.z),FU(s.w),mp(su(&bar),d));}
if(x<oe-os){MC(&bar,0);F(p,C_)if(p!=rk)ow.a(pt[p][x]);int i=os+x,r=m0+i/Q4,c=n0+(i%Q4)*4;SG2(C+(L)r*N+c,pk(ow.x,ow.y),pk(ow.z,ow.w));}}

__global__ __cluster_dims__(8,1,1) __launch_bounds__(192,1)
void tc_sk8(GM tmA,GM tmB,H*C,int M_){
constexpr int S=5,KT=14;constexpr U AB=16384,BB=16384,ID=(1u<<4)|(16u<<17)|(8u<<24);
extern SH __align__(1024) char sm[];SH __align__(8) L fl[S],em[S],af,tr,db;SH U th;
U x=threadIdx.x,wp=x>>5,ln=x&31,rk;asm("mov.u32 %0,%%cluster_ctarank;":"=r"(rk));
int t0=blockIdx.x>>3,m0=(t0>>1)*128,n0=(t0&1)*128,ks=rk*KT*64;
L tA=(L)&tmA,tB=(L)&tmB;
if(x==0){PF(tA);PF(tB);F(s,S){MBI(&fl[s],1);MBI(&em[s],1);}MBI(&af,1);MBI(&tr,1);arm(&db,57344);}
SY;
if(wp==5){TALL(128);TFB;SW;if(ln==0)MBA(&tr);}
U tb=0,sA=su(sm),sB=sA+S*AB;
if(wp==4){if(e1()){U st=0,ph=0;
U1 for(int k=0;k<KT;++k){if(k>=S)MT(&em[st],ph^1);MBTX(&fl[st],AB+BB);TLD(sA+st*AB,tA,ks+k*64,m0,su(&fl[st]));TLD(sB+st*BB,tB,ks+k*64,n0,su(&fl[st]));if(++st==S){st=0;ph^=1;}}}}
else if(wp==5){MT(&tr,0);TFA;tb=TB;U a0=dl(sA),b0=dl(sB),st=0,ph=0;
U1 for(int k=0;k<KT;++k){MT(&fl[st],ph);TFA;if(e1()){U as=a0+st*(AB>>4),bs=b0+st*(BB>>4);F(kk,4){L da_=(L(HI)<<32)|(as+2*kk),db_=(L(HI)<<32)|(bs+2*kk);TMMA(tb,da_,db_,ID,(k|kk)!=0);}TCM1(&em[st]);}SW;if(++st==S){st=0;ph^=1;}}
if(e1())TCM1(&af);SW;}
else{MT(&tr,0);TFA;tb=TB;MT(&af,0);TFA;}
SY;CA;CW;
if(wp<4){auto rc=(float(*)[16][132])sm;U d=2*wp+(ln>>4),lr=ln&15,v[32];
F(p,4){TML32(tb+((32u*wp)<<16)+32*p,v);TWL;
F(q,8){float*dst=&rc[rk][lr][32*p+4*q];if(d!=rk)s4(mp(su(dst),d),v[4*q],v[4*q+1],v[4*q+2],v[4*q+3],mp(su(&db),d));else*(uint4*)dst=make_uint4(v[4*q],v[4*q+1],v[4*q+2],v[4*q+3]);}}
TFB;MC(&db,0);B1;
int c=(x&15)*8,rb=x>>4;
F(k,2){int gr=m0+rk*16+rb+8*k;if(gr<M_){Q s0{},s1{};
F(p,8){s0.a(*(const Q*)&rc[p][rb+8*k][c]);s1.a(*(const Q*)&rc[p][rb+8*k][c+4]);}
SG4(C+(L)gr*N+n0+c,pk(s0.x,s0.y),pk(s0.z,s0.w),pk(s1.x,s1.y),pk(s1.z,s1.w));}}}
SY;CA;CW;
if(wp==5){TFA;TDE(tb,128);}}

__global__ __launch_bounds__(192,1)
void tc128(GM tmA,GM tmB,GM tmC,int nt){
constexpr int S=4,KT=112;constexpr U AB=16384,BB=32768,ID=(1u<<4)|(32u<<17)|(8u<<24);
extern SH __align__(1024) char sm[];SH __align__(8) L fl[S],em[S],af,ae,tr;SH U th;
U x=threadIdx.x,wp=x>>5,ln=x&31;
L tA=(L)&tmA,tB=(L)&tmB,tC=(L)&tmC;
if(x==0){PF(tA);PF(tB);PF(tC);F(s,S){MBI(&fl[s],1);MBI(&em[s],1);}MBI(&af,1);MBI(&ae,4);MBI(&tr,1);A0("fence.mbarrier_init.release.cluster;");}
SY;
if(wp==5){TALL(256);TFB;SW;if(ln==0)MBA(&tr);}
U tb=0,sA=su(sm),sB=sA+S*AB,sC=sB+S*BB;
if(wp==4){if(e1()){U st=0,ph=0;int kg=0;
for(int tl=blockIdx.x;tl<nt;tl+=gridDim.x){int m0=tl*128;
U1 for(int k=0;k<KT;++k){if(kg>=S)MT(&em[st],ph^1);MBTX(&fl[st],AB+BB);TLD(sA+st*AB,tA,k*64,m0,su(&fl[st]));TLD(sB+st*BB,tB,k*64,0,su(&fl[st]));++kg;if(++st==S){st=0;ph^=1;}}}}}
else if(wp==5){MT(&tr,0);TFA;tb=TB;U a0=dl(sA),b0=dl(sB),st=0,ph=0;int ti=0;
for(int tl=blockIdx.x;tl<nt;tl+=gridDim.x){if(ti>0){MT(&ae,(ti-1)&1);TFA;}
U1 for(int k=0;k<KT;++k){MT(&fl[st],ph);TFA;if(e1()){U as=a0+st*(AB>>4),bs=b0+st*(BB>>4);F(kk,4){L da_=(L(HI)<<32)|(as+2*kk),db_=(L(HI)<<32)|(bs+2*kk);TMMA(tb,da_,db_,ID,(k|kk)!=0);}TCM1(&em[st]);}SW;if(++st==S){st=0;ph^=1;}}
if(e1())TCM1(&af);SW;++ti;}}
else{MT(&tr,0);TFA;tb=TB;U r=32u*wp+ln,v[32];int ti=0;
for(int tl=blockIdx.x;tl<nt;tl+=gridDim.x){int m0=tl*128;MT(&af,ti&1);TFA;
F(ch,4){F(h,2){TML32(tb+((32u*wp)<<16)+64*ch+32*h,v);TWL;
F(q,4){U cq=4u*h+q,ad=sC+r*128u+((cq^(r&7u))<<4);
AV("st.shared.v4.b32 [%0],{%1,%2,%3,%4};"::"r"(ad),"r"(pk(UF(v[8*q]),UF(v[8*q+1]))),"r"(pk(UF(v[8*q+2]),UF(v[8*q+3]))),"r"(pk(UF(v[8*q+4]),UF(v[8*q+5]))),"r"(pk(UF(v[8*q+6]),UF(v[8*q+7]))):"memory");}}
A0("fence.proxy.async" ST ";");B1;
if(x==0)AV(CB "tensor.2d.global" ST ".bulk_group [%0,{%2,%3}],[%1];" CB "commit_group;" CB "wait_group.read 0;"::"l"(tC),"r"(sC),"r"(ch*64),"r"(m0):"memory");
B1;}
TFB;SW;if(ln==0)MBA(&ae);++ti;}
if(x==0)A0(CB "wait_group 0;");}
SY;
if(wp==5){TFA;TDE(tb,256);}}
"""

_V={"v":(b"&gemv",0),"c8":(b"&gcl<8,16,8,7,1>",5376),"c16":(b"&gcl<16,8,8,7,0>",7168),"c32":(b"&gcl<16,16,8,7,0>",10752),"c64":(b"&gcl<64,8,8,7,0>",28672),"c128":(b"&gcl<32,32,8,7,0>",35840),"sk8":(b"&tc_sk8",163840),"t128":(b"&tc128",212992)}
_D=((1,"v",256,1,224,0),(8,"c8",128,8,224,1),(16,"c16",256,16,224,1),(32,"c32",128,16,224,1),(64,"c64",256,64,224,1),(128,"c128",64,32,224,1))
_TC=torch.cuda

def _c(r):
 c,*v=r
 if int(c):raise RuntimeError(c)
 return v[0]if len(v)==1 else v

@lru_cache(None)
def _tfn():
 f=CDLL("libcuda.so.1").cuTensorMapEncodeTiled
 f.argtypes=[vp,ci,u32,vp,P(u64),P(u64),P(u32),P(u32),ci,ci,ci,ci];f.restype=ci;return f

def _tm(p0,d0,d1,b0,b1):
 raw=(c_byte*192)();p=(ao(raw)+63)&~63
 rc=_tfn()(p,6,2,p0,(u64*2)(d0,d1),(u64*1)(d0*2),(u32*2)(b0,b1),(u32*2)(1,1),0,3,3,0)
 assert not rc,rc;return raw,p

@lru_cache(None)
def _mod(maj,mn,ctx):
 p=_c(N.nvrtcCreateProgram(_CUDA.encode(),b"g.cu",0,[],[]))
 try:
  for e,_ in _V.values():_c(N.nvrtcAddNameExpression(p,e))
  fl=[f"--gpu-architecture=sm_{maj}{mn}a".encode(),b"--std=c++17"]
  if int(N.nvrtcCompileProgram(p,2,fl)[0]):
   b=bytearray(_c(N.nvrtcGetProgramLogSize(p)));_c(N.nvrtcGetProgramLog(p,b));raise RuntimeError(b.decode("utf8","replace"))
  lw={k:bytes(_c(N.nvrtcGetLoweredName(p,e)))for k,(e,_)in _V.items()}
  cb=bytearray(_c(N.nvrtcGetCUBINSize(p)));_c(N.nvrtcGetCUBIN(p,cb))
 finally:_c(N.nvrtcDestroyProgram(p))
 m,fs=_c(D.cuModuleLoadData(cb)),{}
 for k,s in lw.items():
  f,sm=_c(D.cuModuleGetFunction(m,s)),_V[k][1]
  if sm:_c(D.cuFuncSetAttribute(f,D.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,sm))
  fs[k]=(f,sm)
 return m,fs

@lru_cache(None)
def _bal():
 a=D.CUlaunchAttribute();a.id=D.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
 a.value.clusterSchedulingPolicyPreference=D.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING;return [a]

def _go(dv,k,gx,gy,bx,ps,cl):
 with _TC.device(dv):
  st=_TC.current_stream(dv).cuda_stream
  f,sm=_mod(*_TC.get_device_capability(dv),int(_c(D.cuCtxGetCurrent())))[1][k]
  if cl:
   c=D.CUlaunchConfig();c.gridDimX,c.gridDimY,c.gridDimZ,c.blockDimX,c.blockDimY,c.blockDimZ=gx,gy,1,bx,1,1
   c.hStream,c.sharedMemBytes,c.attrs,c.numAttrs=st,sm,_bal(),1;_c(D.cuLaunchKernelEx(c,f,ps,0))
  else:_c(D.cuLaunchKernel(f,gx,gy,1,bx,1,1,sm,st,ps,0))

@triton.jit
def _st(A,B,C,M,am,ak,bm,bk,cm,cn):
 r,c,k=tl.program_id(0)*32+tl.arange(0,32),tl.program_id(1)*32+tl.arange(0,32),tl.arange(0,64)
 a,b,d,mk=A+r[:,None]*am+k[None,:]*ak,B+c[:,None]*bm+k[None,:]*bk,tl.zeros((32,32),tl.float32),r[:,None]<M
 for i in range(112):d=tl.dot(tl.load(a+i*64*ak,mk,0),tl.trans(tl.load(b+i*64*bk)),d)
 tl.store(C+r[:,None]*cm+c[None,:]*cn,d,mk)

def run(A,B,C):
 m=A.shape[0]
 if not m:return
 if any(not t.is_contiguous()or t.data_ptr()%32 for t in(A,B,C)):
  return _st[(triton.cdiv(m,32),8)](A,B,C,m,*A.stride(),*B.stride(),*C.stride(),num_warps=4,num_stages=3)
 a,b,c,d=A.data_ptr(),B.data_ptr(),C.data_ptr(),A.device
 for lim,k,gx,tm,bx,cl in _D:
  if m<=lim:return _go(d,k,gx,(m+tm-1)//tm,bx,((a,b,c,m),(vp,vp,vp,ci)),cl)
 nt=(m+127)//128
 if m<=1024:
  rA,pA=_tm(a,7168,m,64,128);rB,pB=_tm(b,7168,256,64,128);cp,mc=vp(c),ci(m)
  ps=(vp*4)(pA,pB,ao(cp),ao(mc));return _go(d,"sk8",nt*16,1,192,ao(ps),1)
 rA,pA=_tm(a,7168,m,64,128);rB,pB=_tm(b,7168,256,64,256);rC,pC=_tm(c,256,m,64,128);nc=ci(nt)
 ps=(vp*4)(pA,pB,pC,ao(nc))
 _go(d,"t128",min(nt,_TC.get_device_properties(d).multi_processor_count),1,192,ao(ps),0)
