# SPDX-License-Identifier: Apache-2.0
"""Gen 8 V3: LDG.256+mma.sync (M<=128) + 1-Wave Wide-N tcgen05 SK=4 (M=129..256) + lg256."""
import ctypes as ct,torch
from cuda.bindings import driver as D,nvrtc as N

_N,_K,_SB,_LC,_DV,_F16=4096,14336,(4096,14336),None,{},torch.float16
_vp,_ci,_u32,_u64,_ao=ct.c_void_p,ct.c_int,ct.c_uint32,ct.c_uint64,ct.addressof
_lk,_lke,_cu=D.cuLaunchKernel,D.cuLaunchKernelEx,torch.cuda
_PA,_PB,_PC,_PW,_PK,_PM=_vp(0),_vp(0),_vp(0),_vp(0),_vp(0),_ci(0)
_TB=tuple((ct.c_ubyte*256)() for _ in range(3))
_TA=tuple((_ao(b)+127)&~127 for b in _TB)
_G,_S,_B,_E=(_u64*2)(0,0),(_u64*1)(0),(_u32*2)(0,0),(_u32*2)(1,1)
_P6=(_vp*6)(_ao(_PA),_ao(_PB),_ao(_PC),_ao(_PW),_ao(_PK),_ao(_PM))
_PT1=(_vp*6)(_TA[0],_TA[1],_ao(_PC),_ao(_PW),_ao(_PK),_ao(_PM))
_PT2=(_vp*4)(_TA[0],_TA[1],_TA[2],_ao(_PM))
_AP6,_APT1,_APT2=_ao(_P6),_ao(_PT1),_ao(_PT2)

_CUDA = r"""
using u8=unsigned char;using u16=unsigned short;using u32=unsigned;using u64=unsigned long long;
struct alignas(128) TMap{u64 v[16];};struct alignas(32) V32{u32 x[8];};struct alignas(16) F4{float x[4];};
extern __shared__ __align__(1024) u8 ds[];
#define DF __device__ __forceinline__
#define AV asm volatile
#define RM "memory"
#define SM(m) AV(m:::RM)
#define SC "shared::cluster"
#define SA "shared::cta"
#define SY ".sync.aligned"
#define TG "tcgen05."
#define MB "mbarrier"
#define CP "cp.async.bulk."
#define CG ".cta_group::2"
#define TX CP"tensor.2d."
#define TC ".global.tile." MB "::complete_tx::bytes"
#define Q4 "{%0,%1,%2,%3}"
#define TA SM(TG"fence::after_thread_sync;")
#define TB SM(TG"fence::before_thread_sync;")
#define B1 SM("bar.sync 1,128;")
#define CL(x) SM("barrier.cluster." x ".aligned;")
#define CLS CL("arrive.release");CL("wait.acquire")
#define TI(n) CL("arrive.relaxed");CL("wait.acquire");if(wp==1){AV(TG"alloc" CG SY "." SA ".b32 [%0]," #n ";"::"r"(hd):RM);SM(TG"relinquish_alloc_permit" CG SY ";");TB;}CLS;TA;
#define SB __syncthreads()
#define U1 _Pragma("unroll 1")
#define UF _Pragma("unroll")
#define F(i,n) for(int i=0;i<(n);++i)
#define U2F __uint_as_float
#define TH(d,t,b,c0,c1,h) AV(TX SC TC CG".L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(d),"l"(t),"r"(c0),"r"(c1),"r"(b),"l"(h):RM)
#define T2(d,t,b,c0,c1) AV(TX SC TC CG" [%0],[%1,{%2,%3}],[%4];"::"r"(d),"l"(t),"r"(c0),"r"(c1),"r"(b):RM)
#define TDL(t,n) AV(TG"dealloc" CG SY ".b32 %0," #n ";"::"r"(t):RM)
#define TC2(b) AV(TG"commit" CG"." MB "::arrive::one." SC ".multicast::cluster.b64 [%0],%1;"::"r"(b),"h"((u16)3):RM)
#define MBI(b,c) AV(MB".init." SA ".b64 [%0]," #c ";"::"r"(b):RM)
#define MBE(b) AV(MB".arrive.expect_tx." SA ".b64 _,[%0],65536;"::"r"(b):RM)
#define MBW(b,ph) AV("{.reg .pred P;L_%=:" MB ".try_wait.parity.acquire.cta." SA ".b64 P,[%0],%1;@!P bra L_%=;}"::"r"(b),"r"(ph):RM)
#define U4(u,k) "r"((u)[k]),"r"((u)[k+1]),"r"((u)[k+2]),"r"((u)[k+3])
#define SG4(d,u) AV("st.global.v4.b32 [%0],{%1,%2,%3,%4};"::"l"(d),U4(u,0):RM)
#define SG8(d,u) AV("st.global.v8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(d),U4(u,0),U4(u,4):RM)
#define PF(p) AV("prefetch.tensormap [%0];"::"l"((u64)(p)):RM)
#define LD8(v,p,c) AV("ld.global." c ".v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":R4(v.x,0),R4(v.x,4):"l"(p):RM)
#define L4C(v,p) AV("ld.global.cg.v4.f32 " Q4 ",[%4];":"=f"(v.x[0]),"=f"(v.x[1]),"=f"(v.x[2]),"=f"(v.x[3]):"l"(p):RM)
#define R4(a,k) "=r"(a[k]),"=r"(a[k+1]),"=r"(a[k+2]),"=r"(a[k+3])
#define LD(t,c) ldtm((t)+((32u*ew)<<16)+(u32)((c)*32),v);SM(TG"wait::ld" SY ";")
#define WG(x) SM(CP"wait_group" x ";")
#define NS if(++s==6){s=0;ph^=1u;}
#define E0 if(!ew&&!ln)
#define TID int tid=threadIdx.x,wp=tid>>5,ln=tid&31
#define FW for(int w=cid;w<tot;w+=ncg)
#define MI F(s,6){MBI(f0+8*s,1);MBI(e0+8*s,1);}
#define SB0 u32 sb=(smu(ds)+1023u)&~1023u,sA=sb,sB=sb+98304
#define TB0 u32 tb=*(volatile u32*)(ds+(hd-smu(ds)))
#define W1(td,kt) U1 F(k,kt){MBW(f0+8*s,ph);TA;if(el1()){u32 as=al+s*1024,bs=bl+s*1024;UF F(j,4)AV("{.reg .pred p;.reg .b64 da,db;setp.ne.b32 p,%3,0;mov.b64 da,{%1,1073758272};mov.b64 db,{%2,1073758272};" TG"mma" CG".kind::f16 [%0],da,db,272629776,p;}"::"r"(td),"r"(as+2*j),"r"(bs+2*j),"r"((u32)(k||j)):RM);TC2(e0+8*s);}__syncwarp();NS;}
#define AT(c,r) {int o;AV("fence.acq_rel.gpu;atom.global.acq_rel.gpu.add.s32 %0,[%1],1;":"=r"(o):"l"(c):RM);int l=(o==3);if(l)AV("st.global.cg.s32 [%0],0;"::"l"(c):RM);r=l;}
#define MM(c,b0,b1,a,w) asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " Q4 ",{%4,%5,%6,%7},{%8,%9}," Q4 ";":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(b0.x[w]),"r"(b1.x[w]),"r"(b0.x[w+1]),"r"(b1.x[w+1]),"r"(a.x[w]),"r"(a.x[w+1]))
#define X __restrict__
#define P const u16*X A,const u16*X B,u16*X C
#define EC extern "C" __global__
#define TM const __grid_constant__ TMap
constexpr int N=4096,K=14336;constexpr u32 FULL=0xffffffffu;
DF u32 smu(const void*p){return (u32)__cvta_generic_to_shared(p);}
DF u32 rku(){u32 r;AV("mov.u32 %0,%%cluster_ctarank;":"=r"(r));return r;}
DF u32 mapa(u32 a,u32 k){u32 r;AV("mapa." SC ".u32 %0,%1,%2;":"=r"(r):"r"(a),"r"(k));return r;}
DF u32 el1(){u32 p;AV("{.reg .b32 rx;.reg .pred px;elect.sync rx|px,%1;selp.b32 %0,1,0,px;}":"=r"(p):"r"(FULL));return p;}
DF void ldtm(u32 t,u32*r){AV(TG"ld" SY ".32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},[%32];":R4(r,0),R4(r,4),R4(r,8),R4(r,12),R4(r,16),R4(r,20),R4(r,24),R4(r,28):"r"(t):RM);}
DF constexpr u32 dlo(u32 s){return((s>>4)&0x3FFFu)|(1u<<16);}
DF u32 pk2(float a,float b){u32 o;asm("cvt.rn.f16x2.f32 %0,%2,%1;":"=r"(o):"f"(a),"f"(b));return o;}
DF u16 f16(float x){u16 h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(x));return h;}
DF u32 swz(u32 o){return o^(((o>>7)&3u)<<4);}
template<int W>DF V32 L3(const u16*p){V32 v;if constexpr(W)LD8(v,p,"nc.L1::no_allocate.L2::256B");else LD8(v,p,"nc.L1::evict_last");return v;}
EC __launch_bounds__(128,12) void g32(P){
__shared__ float pt[2][4];TID,col=blockIdx.x*2;float s0=0,s1=0;const u16*ap=A+tid*16,*bp=B+(u64)col*K+tid*16;
auto dt=[&](const V32&a,const V32&b,float&s){float lo=0,hi=0;UF F(w,8)asm("{.reg .f16 al,ah,bl,bh;mov.b32 {al,ah},%2;mov.b32 {bl,bh},%3;fma.rn.f32.f16 %0,al,bl,%0;fma.rn.f32.f16 %1,ah,bh,%1;}":"+f"(lo),"+f"(hi):"r"(a.x[w]),"r"(b.x[w]));s+=lo+hi;};
V32 a=L3<0>(ap),b0=L3<1>(bp),b1=L3<1>(bp+K);
U1 F(st,6){ap+=2048;bp+=2048;V32 an=L3<0>(ap);dt(a,b0,s0);b0=L3<1>(bp);dt(a,b1,s1);b1=L3<1>(bp+K);a=an;}
dt(a,b0,s0);dt(a,b1,s1);F(j,2){float v=j?s1:s0;for(int o=16;o;o>>=1)v+=__shfl_down_sync(FULL,v,o);if(!ln)pt[j][wp]=v;}
SB;if(tid<2){float s=0;F(w,4)s+=pt[tid][w];C[col+tid]=f16(s);}}
template<int BM,int BN,int WM,int WK>DF void ml(P,float*X WS,int*X cnt,int M){
constexpr int NT=WM*WK*32,BW=BM/WM,MN=BW/8,NI=BN/16,KW=3584/WK,C4=BN/4,NV=BM*C4;
__shared__ float red[WK][BM][BN+4];__shared__ int fl;
TID,wm=wp/WK,wk=wp%WK,g=ln>>2,t=ln&3,ni=blockIdx.x>>2,ki=blockIdx.x&3,mw=wm*BW,n0=ni*BN,k0=((ki+ni)&3)*3584+wk*KW+t*16;
const u16*ap=A+(u64)(mw+g)*K+k0,*bp=B+(u64)(n0+g)*K+k0;float acc[NI][MN][4]={};
auto dm=[&](int i,V32&x0,V32&x1,int s){UF F(j,MN){V32 aj=(mw+j*8+g<M)?L3<0>(ap+(u64)(j*8)*K+s):V32{};UF for(int w=0;w<8;w+=2)MM(acc[i][j],x0,x1,aj,w);}};
V32 b0=L3<1>(bp),b1=L3<1>(bp+8*K);
U1 for(int st=0;st<KW;st+=64){
if constexpr(NI==1){V32 n0b,n1b;if(st+64<KW){n0b=L3<1>(bp+st+64);n1b=L3<1>(bp+8*K+st+64);}dm(0,b0,b1,st);b0=n0b;b1=n1b;}
else{V32 b2=L3<1>(bp+16*K+st),b3=L3<1>(bp+24*K+st);dm(0,b0,b1,st);if(st+64<KW){b0=L3<1>(bp+st+64);b1=L3<1>(bp+8*K+st+64);}dm(1,b2,b3,st);}}
UF F(i,NI)UF F(j,MN)UF F(l,4)red[wk][mw+j*8+2*t+(l&1)][i*16+g+8*(l>>1)]=acc[i][j][l];
SB;F4*wt=((F4*)WS)+(u64)(ni*4+ki)*NV;
for(int q=tid;q<NV;q+=NT){int r=q/C4,c=q%C4;if(r<M){
F4 v=*(const F4*)&red[0][r][c*4];UF for(int w=1;w<WK;++w){F4 u=*(const F4*)&red[w][r][c*4];UF F(k,4)v.x[k]+=u.x[k];}
AV("st.global.v4.f32 [%0],{%1,%2,%3,%4};"::"l"(wt+q),"f"(v.x[0]),"f"(v.x[1]),"f"(v.x[2]),"f"(v.x[3]):RM);}}
SB;if(!tid)AT(cnt+ni,fl) SB;
if(fl){const F4*wb=((const F4*)WS)+(u64)(ni*4)*NV;
for(int q=tid;q<NV;q+=NT){int r=q/C4,c=q%C4;if(r<M){
F4 b[4];UF F(j,4)L4C(b[j],wb+j*NV+q);float s[4];UF F(k,4)s[k]=(b[0].x[k]+b[1].x[k])+(b[2].x[k]+b[3].x[k]);
AV("st.global.v2.b32 [%0],{%1,%2};"::"l"(C+(u64)r*N+n0+c*4),"r"(pk2(s[0],s[1])),"r"(pk2(s[2],s[3])):RM);}}}}
#define MK(m,bn,wm,wk,oc) EC __launch_bounds__(wm*wk*32,oc) void k##m(P,float*X W,int*X c,int M){ml<m,bn,wm,wk>(A,B,C,W,c,M);}
MK(8,16,1,4,8) MK(16,16,1,4,8) MK(32,16,1,4,6) MK(64,32,2,4,2) MK(128,32,4,2,2)
EC __cluster_dims__(2,1,1) __launch_bounds__(192,1) void c4(TM tmA,TM tmB,u16*X C,float*X WS,int*X cnt,int M){
SB0,bb=sb+196608,f0=bb,e0=bb+48,af0=bb+96,hd=af0+8,il=hd+4;
TID;u32 rk=rku();int bid=(int)(blockIdx.x>>1),ni=bid>>2,ki=bid&3,key=ni*2+(int)rk,k0=ki*3584,m0=(int)rk*128,n0=ni*256,nb=n0+(int)rk*128;
if(!tid){MI MBI(af0,1);SM("fence.mbarrier_init.release.cluster;");PF(&tmA);PF(&tmB);}
TI(256)
if(!wp){if(el1()){
u64 p1,pl,tA=(u64)&tmA,tB=(u64)&tmB;AV("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(p1));AV("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(pl));int s=0,step=0;u32 ph=0;
U1 F(k,56){if(step>=6)MBW(e0+8*s,ph^1u);u32 fb=mapa(f0+8*s,0);int kc=k0+k*64;if(!rk)MBE(f0+8*s);TH(sA+s*16384,tA,fb,kc,m0,pl);TH(sB+s*16384,tB,fb,kc,nb,p1);++step;NS;}}}
else if(wp==1&&!rk){TB0,al=dlo(sA),bl=dlo(sB);int s=0;u32 ph=0;W1(tb,56)if(el1())TC2(af0);__syncwarp();}
else if(wp>=2){
MBW(af0,0);TA;TB0,*ilp=(u32*)(ds+(il-smu(ds)));int ew=wp&3,row=32*ew+ln;V32*wk=((V32*)WS)+(u64)(key*4)*4096,*ws=wk+(u64)ki*4096;
U1 F(c,8){u32 v[32];LD(tb,c);if(c==7)TB;if(m0+row<M){UF F(g,4)SG8(ws+(c*4+g)*128+row,v+8*g);}}
B1;E0 AT(cnt+key,*ilp) B1;
if(*ilp&&m0+row<M){u16*dst=C+(u64)(m0+row)*N+n0;U1 F(c,8){u32 pk[16];
UF F(g,4){const V32*p=wk+(c*4+g)*128+row;V32 b[4];UF F(j,4)LD8(b[j],p+(u64)j*4096,"cg");
float acc[8];UF F(i,8)acc[i]=(U2F(b[0].x[i])+U2F(b[1].x[i]))+(U2F(b[2].x[i])+U2F(b[3].x[i]));
UF F(k,4)pk[4*g+k]=pk2(acc[2*k],acc[2*k+1]);}
u16*d=dst+c*32;if(((u64)d&31)==0){SG8(d,pk);SG8(d+16,pk+8);}else{UF F(g,4)SG4(d+8*g,pk+4*g);}}}}
SB;CLS;if(wp==1){TA;TB0;TDL(tb,256);}}
EC __cluster_dims__(2,1,1) __launch_bounds__(192,1) void tl(TM tmA,TM tmB,TM tmC,int M){
SB0,sC0=sb+196608,sC1=sC0+8192,bb=sC1+8192,f0=bb,e0=bb+48,af0=bb+96,rb=af0+16,hd=rb+16;
TID,cid=blockIdx.x>>1,ncg=gridDim.x>>1,nm=(M+255)>>8,tot=nm*16;u32 rk=rku();
auto tli=[&](int w,int&m0,int&nb,int&n0){int g=w/128,f=g*8,mg=nm-f<8?nm-f:8,q=w-g*128,mi=f+(q%mg),ni=q/mg;m0=mi*256+(int)rk*128;nb=ni*256+(int)rk*128;n0=ni*256;};
if(!tid){MI MBI(af0,1);MBI(af0+8,1);MBI(rb,2);MBI(rb+8,2);SM("fence.mbarrier_init.release.cluster;");PF(&tmA);PF(&tmB);PF(&tmC);}
TI(512) TB0;
if(!wp){if(el1()){int s=0,step=0;u32 ph=0;FW{int m0,nb,n0;tli(w,m0,nb,n0);U1 F(k,224){if(step>=6)MBW(e0+8*s,ph^1u);u32 fb=mapa(f0+8*s,0);if(!rk)MBE(f0+8*s);T2(sA+s*16384,(u64)&tmA,fb,k*64,m0);T2(sB+s*16384,(u64)&tmB,fb,k*64,nb);++step;NS;}}}}
else if(wp==1&&!rk){u32 al=dlo(sA),bl=dlo(sB);int s=0,ti=0;u32 ph=0;
FW{u32 ai=(u32)(ti&1),td=tb+(ai<<8);if(ti>=2){MBW(rb+8u*ai,((u32)(ti>>1)&1u)^1u);TA;}W1(td,224)if(el1())TC2(af0+8u*ai);__syncwarp();++ti;}}
else if(wp>=2){int ew=wp&3,ti=0;u32 r=32u*ew+ln;
FW{int m0,nb,n0;tli(w,m0,nb,n0);u32 ai=(u32)(ti&1),eph=(u32)(ti>>1)&1u,td=tb+(ai<<8);MBW(af0+8u*ai,eph);TA;
F(c,8){u32 sc=(c&1)?sC1:sC0,v[32];LD(td,c);TB;if(c==7){B1;E0 AV(MB".arrive." SC ".b64 _,[%0];"::"r"(mapa(rb+8u*ai,0)):RM);}
u32 pk[16];F(j,16)pk[j]=pk2(U2F(v[2*j]),U2F(v[2*j+1]));
if(c>=2){E0 WG(".read 1");B1;}F(b,4)AV("st.shared.v4.b32 [%0],{%1,%2,%3,%4};"::"r"(sc+swz(r*64u+b*16u)),U4(pk,4*b):RM);
SM("fence.proxy.async." SA ";");B1;E0 if(m0<M){AV(TX"global." SA ".bulk_group [%0,{%2,%3}],[%1];"::"l"((u64)&tmC),"r"(sc),"r"(n0+c*32),"r"(m0):RM);SM(CP"commit_group;");}}
E0 WG(".read 0");B1;++ti;}E0 WG(" 0");}
SB;CLS;if(wp==1){TA;TDL(tb,512);}}
"""

def _c(r):
 if int(r[0]):raise RuntimeError(f"CUDA {r[0]}")
 return r[1] if len(r)==2 else r[1:]
def _t(i,p,c,r,bc,br,s=0,l2=3):
 _G[0],_G[1],_S[0],_B[0],_B[1]=c,r,c*2,bc,br
 if _LC(_TA[i],6,2,p,_G,_S,_B,_E,0,2 if s else 3,l2,0):raise RuntimeError("tmap")
def _m(g,sm):
 a=D.CUlaunchAttribute();a.id=D.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;a.value.clusterDim.x,a.value.clusterDim.y,a.value.clusterDim.z=2,1,1;at=[a]
 c=D.CUlaunchConfig();c.gridDimX,c.blockDimX,c.sharedMemBytes,c.attrs,c.numAttrs=g,192,sm,at,1;c.gridDimY=c.gridDimZ=c.blockDimY=c.blockDimZ=1;return c,at
def _i(dev,di):
 global _LC
 with _cu.device(dev):
  maj,mn=_cu.get_device_capability(dev)
  if maj<10:_DV[di]=False;return False
  if _LC is None:
   f=ct.CDLL("libcuda.so.1").cuTensorMapEncodeTiled;P=ct.POINTER
   f.argtypes=[_vp,_ci,_u32,_vp,P(_u64),P(_u64),P(_u32),P(_u32),_ci,_ci,_ci,_ci];f.restype=_ci;_LC=f
  pr=_c(N.nvrtcCreateProgram(_CUDA.encode(),b"g.cu",0,[],[]))
  try:
   sf="a" if (maj,mn) in {(10,0),(10,3),(11,0),(12,0),(12,1)} else ""
   if int(N.nvrtcCompileProgram(pr,2,[f"--gpu-architecture=sm_{maj}{mn}{sf}".encode(),b"--std=c++17"])[0]):raise RuntimeError("nvrtc")
   cb=bytearray(_c(N.nvrtcGetCUBINSize(pr)));_c(N.nvrtcGetCUBIN(pr,cb))
  finally:_c(N.nvrtcDestroyProgram(pr))
  mod=_c(D.cuModuleLoadData(cb));FA=D.CUfunction_attribute
  def gf(nm,sm=0):
   fn=_c(D.cuModuleGetFunction(mod,nm.encode()))
   if sm:_c(D.cuFuncSetAttribute(fn,FA.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,sm));_c(D.cuFuncSetAttribute(fn,FA.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,100))
   return fn
  hsm=max(1,_cu.get_device_properties(dev).multi_processor_count>>1)
  ws=torch.empty(8388608,dtype=torch.float32,device=dev);cnt=torch.zeros(256,dtype=torch.int32,device=dev)
  c2,a2=_m(128,198656);c3,a3=_m(2,215040);ms=tuple(gf(f"k{m}") for m in (8,16,32,64,128))
  v=(mod,gf("g32"),ms,gf("c4",198656),gf("tl",215040),c2,c3,hsm,ws.data_ptr(),cnt.data_ptr(),(ws,cnt,a2,a3))
  _DV[di]=v;return v
def run(A,B,C):
 """Compute C = A @ B.T in FP16 with FP32 accumulation on the current CUDA stream."""
 M=A.shape[0]
 if M==0:return
 pa,pb,pc=A.data_ptr(),B.data_ptr(),C.data_ptr()
 if (pa|pb|pc)&15 or A.shape!=(M,_K) or B.shape!=_SB or C.shape!=(M,_N) or any(x.dtype!=_F16 or not(x.is_cuda and x.is_contiguous()) for x in (A,B,C)):
  torch.matmul(A,B.T,out=C);return
 dev=A.device;di=dev.index;d=_DV.get(di)
 if d is None:d=_i(dev,di)
 if not d:torch.matmul(A,B.T,out=C);return
 st=_cu.current_stream(dev).cuda_stream
 _PA.value,_PB.value,_PC.value,_PW.value,_PK.value,_PM.value=pa,pb,pc,d[8],d[9],M
 if M<=128:
  if (pa|pb)&31:torch.matmul(A,B.T,out=C);return
  if M==1:_c(_lk(d[1],2048,1,1,128,1,1,0,st,_AP6,0))
  else:
   k=0 if M<=8 else 1 if M<=16 else 2 if M<=32 else 3 if M<=64 else 4
   _c(_lk(d[2][k],1024 if k<3 else 512,1,1,128 if k<3 else 256,1,1,0,st,_AP6,0))
 elif M<=256:
  _t(0,pa,_K,M,64,128);_t(1,pb,_K,_N,64,128);cfg=d[5];cfg.hStream=st;_c(_lke(cfg,d[3],_APT1,0))
 else:
  tot=((M+255)>>8)*16;hsm=d[7]
  if tot*10>=((tot+hsm-1)//hsm)*hsm*8:
   _t(0,pa,_K,M,64,128);_t(1,pb,_K,_N,64,128);_t(2,pc,_N,M,32,128,1,0);cfg=d[6];cfg.hStream=st
   cfg.gridDimX=(tot if tot<hsm else hsm)<<1;_c(_lke(cfg,d[4],_APT2,0))
  else:torch.matmul(A,B.T,out=C)
