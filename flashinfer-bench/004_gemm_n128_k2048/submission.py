"""FP16 GEMM (N=128, K=2048) sm_100a: GEN4_V1 (2CTA_NORM64_PIPEW8).
M=1..8: branchless pre-issued 8w LDG.128.L2::256B GEMV (R=1,2);
M=9..128: rmma256_f2 W=16 (BM=8 float2 pt[16][33] <=64, BM=16 float4 <=128, asm volatile hmma);
M=129..1536: 2-stage pipelined W=8 k_wide_pipe (16x16, 16x32, 16x64, asm volatile hmma);
M>=1537: 2-CTA/SM Normal-AB tcgen05 (BM=64, BN=128, BK=64, S=4, 96KB SMEM, K-stagger,
L2_NONE(A)/L2_256B(B), setmaxnreg.dec 24, tld32 + STG.256).
Adapted (Apache-2.0/MIT): flashinfer-bench 004_gemm_n128_k2048 & SM100 recipes."""
import ctypes as ct,functools,pathlib as pl,shutil,subprocess as sp,tempfile,torch

_CUDA_SOURCE = r"""
#define DI __device__ __forceinline__
#define DIV DI void
#define AV asm volatile
#define U _Pragma("unroll")
#define U1 _Pragma("unroll 1")
#define F(i,n) U for(int i=0;i<(n);++i)
#define O4(v,i) "=r"(v[i]),"=r"(v[i+1]),"=r"(v[i+2]),"=r"(v[i+3])
#define O8(v,i) O4(v,i),O4(v,i+4)
#define O16(v,i) O8(v,i),O8(v,i+8)
#define I4(v,i) "r"(v[i]),"r"(v[i+1]),"r"(v[i+2]),"r"(v[i+3])
#define Q16 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
#define SZ(x) ((size_t)(x))
#define UP(x) ((uintptr_t)(x))
#define R32(p) (*(u32*)(p))
#define UF __uint_as_float
#define C16 const __half* __restrict__
#define H16 __half* __restrict__
#define SH __shared__
#define TX threadIdx.x
#define BX blockIdx.x
#define BY blockIdx.y
#define SY __syncthreads()
#define SW __syncwarp()
#define SHF __shfl_xor_sync
#define TC "tcgen05."
#define SA ".sync.aligned"
#define SC ".shared::cta.b64"
#define CG1 ".cta_group::1"
namespace{
using u32=uint32_t;using u64=uint64_t;using uc=unsigned char;using CE=cudaError_t;using CS=cudaStream_t;
constexpr int K=2048,N=128,MD=32;
DI int cr(int r,int m){return r<m?r:m-1;}
DI u32 pk16(float l,float h){u32 d;asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(d):"f"(h),"f"(l));return d;}
DIV add4(float4&a,float4 b){a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;}
DIV ld128_l2(const void*p,u32(&w)[4]){AV("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];":O4(w,0):"l"(p));}
template<bool A32>DIV ld256(const void*p,u32(&w)[8]){
if constexpr(A32)AV("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":O8(w,0):"l"(p));
else{const uint4*q=(const uint4*)p;AV("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];":O4(w,0):"l"(q));
AV("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];":O4(w,4):"l"(q+1));}}
DIV st256(void*p,const u32(&w)[8]){AV("st.global.v8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(p),I4(w,0),I4(w,4):"memory");}
DIV st128(void*p,const u32*w){AV("st.global.v4.b32 [%0],{%1,%2,%3,%4};"::"l"(p),I4(w,0):"memory");}
DIV fma2(float&l,float&h,u32 a,u32 b){
asm("{.reg .f16 al,ah,bl,bh;mov.b32 {al,ah},%2;mov.b32 {bl,bh},%3;"
"fma.rn.f32.f16 %0,al,bl,%0;fma.rn.f32.f16 %1,ah,bh,%1;}":"+f"(l),"+f"(h):"r"(a),"r"(b));}
DIV hmma(float4&d,u32 a0,u32 a1,u32 a2,u32 a3,u32 b0,u32 b1){
AV("mma" SA ".m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
:"+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}

template<int R>__global__ void __launch_bounds__(256,4) gemv8w_fast(C16 A,C16 B,H16 C,int m){
int ln=TX&31,wp=TX>>5,col=BX,r0=BY*R,k=TX*8;u32 w[4],a[R][4];
ld128_l2(B+SZ(col)*K+k,w);F(i,R)ld128_l2(A+SZ(cr(r0+i,m))*K+k,a[i]);
SH float pt[8][R];
F(i,R){float l0=0.f,h0=0.f,l1=0.f,h1=0.f;
fma2(l0,h0,a[i][0],w[0]);fma2(l1,h1,a[i][1],w[1]);fma2(l0,h0,a[i][2],w[2]);fma2(l1,h1,a[i][3],w[3]);
float val=(l0+l1)+(h0+h1);U for(int s=16;s>0;s>>=1)val+=SHF(~0u,val,s);if(!ln)pt[wp][i]=val;}
SY;if(TX<R&&r0+(int)TX<m){float val=0.f;F(j,8)val+=pt[j][TX];C[SZ(r0+TX)*N+col]=__float2half_rn(val);}}

template<int BM,bool A32>__global__ void __launch_bounds__(512,2) rmma256_f2(C16 A,C16 B,H16 C,int m){
int ln=TX&31,wp=TX>>5,g=ln>>2,t=ln&3,mr=BY*BM,nc=BX*8,kb=wp*128+t*16;
int r0=cr(mr+g,m),r1=BM>8?cr(mr+g+8,m):0;u32 rhs[2][8],l0[2][8],l1[2][8];
F(it,2){int o=kb+it*64;ld256<A32>(B+SZ(nc+g)*K+o,rhs[it]);ld256<A32>(A+SZ(r0)*K+o,l0[it]);
if constexpr(BM>8)ld256<A32>(A+SZ(r1)*K+o,l1[it]);}
float4 acc{};
F(it,2)F(s,4){u32 a0=l0[it][2*s],a2=l0[it][2*s+1];
hmma(acc,a0,BM>8?l1[it][2*s]:a0,a2,BM>8?l1[it][2*s+1]:a2,rhs[it][2*s],rhs[it][2*s+1]);}
int pr=TX>>2,sg=TX&3;
if constexpr(BM==8){
SH __align__(8) float2 pt[16][33];pt[wp][ln]=make_float2(acc.x,acc.y);SY;
if(pr<32){int r=pr>>2,n=pr&3,ow=r*4+n;float2 q=pt[sg][ow];
U for(int w=4;w<16;w+=4){float2 b=pt[sg+w][ow];q.x+=b.x;q.y+=b.y;}
float x=q.x,y=q.y;U for(int d=2;d>0;d>>=1){x+=SHF(~0u,x,d,4);y+=SHF(~0u,y,d,4);}
if(!sg&&mr+r<m)R32(C+SZ(mr+r)*N+nc+2*n)=pk16(x,y);}
}else{
SH __align__(16) float4 pt[16][33];pt[wp][ln]=acc;SY;
if(pr<64){int r=pr>>2,n=pr&3,ow=(r&7)*4+n;float4 q=pt[sg][ow];
U for(int w=4;w<16;w+=4)add4(q,pt[sg+w][ow]);
float x=r<8?q.x:q.z,y=r<8?q.y:q.w;U for(int d=2;d>0;d>>=1){x+=SHF(~0u,x,d,4);y+=SHF(~0u,y,d,4);}
if(!sg&&mr+r<m)R32(C+SZ(mr+r)*N+nc+2*n)=pk16(x,y);}}}

template<int BN,bool A32>__global__ void __launch_bounds__(256,BN==16?1:2) k_wide_pipe(C16 A,C16 B,H16 C,int m){
constexpr int NB=BN/8,BNC=BN==16?8:16,NBC=BNC/8,NC=BN/BNC,SR=BN+4;
int ln=TX&31,wp=TX>>5,g=ln>>2,t=ln&3,mr=BY*16,nc=BX*BN,kw=wp*256+t*16;
int rc0=cr(mr+g,m),rc1=cr(mr+8+g,m);float4 acc[NB]{};u32 a0[2][8],a1[2][8],b[2][NBC][8];
ld256<A32>(A+SZ(rc0)*K+kw,a0[0]);ld256<A32>(A+SZ(rc1)*K+kw,a1[0]);
F(jj,NBC)ld256<A32>(B+SZ(nc+g+jj*8)*K+kw,b[0][jj]);
F(st,4){int cur=st&1,nxt=cur^1;
if(st<3){int kn=kw+(st+1)*64;ld256<A32>(A+SZ(rc0)*K+kn,a0[nxt]);ld256<A32>(A+SZ(rc1)*K+kn,a1[nxt]);}
F(cg,NC){int bs=(st*NC+cg)&1,bn=bs^1;
if(cg+1<NC){int ko=kw+st*64;F(jj,NBC)ld256<A32>(B+SZ(nc+g+((cg+1)*NBC+jj)*8)*K+ko,b[bn][jj]);}
else if(st+1<4){int kn=kw+(st+1)*64;F(jj,NBC)ld256<A32>(B+SZ(nc+g+jj*8)*K+kn,b[bn][jj]);}
F(kk,4)F(jj,NBC)hmma(acc[cg*NBC+jj],a0[cur][2*kk],a1[cur][2*kk],a0[cur][2*kk+1],a1[cur][2*kk+1],b[bs][jj][2*kk],b[bs][jj][2*kk+1]);}}
SH __align__(16) float p[8][16][SR];
F(j,NB){int c=j*8+2*t;*(float2*)&p[wp][g][c]=make_float2(acc[j].x,acc[j].y);*(float2*)&p[wp][g+8][c]=make_float2(acc[j].z,acc[j].w);}
SY;int r=TX>>4;
if constexpr(BN==64){int c=(TX&15)*4;float4 s{};F(w,8)add4(s,*(const float4*)&p[w][r][c]);
if(mr+r<m){uint2 o=make_uint2(pk16(s.x,s.y),pk16(s.z,s.w));__half*d=C+SZ(mr+r)*N+nc+c;
if((UP(C)&7u)==0)*(uint2*)d=o;else{R32(d)=o.x;R32(d+2)=o.y;}}
}else if constexpr(BN==32){int c=(TX&15)*2;float2 s{};
F(w,8){float2 v=*(const float2*)&p[w][r][c];s.x+=v.x;s.y+=v.y;}
if(mr+r<m)R32(C+SZ(mr+r)*N+nc+c)=pk16(s.x,s.y);
}else{int c=TX&15;float v=0.f;F(w,8)v+=p[w][r][c];float o=SHF(~0u,v,1);
if((TX&1)==0&&mr+r<m)R32(C+SZ(mr+r)*N+nc+c)=pk16(v,o);}}

DI u32 sm(const void*p){return(u32)__cvta_generic_to_shared(p);}
DI u32 el1(){u32 p;AV("{.reg .b32 r;.reg .pred q;elect.sync r|q,%1;selp.b32 %0,1,0,q;}":"=r"(p):"r"(~0u));return p;}
DIV mi(u64*b,u32 n){AV("mbarrier.init" SC " [%0],%1;"::"r"(sm(b)),"r"(n):"memory");}
DIV ma(u32 b){AV("mbarrier.arrive.release.cta" SC " _,[%0];"::"r"(b):"memory");}
DIV mx(u32 b,u32 n){AV("mbarrier.arrive.expect_tx" SC " _,[%0],%1;"::"r"(b),"r"(n):"memory");}
DIV mw(u32 b,u32 ph){AV("{.reg .pred P1;L_%=:mbarrier.try_wait.parity.acquire.cta" SC " P1,[%0],%1;@!P1 bra L_%=;}"::"r"(b),"r"(ph):"memory");}
DIV tma2d(u32 d,u64 tm,int c0,int c1,u32 b){AV("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(d),"l"(tm),"r"(c0),"r"(c1),"r"(b):"memory");}
DIV fa(){AV(TC"fence::after_thread_sync;":::"memory");}
DIV fb_(){AV(TC"fence::before_thread_sync;":::"memory");}
DI u32 d_lo(u32 s){return((s>>4)&0x3FFFu)|65536u;}
DI u32 d_hi(){return 0x40004040u;}
__host__ __device__ constexpr u32 idesc(int M,int Nv){return 16u|((u32)(Nv>>3)<<17)|((u32)(M>>4)<<24);}
DIV umma(u32 d,u32 al,u32 ah,u32 bl,u32 bh,u32 id,u32 acc){
AV("{.reg .pred p;.reg .b64 da,db;setp.ne.b32 p,%6,0;mov.b64 da,{%1,%2};mov.b64 db,{%3,%4};" TC"mma" CG1 ".kind::f16 [%0],da,db,%5,p;}"
::"r"(d),"r"(al),"r"(ah),"r"(bl),"r"(bh),"r"(id),"r"(acc):"memory");}
DIV tc_cmt(u32 b){AV(TC"commit" CG1 ".mbarrier::arrive::one.shared::cluster.b64 [%0];"::"r"(b):"memory");}
DIV tld32(u32 a,u32(&v)[32]){
AV(TC"ld" SA ".32x32b.x32.b32 {" Q16 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},[%32];"
:O16(v,0),O16(v,16):"r"(a):"memory");}

template<bool C32>__global__ void __launch_bounds__(192,2) tc_norm64_2cta(
const __grid_constant__ CUtensorMap ta,const __grid_constant__ CUtensorMap tb,H16 C,int m){
constexpr int S=4;constexpr u32 AB=8192u,BB=16384u,SB=AB+BB;
extern SH __align__(1024) uc sd[];SH __align__(8) u64 fb[S],eb[S],trb,afb,epb;SH u32 th;
int wp=TX>>5,ln=TX&31;
if(!TX){F(s,S){mi(&fb[s],1u);mi(&eb[s],1u);}mi(&trb,1u);mi(&afb,1u);mi(&epb,128u);
AV("fence.mbarrier_init.release.cluster;":::"memory");}
SY;
if(wp==4){
AV("setmaxnreg.dec" SA ".u32 24;":::"memory");u64 pA=(u64)&ta,pB=(u64)&tb;
if(el1()){AV("prefetch.tensormap [%0];"::"l"(pA):"memory");AV("prefetch.tensormap [%0];"::"l"(pB):"memory");
int m0=(int)BX*64,st=0;u32 ph=0;
U1 for(int k=0;k<32;++k){mw(sm(&eb[st]),ph^1u);int kc=((k+(int)BX*5)&31)*64;
u32 bs=sm(&fb[st]),ad=sm(sd+(u32)st*SB);mx(bs,SB);tma2d(ad,pA,kc,m0,bs);tma2d(ad+AB,pB,kc,0,bs);
if(++st==S){st=0;ph^=1u;}}}
}else if(wp==5){
AV("setmaxnreg.dec" SA ".u32 24;":::"memory");
AV(TC"alloc" CG1 SA ".shared::cta.b32 [%0],%1;"::"r"(sm(&th)),"r"(128):"memory");
AV(TC"relinquish_alloc_permit" CG1 SA ";":::"memory");fb_();SW;
if(!ln)ma(sm(&trb));mw(sm(&trb),0u);fa();
u32 tb0=*(volatile u32*)&th,alo=d_lo(sm(sd)),blo=d_lo(sm(sd+AB)),HI=d_hi();
constexpr u32 ID=idesc(64,128);int st=0;u32 ph=0;
U1 for(int k=0;k<32;++k){mw(sm(&fb[st]),ph);fa();
if(el1()){u32 off=(u32)st*(SB>>4),as=alo+off,bs=blo+off;
F(kk,4)umma(tb0,as+2u*kk,HI,bs+2u*kk,HI,ID,(k|kk)!=0);tc_cmt(sm(&eb[st]));}
SW;if(++st==S){st=0;ph^=1u;}}
if(el1())tc_cmt(sm(&afb));SW;mw(sm(&epb),0u);fa();
AV(TC"dealloc" CG1 SA ".b32 %0,%1;"::"r"(tb0),"r"(128):"memory");
}else{
mw(sm(&trb),0u);fa();u32 tb0=*(volatile u32*)&th;mw(sm(&afb),0u);fa();
u32 trow=tb0+((u32)(32*wp)<<16);int row=(int)BX*64+wp*16+(ln&15);
bool act=((ln&16)==0)&&(row<m),c16=(UP(C)&15u)==0;
F(it,4){int cb=it*32;u32 v[32];tld32(trow+(u32)cb,v);AV(TC"wait::ld" SA ";":::"memory");
if(act){u32 p0[8],p1[8];
F(j,8){p0[j]=pk16(UF(v[2*j]),UF(v[2*j+1]));p1[j]=pk16(UF(v[16+2*j]),UF(v[16+2*j+1]));}
__half*dst=C+SZ(row)*N+cb;
if constexpr(C32){st256(dst,p0);st256(dst+16,p1);}
else if(c16){st128(dst,p0);st128(dst+8,p0+4);st128(dst+16,p1);st128(dst+24,p1+4);}
else{F(j,8){R32(dst+2*j)=p0[j];R32(dst+16+2*j)=p1[j];}}}}
fb_();ma(sm(&epb));}}

using PFN=CUresult(*)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,const cuuint64_t*,
const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill);
static bool mk_tma(PFN fn,CUtensorMap*tm,const void*p,u64 rows,u32 br,CUtensorMapL2promotion l2){
const cuuint64_t gd[2]={2048ull,rows},gs[1]={4096ull};const cuuint32_t bx[2]={64u,br},es[2]={1u,1u};
return fn(tm,CU_TENSOR_MAP_DATA_TYPE_FLOAT16,2u,const_cast<void*>(p),gd,gs,bx,es,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,l2,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;}
template<bool C32>static CE l_tc(C16 a,C16 b,H16 c,int m,CS s){
static PFN fn=nullptr;
if(!fn){void*p=nullptr;if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&p,12000,cudaEnableDefault)==cudaSuccess&&p)fn=(PFN)p;}
if(!fn)return cudaErrorNotSupported;
constexpr int DS=4*24576;static bool ok[MD]{};int dev=0;
if(cudaGetDevice(&dev)!=cudaSuccess||dev<0||dev>=MD)return cudaErrorInvalidDevice;
if(!ok[dev]){CE e=cudaFuncSetAttribute(tc_norm64_2cta<C32>,cudaFuncAttributeMaxDynamicSharedMemorySize,DS);if(e!=cudaSuccess)return e;ok[dev]=true;}
alignas(64) CUtensorMap ta{},tb{};
if(!mk_tma(fn,&ta,a,(u64)m,64u,CU_TENSOR_MAP_L2_PROMOTION_NONE)||
!mk_tma(fn,&tb,b,128ull,128u,CU_TENSOR_MAP_L2_PROMOTION_L2_256B))return cudaErrorInvalidValue;
tc_norm64_2cta<C32><<<dim3((m+63)/64,1,1),192,DS,s>>>(ta,tb,c,m);return cudaGetLastError();}
}
#define LGV(R) {gemv8w_fast<R><<<dim3(128,(m+(R)-1)/(R)),256,0,s>>>(a,b,c,m);return cudaGetLastError();}
#define LRM(BM) {dim3 g(16,(m+(BM)-1)/(BM));if(a32)rmma256_f2<BM,1><<<g,512,0,s>>>(a,b,c,m);else rmma256_f2<BM,0><<<g,512,0,s>>>(a,b,c,m);return cudaGetLastError();}
#define LWD(BN) {dim3 g(128/(BN),(m+15)/16);if(a32)k_wide_pipe<BN,1><<<g,256,0,s>>>(a,b,c,m);else k_wide_pipe<BN,0><<<g,256,0,s>>>(a,b,c,m);return cudaGetLastError();}
extern "C" int dispatch(C16 a,C16 b,H16 c,int m,CS s){
if(m<=0)return cudaSuccess;
if(m==1)LGV(1) if(m<=8)LGV(2)
bool a32=((UP(a)|UP(b))&31u)==0;
if(m<=64)LRM(8) if(m<=128)LRM(16)
if(m<=256)LWD(16) if(m<=512)LWD(32) if(m<=1536)LWD(64)
return(UP(c)&31u)==0?l_tc<true>(a,b,c,m,s):l_tc<false>(a,b,c,m,s);}
"""

_ACCEL={(9,0),(10,0),(10,3),(11,0),(12,0),(12,1)}
_LIBS=[]

def _find_nvcc()->str:
  if (n:=shutil.which("nvcc")): return n
  try:
    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME and (p:=pl.Path(CUDA_HOME)/"bin/nvcc").is_file(): return str(p)
  except Exception: pass
  if (p:=pl.Path("/usr/local/cuda/bin/nvcc")).is_file(): return str(p)
  raise RuntimeError("nvcc not found")

@functools.lru_cache(maxsize=None)
def _compile(cap):
  mj,mn=cap;sf="a" if cap in _ACCEL else ""
  inc=[x for h in ("cuda.h","cuda_fp16.h","cuda_runtime.h","stdint.h") for x in ("-include",h)]
  with tempfile.TemporaryDirectory(prefix="g4v1_") as d:
    src,so=pl.Path(d)/"k.cu",pl.Path(d)/"k.so"
    src.write_text(_CUDA_SOURCE,encoding="utf-8")
    r=sp.run([_find_nvcc(),f"-gencode=arch=compute_{mj}{mn}{sf},code=sm_{mj}{mn}{sf}",
      "-O3","-std=c++17",*inc,"--shared","-Xcompiler=-fPIC",str(src),"-o",str(so)],
      capture_output=True,text=True,timeout=90)
    if r.returncode: raise RuntimeError(f"nvcc failed: {r.stderr}")
    lib=ct.CDLL(str(so))
  _LIBS.append(lib);fn=lib.dispatch
  fn.argtypes=[ct.c_void_p]*3+[ct.c_int,ct.c_void_p];fn.restype=ct.c_int
  return fn

def run(A,B,C):
  """Compute C = A @ B.T (FP16 inputs/output, FP32 accumulation) in-place into C."""
  m=A.shape[0]
  if m==0: return
  if (not(A.is_cuda and B.is_cuda and C.is_cuda) or A.device!=B.device or A.device!=C.device
      or not(A.is_contiguous() and B.is_contiguous() and C.is_contiguous())
      or A.dtype!=torch.float16 or B.dtype!=torch.float16 or C.dtype!=torch.float16
      or A.ndim!=2 or B.ndim!=2 or C.ndim!=2 or A.shape[1]!=2048
      or B.shape!=(128,2048) or C.shape!=(m,128)
      or ((A.data_ptr()|B.data_ptr())&15)!=0 or (m>=9 and (C.data_ptr()&3)!=0)):
    torch.matmul(A,B.T,out=C); return
  with torch.cuda.device(A.device):
    cap=torch.cuda.get_device_capability(A.device)
    if cap[0]<10: torch.matmul(A,B.T,out=C); return
    st=_compile(cap)(A.data_ptr(),B.data_ptr(),C.data_ptr(),m,torch.cuda.current_stream(A.device).cuda_stream)
  if st: raise RuntimeError(f"GEMM dispatch failed with CUDA error {st}")
