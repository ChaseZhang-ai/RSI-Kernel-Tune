# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
# NOTICE: NVIDIA/cutlass PR-2881, 005_gemm_n256_k7168 (QianQu), 009_gemm_n5120_k2048.
from ctypes import c_int as CI,c_void_p as CV
from functools import lru_cache
from typing import Union
import torch as T
from cuda.bindings import driver as DR,nvrtc as NV
import cutlass,cutlass.cute as cute,cutlass.pipeline as PL,cutlass.utils as UT,cutlass.utils.blackwell_helpers as BH
from cutlass.cute.nvgpu import cpasync as CA,tcgen05 as TC
from cutlass.cute.runtime import from_dlpack as FL

Z=None
F6,F2,I6,I2,BL=cutlass.Float16,cutlass.Float32,cutlass.Int64,cutlass.Int32,cutlass.Boolean
CG,AT,TS,SP,MS,UP,UC=PL.CooperativeGroup,PL.Agent.Thread,UT.StaticPersistentTileScheduler,UT.PersistentTileSchedulerParams,PL.make_pipeline_state,PL.PipelineUserType.Producer,PL.PipelineUserType.Consumer
IA,IW=PL.pipeline_init_arrive,PL.pipeline_init_wait
SZ,SL,GM,FD,LT,SB,ML,MR,AP,CP,PF,MT,AR=cute.size,cute.slice_,cute.group_modes,cute.flat_divide,cute.local_tile,cute.size_in_bytes,cute.make_layout,cute.make_rmem_tensor,cute.append,cute.copy,cute.prefetch,cute.make_tensor,cute.arch
CT,KA,CL,TP,PD=cute.Tensor,cute.CopyAtom,cute.ComposedLayout,CA.tma_partition,CA.prefetch_descriptor

_S=r"""#define U unsigned
#define D __device__ __forceinline__
#define A asm volatile
#define R __restrict__
#define P const H*R
#define F(i,n) _Pragma("unroll") for(int i=0;i<(n);++i)
#define FL(i,a,b) for(int i=a;i<b;i+=32*W)
#define S(p) ((Z)__cvta_generic_to_shared(p))
#define O(v) "=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3]),"=r"(v.x[4]),"=r"(v.x[5]),"=r"(v.x[6]),"=r"(v.x[7])
#define G(m) asm("ld.global.nc." m ".v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":O(v):"l"(p))
#define G4(m) asm("ld.global.nc." m ".v4.b32 {%0,%1,%2,%3},[%4];":"=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3]):"l"(p))
#define IC if constexpr
#define C1 IC(CS>1)
#define SH __shared__
typedef U short H;typedef U Z;typedef U long long L;enum{N=5120,K=2048};
template<int X=8>struct V{Z x[X];};using V8=V<8>;
struct alignas(16) Q{float x,y,z,w;D void operator+=(const Q&r){x+=r.x;y+=r.y;z+=r.z;w+=r.w;}};
template<bool W,int X=8>D V<X> ld(P p){V<X> v;IC(X==8){IC(W)G("L1::no_allocate.L2::256B");else G("L1::evict_last");}else{IC(W)G4("L1::no_allocate.L2::256B");else G4("L1::evict_last");}return v;}
D void st(H*p,Q v){Z l,h;asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(l):"f"(v.y),"f"(v.x));asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(h):"f"(v.w),"f"(v.z));A("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(l),"r"(h):"memory");}
D Z ra(const void*p,Z r){Z x;A("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(x):"r"(S(p)),"r"(r));return x;}
D void mm(float(&c)[4],const V8&a,const V8&b,const V8&r){for(int d=0;d<8;d+=2)asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a.x[d]),"r"(b.x[d]),"r"(a.x[d+1]),"r"(b.x[d+1]),"r"(r.x[d]),"r"(r.x[d+1]));}
template<int MC,int NR,int W>__global__ __launch_bounds__(32*W)void gv(P A0,P B,H*R C,int){enum{KPT=K/(32*W),NP=KPT/2};SH float pt[MC][NR][W];SH alignas(16)H os[MC][NR];int I=threadIdx.x,w=I>>5,l=I&31,g=blockIdx.x*NR,k=KPT*I;V<NP> a[MC],b[NR];F(i,MC)a[i]=ld<0,NP>(A0+i*K+k);F(j,NR)b[j]=ld<1,NP>(B+(g+j)*K+k);F(i,MC)F(j,NR){float v=0.f;F(u,NP){float z;asm("{.reg .b16 a0,a1,b0,b1;.reg .f32 p;mov.b32 {a0,a1},%1;mov.b32 {b0,b1},%2;fma.rn.f32.f16 p,a0,b0,0f00000000;fma.rn.f32.f16 %0,a1,b1,p;}":"=f"(z):"r"(a[i].x[u]),"r"(b[j].x[u]));v+=z;}for(int o=16;o>=1;o>>=1)v+=__shfl_down_sync(-1u,v,o);if(l==0)pt[i][j][w]=v;}__syncthreads();if(I<MC*NR){int i=I/NR,j=I%NR;float s=0.f;F(u,W)s+=pt[i][j][u];H h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(s));os[i][j]=h;}__syncwarp();if(I<MC)*(uint2*)(C+I*N+g)=*(const uint2*)os[I];}
template<int TM,int TN,int CS,int W,bool Sw=0>__global__ __cluster_dims__(CS,1,1)__launch_bounds__(32*W,W>4?1:2)void gc(P A0,P B,H*R C,int m){enum{PN=TN+8,GR=TM*TN/4,PO=(GR+CS-1)/CS,KR=K/CS,KW=KR/W,MM=Sw?TN/16:TM/16,MN=Sw?TM/8:TN/8,BC=(!Sw&&TN>40)?(TN%40==0?5:4):TN/8,NB=Sw?1:TN/8/BC,BS=Sw?TN/8:BC,T4=TN/4};int g=blockIdx.x/CS,q=blockIdx.x%CS,M=blockIdx.y*TM,X=g*TN,I=threadIdx.x,w=I>>5,y=(I&31)>>2,t=I&3,k=((q+g)%CS)*KR+w*KW+t*16,o=q*PO,e=min(o+PO,GR);SH L b;extern SH __align__(16)U char sh[];auto R0=(float(*)[TM][PN])sh;SH Q E[CS][CS>1?PO:1];float a[MM][MN][4]={};
_Pragma("unroll 1")for(int s=0;s<KW;s+=64){V8 a_[TM/8];F(i,TM/8){int r=M+i*8+y;a_[i]=r<m?ld<0>(A0+r*K+k+s):V8{};}C1 if(s==0){if(I==0&&o<e)A("mbarrier.init.shared::cta.b64 [%0],1;fence.mbarrier_init.release.cluster;mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(S(&b)),"r"((Z)((e-o)*CS*16)):"memory");A("barrier.cluster.arrive.relaxed.aligned;":::"memory");}IC(Sw){F(i,MM){V8 b0=ld<1>(B+(X+(2*i)*8+y)*K+k+s),b1=ld<1>(B+(X+(2*i+1)*8+y)*K+k+s);F(j,MN)mm(a[i][j],b0,b1,a_[j]);}}else{F(jb,NB){V8 b_[BS];F(j,BS)b_[j]=ld<1>(B+(X+(jb*BS+j)*8+y)*K+k+s);F(i,MM)F(j,BS)mm(a[i][jb*BS+j],a_[2*i],a_[2*i+1],b_[j]);}}}F(i,MM)F(j,MN)F(l,4){int r=i*16+y+8*(l>>1),c=j*8+2*t+(l&1);(Sw?R0[w][c][r]:R0[w][r][c])=a[i][j][l];}__syncthreads();C1 A("barrier.cluster.wait.acquire.aligned;":::"memory");FL(i,I,GR){int r=i/T4,c=(i%T4)*4;Q v{};F(u,W)v+=*(const Q*)&R0[u][r][c];IC(CS==1){if(M+r<m)st(C+(M+r)*N+X+c,v);}else A("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0],{%1,%2,%3,%4},[%5];"::"r"(ra(&E[q][i%PO],i/PO)),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(ra(&b,i/PO)):"memory");}C1{if(o<e)A("{.reg .pred p;W_%=:mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],0;@!p bra W_%=;}"::"r"(S(&b)):"memory");FL(i,o+I,e){Q v{};F(u,CS)v+=E[u][i-o];int r=M+i/T4;if(r<m)st(C+r*N+X+(i%T4)*4,v);}}}"""

_GCL=((8,8,80,2,16,1),(16,16,80,2,16,0),(32,32,40,1,16,0))

def _k(r):
 if int(r[0]):raise RuntimeError(r[0])
 return r[1]if len(r)==2 else r[1:]

@lru_cache(Z)
def _M(a,b,k):
 v=["&gv<1,4,8>","&gv<2,4,4>"]+[f"&gc<{t},{n},{c},{w},{s}>"for _,t,n,c,w,s in _GCL]
 p=_k(NV.nvrtcCreateProgram(_S.encode(),b"k.cu",0,[],[]))
 try:
  for e in v:_k(NV.nvrtcAddNameExpression(p,e.encode()))
  _k(NV.nvrtcCompileProgram(p,2,[f"--gpu-architecture=sm_{a}{b}a".encode(),b"--std=c++17"]))
  ls=[bytes(_k(NV.nvrtcGetLoweredName(p,e.encode())))for e in v];cb=bytearray(_k(NV.nvrtcGetCUBINSize(p)));_k(NV.nvrtcGetCUBIN(p,cb))
 finally:_k(NV.nvrtcDestroyProgram(p))
 m,o=_k(DR.cuModuleLoadData(cb)),[]
 for s,sm in zip(ls,[0,0]+[w*t*(n+8)*4 for _,t,n,_,w,_ in _GCL]):
  fn=_k(DR.cuModuleGetFunction(m,s))
  if sm:_k(DR.cuFuncSetAttribute(fn,DR.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,sm))
  o.append((fn,sm))
 return tuple(o)

def _L(A,B,C,m,i,x,y,w):
 d=A.device
 with T.cuda.device(d):
  s=T.cuda.current_stream(d).cuda_stream;fn,sm=_M(*T.cuda.get_device_capability(d),int(_k(DR.cuCtxGetCurrent())))[i];p=((A.data_ptr(),B.data_ptr(),C.data_ptr(),m),(CV,CV,CV,CI))
  _k(DR.cuLaunchKernel(fn,x,y,1,w,1,1,sm,s,p,0))

def _mf():
 f,k=getattr(AR,"fence_proxy",Z),getattr(AR,"ProxyKind",Z)
 if f and k:return lambda:f(k.async_shared,space=AR.SharedSpace.shared_cta)
 return(lambda:f("async.shared",space="cta"))if f else getattr(AR,"fence_view_async_shared")

_FN,_TC=_mf(),getattr(UT,"get_num_tmem_alloc_cols",Z)or BH.get_num_tmem_alloc_cols

class PG:
 def __init__(self,m,c,S):self.m,self.s,self.S,self.E,self.T=m,c,int(S),PL.NamedBarrier(barrier_id=1,num_threads=128),PL.NamedBarrier(barrier_id=2,num_threads=160)
 @cute.jit
 def __call__(self,a:CT,b:CT,c:CT,mx:cutlass.Constexpr,st:DR.CUstream):
  self.y=y=UT.LayoutEnum.ROW_MAJOR;j=y.mma_major_mode();m0=BH.make_trivial_tiled_mma(F6,j,j,F2,TC.CtaGroup.TWO,self.m)
  v=int(SZ(m0.thr_id.shape));mt=(int(self.m[0]),int(self.m[1]),int(SZ(m0.shape_mnk,mode=[2]))*4);ct=(mt[0]//v,mt[1],mt[2])
  V=cute.tiled_divide(ML((*self.s,1)),(m0.thr_id.shape,));self.m,self.c,self.a,self.v=mt,ct,int(SZ(V.shape[2])),v
  e=BH.compute_epilogue_tile_shape(ct,True,y,F6);la,lb,le=BH.make_smem_layout_a,BH.make_smem_layout_b,BH.make_smem_layout_epi
  ab=SB(F6,la(m0,mt,F6,1))+SB(F6,lb(m0,mt,F6,1));co=SB(F6,le(F6,y,e,1));p=int(min((self.S-(1024+co*2))//ab,8));q=int(2+(self.S-ab*p-(1024+co*2))//co);self.p,self.q=p,q
  A0,B0,C0=la(m0,mt,F6,p),lb(m0,mt,F6,p),le(F6,y,e,q);self.n=int(_TC(m0.make_fragment_C(AP(m0.partition_shape_C(mt[:2]),2))))
  xa,xb=SL(A0,(Z,Z,Z,0)),SL(B0,(Z,Z,Z,0));self.b=int((SB(F6,xa)+SB(F6,xb))*v);ng=cute.nvgpu
  a1,ta=ng.make_tiled_tma_atom_A(BH.cluster_shape_to_tma_atom_A(self.s,m0.thr_id),a,xa,mt,m0,V.shape)
  b1,tb=ng.make_tiled_tma_atom_B(BH.cluster_shape_to_tma_atom_B(self.s,m0.thr_id),b,xb,mt,m0,V.shape)
  c1,tc=CA.make_tiled_tma_atom(CA.CopyBulkTensorTileS2GOp(),c,SL(C0,(Z,Z,0)),e)
  sp=SP(cute.zipped_divide(c,tiler=SL(ct,(Z,Z,0)))[(0,(Z,Z,Z))].shape,(*self.s,1))
  self.kernel(m0,a1,ta,b1,tb,c1,tc,V,A0,B0,C0,e,sp).launch(grid=TS.get_grid_shape(sp,mx),block=[192,1,1],cluster=(*self.s,1),stream=st)
 @cute.kernel
 def kernel(self,m0:cute.TiledMma,a1:KA,A:CT,b1:KA,B:CT,c1:KA,C:CT,V:cute.Layout,A0:CL,B0:CL,C0:Union[cute.Layout,CL],e:cute.Tile,sp:SP):
  w=AR.make_warp_uniform(AR.warp_idx())
  if w==5:PD(a1);PD(b1);PD(c1)
  x,_,_=AR.block_idx();y,_,_=AR.thread_idx();v=x%self.v;l=v==0;k0=V.get_flat_coord(AR.make_warp_uniform(AR.block_idx_in_cluster()))
  @cute.struct
  class S:
   a:cute.struct.MemRange[I6,self.p*2]
   b:cute.struct.MemRange[I6,4]
   d:I6
   h:I2
  Sm=UT.SmemAllocator();St=Sm.allocate(S)
  P=PL.PipelineTmaUmma.create(barrier_storage=St.a.data_ptr(),num_stages=self.p,producer_group=CG(AT),consumer_group=CG(AT,self.a),tx_count=self.b,cta_layout_vmnk=V,defer_sync=True)
  Q=PL.PipelineUmmaAsync.create(barrier_storage=St.b.data_ptr(),num_stages=2,producer_group=CG(AT),consumer_group=CG(AT,8),cta_layout_vmnk=V,defer_sync=True)
  M=UT.TmemAllocator(St.h,barrier_for_retrieve=self.T,allocator_warp_id=0,is_two_cta=True,two_cta_tmem_dealloc_mbar_ptr=St.d);IA(cluster_shape_mn=self.s,is_relaxed=True)
  As,Bs,Cs=Sm.allocate_tensor(F6,A0.outer,128,A0.inner),Sm.allocate_tensor(F6,B0.outer,128,B0.inner),Sm.allocate_tensor(F6,C0.outer,128,C0.inner)
  am=CA.create_tma_multicast_mask(V,k0,mcast_mode=2)if cutlass.const_expr(self.a>1)else Z
  Ag,Bg,Cg=LT(A,SL(self.m,(Z,0,Z)),(Z,Z,Z)),LT(B,SL(self.m,(0,Z,Z)),(Z,Z,Z)),LT(C,SL(self.m,(Z,Z,0)),(Z,Z,Z))
  N=SZ(Ag,mode=[3]);th=m0.get_slice(v);ca,cb,cc=th.partition_A(Ag),th.partition_B(Bg),th.partition_C(Cg)
  xa,ga=TP(a1,k0[2],ML(self.a),GM(As,0,3),GM(ca,0,3));xb,gb=TP(b1,k0[1],ML(1),GM(Bs,0,3),GM(cb,0,3))
  ra,rb=m0.make_fragment_A(As),m0.make_fragment_B(Bs);af=m0.make_fragment_C(AP(m0.partition_shape_C(self.m[:2]),2));IW(cluster_shape_mn=self.s)
  S0=TS.create(sp,AR.block_idx(),AR.grid_dim());W=S0.initial_work_tile_info();E,D,nc=self.E,self.p,self.q
  if w==5:
   u=MS(UP,D)
   while W.is_valid_tile:
    i=W.tile_idx;m=(i[0]//self.v,i[1],i[2]);sa,sb=ga[(Z,m[0],Z,m[2])],gb[(Z,m[1],Z,m[2])]
    for f in cutlass.range(0,min(D,N),unroll=1):PF(a1,sa[(Z,f)]);PF(b1,sb[(Z,f)])
    u.reset_count();k=BL(1)
    if u.count<N:k=P.producer_try_acquire(u)
    for t in cutlass.range(0,N,1,unroll=1):
     P.producer_acquire(u,k);br=P.producer_get_barrier(u)
     CP(a1,sa[(Z,u.count)],xa[(Z,u.index)],tma_bar_ptr=br,mcast_mask=am);CP(b1,sb[(Z,u.count)],xb[(Z,u.index)],tma_bar_ptr=br)
     if t<N-D:f0=u.count+D;PF(a1,sa[(Z,f0)]);PF(b1,sb[(Z,f0)])
     u.advance();k=BL(1)
     if u.count<N:k=P.producer_try_acquire(u)
    S0.advance_to_next_work();W=S0.get_current_work()
   P.producer_tail(u)
  elif w==4:
   M.wait_for_alloc();ab=MT(M.retrieve_ptr(F2),af.layout);p,c=MS(UP,2),MS(UC,D)
   while W.is_valid_tile:
    ac=ab[(Z,Z,Z,p.index)];c.reset_count();k=BL(1)
    if c.count<N:
     if l:k=P.consumer_try_wait(c)
    if l:Q.producer_acquire(p)
    m0.set(TC.Field.ACCUMULATE,False)
    for k1 in range(N):
     if l:
      P.consumer_wait(c,k)
      for j in cutlass.range(SZ(ra,mode=[2]),unroll_full=True):z=(Z,Z,j,c.index);cute.gemm(m0,ac,ra[z],rb[z],ac);m0.set(TC.Field.ACCUMULATE,True)
      P.consumer_release(c)
     c.advance();k=BL(1)
     if c.count<N:
      if l:k=P.consumer_try_wait(c)
    if l:Q.producer_commit(p);p.advance()
    S0.advance_to_next_work();W=S0.get_current_work()
   if l:Q.producer_tail(p)
  else:
   M.allocate(self.n);M.wait_for_alloc();tp=M.retrieve_ptr(F2);ab2=MT(tp,af.layout)
   op=BH.get_tmem_load_op(self.c,self.y,F6,F2,e,True);te=FD(ab2[((Z,Z),0,0,Z)],e);T2=TC.make_tmem_copy(op,te[(Z,Z,0,0,0)]);t3=T2.get_slice(y);Ab,Ra=t3.partition_S(te),MR(t3.partition_D(FD(cc[((Z,Z),0,0,Z,Z,Z)],e))[(Z,Z,Z,0,0,0,0,0)].shape,F2)
   rs=cute.make_tiled_copy_D(BH.get_smem_store_op(self.y,F6,F2,T2),T2);rC,Sc=rs.retile(MR(Ra.shape,F6)),rs.get_slice(y).partition_D(Cs)
   sp0,gp=TP(c1,0,ML(1),GM(Cs,0,2),GM(FD(cc[((Z,Z),0,0,Z,Z,Z)],e),0,2));K0=MS(UC,2);J=PL.PipelineTmaStore.create(num_stages=nc,producer_group=CG(AT,128))
   while W.is_valid_tile:
    i=W.tile_idx;m=(i[0]//self.v,i[1],i[2]);g0=gp[(Z,Z,Z,*m)];g1=GM(g0,1,cute.rank(g0));t0=Ab[(Z,Z,Z,Z,Z,K0.index)];Q.consumer_wait(K0)
    t1=GM(t0,3,cute.rank(t0));n=SZ(t1.shape,mode=[3]);pv=S0.num_tiles_executed*n
    for b0 in cutlass.range(n):
     CP(T2,t1[(Z,Z,Z,b0)],Ra);rC.store(rs.retile(Ra).load().to(F6));o=(pv+b0)%nc;CP(rs,rC,Sc[(Z,Z,Z,o)]);_FN();E.arrive_and_wait()
     if w==0:CP(c1,sp0[(Z,o)],g1[(Z,b0)]);J.producer_commit();J.producer_acquire()
     E.arrive_and_wait()
    AR.fence_view_async_tmem_load();E.arrive_and_wait()
    with cute.arch.elect_one():Q.consumer_release(K0)
    K0.advance();S0.advance_to_next_work();W=S0.get_current_work()
   J.producer_tail();M.relinquish_alloc_permit();E.arrive_and_wait();M.free(tp)

_C={}

@lru_cache(Z)
def _mx(di,n):
 with T.cuda.device(di):return int(UT.HardwareInfo().get_max_active_clusters(n))

def _rc(A,B,C,mt,cs):
 m,d=A.shape[0],A.device;di=d.index or 0;mx=_mx(di,cs[0]*cs[1]);tw=lambda x,r,c:FL(x.view(1,r,c).permute(1,2,0),assumed_align=16).mark_layout_dynamic(leading_dim=1)
 a,b,c=tw(A,m,2048),tw(B,5120,2048),tw(C,m,5120);st=DR.CUstream(T.cuda.current_stream(d).cuda_stream);k=(di,mt,cs,mx);fn=_C.get(k)
 if fn is Z:
  q=T.cuda.get_device_capability(d)
  try:cp=int(UT.get_smem_capacity_in_bytes(f"sm_{q[0]}{q[1]}"))
  except Exception:cp=int(T.cuda.get_device_properties(d).shared_memory_per_block_optin)
  fn=cute.compile(PG(mt,cs,cp),a,b,c,mx,st,options="--opt-level 2");_C[k]=fn
 fn(a,b,c,st)

def run(A,B,C):
 m=A.shape[0]
 if m==0:return
 al=32 if m<=32 else 16
 if any(not t.is_contiguous()or t.data_ptr()%al for t in(A,B,C)):T.mm(A,B.t(),out=C)
 elif m<=2:_L(A,B,C,m,m-1,1280,1,256 if m==1 else 128)
 elif m<=32:
  for i,(mx,tm,tn,cs,w,_)in enumerate(_GCL):
   if m<=mx:_L(A,B,C,m,i+2,(5120//tn)*cs,(m+tm-1)//tm,32*w);return
 elif m<=192:_rc(A,B,C,(256,128),(2,1))
 elif m<1536:_rc(A,B,C,(256,160),(2,1))
 else:_rc(A,B,C,(256,256),(2,2))
