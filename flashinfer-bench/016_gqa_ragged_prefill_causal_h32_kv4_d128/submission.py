# SPDX-License-Identifier: Apache-2.0
# Packed GQA and the one-key reduction follow Tencent Hyra submission 25891.
# Short/long dispatch is informed by CompoundingKernel Explorer's FlashInfer 016.
import torch,triton,triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import TensorMemoryLayout,allocate_tensor_memory,tcgen05_mma
try:from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
except ImportError:get_tmem_reg_layout=None
from triton.experimental.gluon.language.nvidia.hopper import mbarrier,tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GTD

_TINY_BN=(0,1,2,4,4,8,8,8,8)
_PCFG={0:(2,64,1,4,False,False),128:(4,32,2,4,True,True),512:(8,64,3,4,True,True),4096:(16,64,3,4,True,True)}
_ARCH={}

@triton.jit
def _one_key_gqa(Q,K,V,O,L,sc,S:tl.constexpr):
 g=tl.program_id(0);h=g*8+tl.arange(0,8);d=tl.arange(0,128)
 q=tl.load(Q+h[:,None]*S[1]+d[None,:]*S[2]).to(tl.float32)
 k=tl.load(K+g*S[4]+d*S[5]).to(tl.float32)
 v=tl.load(V+g*S[7]+d*S[8])
 tl.store(O+h[:,None]*S[10]+d[None,:]*S[11],tl.broadcast_to(v[None,:],(8,128)))
 tl.store(L+h*S[13],tl.sum(q*k[None,:],1)*sc)

@triton.jit
def _tiny(Q,K,V,O,L,sc,S:tl.constexpr,NQ:tl.constexpr,NK:tl.constexpr,BN:tl.constexpr):
 t=tl.program_id(0);h=tl.program_id(1);g=h//8;j=tl.arange(0,BN);d=tl.arange(0,128)
 ok=(j<NK)&(j<=t+NK-NQ)
 q=tl.load(Q+t*S[0]+h*S[1]+d*S[2]).to(tl.float32)
 k=tl.load(K+j[:,None]*S[3]+g*S[4]+d[None,:]*S[5],ok[:,None],0).to(tl.float32)
 v=tl.load(V+j[:,None]*S[6]+g*S[7]+d[None,:]*S[8],ok[:,None],0).to(tl.float32)
 s=tl.where(ok,tl.sum(k*q[None,:],1)*sc,-float("inf"))
 m=tl.where(t+NK>=NQ,tl.max(s,0),0.0);p=tl.exp2(s-m);z=tl.sum(p,0)
 tl.store(O+t*S[9]+h*S[10]+d*S[11],tl.sum(v*p[:,None],0)/z)
 tl.store(L+t*S[12]+h*S[13],m+tl.log2(z))

@triton.jit
def _step(q,K,V,ks,c,g,d,lim,kl,sc,m,z,a,S:tl.constexpr,MK:tl.constexpr):
 kth=ks+c
 if MK:
  ok=c<kl
  k=tl.load(K+kth[:,None]*S[3]+g*S[4]+d[None,:]*S[5],ok[:,None],0)
  v=tl.load(V+kth[:,None]*S[6]+g*S[7]+d[None,:]*S[8],ok[:,None],0)
 else:
  k=tl.load(K+kth[:,None]*S[3]+g*S[4]+d[None,:]*S[5])
  v=tl.load(V+kth[:,None]*S[6]+g*S[7]+d[None,:]*S[8])
 s=tl.dot(q,tl.trans(k))*sc
 if MK:s=tl.where((c[None,:]<lim[:,None])&(c[None,:]<kl),s,-float("inf"))
 nm=tl.maximum(m,tl.max(s,1));b=tl.where(nm==-float("inf"),0.0,nm)
 p=tl.exp2(s-b[:,None]);al=tl.exp2(m-b)
 z=z*al+tl.sum(p,1);a=tl.dot(p.to(tl.bfloat16),v,a*al[:,None])
 return nm,z,a

@triton.jit
def _short_gqa(Q,K,V,O,L,sc,S:tl.constexpr,NQ:tl.constexpr,NK:tl.constexpr,MT:tl.constexpr,BN:tl.constexpr):
 t0=tl.program_id(0)*MT;g=tl.program_id(1);x=tl.arange(0,MT*8)
 r=t0+x//8;h=g*8+x%8;d=tl.arange(0,128);c=tl.arange(0,BN)
 act=r<NQ;lim=r+1+NK-NQ;hi=tl.maximum(0,tl.minimum(t0+MT,NQ)+NK-NQ)
 q=tl.load(Q+r[:,None]*S[0]+h[:,None]*S[1]+d[None,:]*S[2],act[:,None]&(lim[:,None]>0),0)
 m=tl.full((MT*8,),-float("inf"),tl.float32);z=tl.zeros((MT*8,),tl.float32);a=tl.zeros((MT*8,128),tl.float32)
 for st in range(0,hi,BN):m,z,a=_step(q,K,V,0,st+c,g,d,lim,NK,sc,m,z,a,S,True)
 tl.store(O+r[:,None]*S[9]+h[:,None]*S[10]+d[None,:]*S[11],a/z[:,None],act[:,None])
 tl.store(L+r*S[12]+h*S[13],m+tl.log2(z),act)

@triton.jit
def _packed(Q,K,V,QO,KO,O,L,sc,S:tl.constexpr,B:tl.constexpr,MT:tl.constexpr,BN:tl.constexpr,RV:tl.constexpr,SP:tl.constexpr):
 ti=tl.program_id(0);g=tl.program_id(1)
 if RV:ti=tl.num_programs(0)-1-ti
 if B==1:seq=0;qs=tl.load(QO);qe=tl.load(QO+S[14]);f=qs+ti*MT
 else:
  rq=tl.arange(0,triton.next_power_of_2(B))
  qb=tl.load(QO+rq*S[14],rq<B,0);qn=tl.load(QO+(rq+1)*S[14],rq<B,0)
  cn=tl.cdiv(qn-qb,MT);en=tl.cumsum(cn);ow=(ti<en)&(en-cn<=ti)
  seq=tl.sum(tl.where(ow,rq,0),0);qs=tl.sum(tl.where(ow,qb,0),0);qe=tl.sum(tl.where(ow,qn,0),0)
  f=qs+(ti-tl.sum(tl.where(ow,en-cn,0),0))*MT
 if f<qe:
  ks=tl.load(KO+seq*S[15]);ke=tl.load(KO+(seq+1)*S[15]);kl=ke-ks
  x=tl.arange(0,MT*8);r=f+x//8;h=g*8+x%8;d=tl.arange(0,128);c=tl.arange(0,BN)
  act=(r>=qs)&(r<qe);lim=r+1+kl-qe;hi=tl.maximum(0,tl.minimum(f+MT,qe)+kl-qe)
  q=tl.load(Q+r[:,None]*S[0]+h[:,None]*S[1]+d[None,:]*S[2],act[:,None]&(lim[:,None]>0),0)
  m=tl.full((MT*8,),-float("inf"),tl.float32);z=tl.zeros((MT*8,),tl.float32);a=tl.zeros((MT*8,128),tl.float32)
  sp=0
  if SP:
   sp=tl.maximum(0,f+1+kl-qe)//BN*BN
   for st in range(0,sp,BN):m,z,a=_step(q,K,V,ks,st+c,g,d,lim,kl,sc,m,z,a,S,False)
  for st in range(sp,hi,BN):m,z,a=_step(q,K,V,ks,st+c,g,d,lim,kl,sc,m,z,a,S,True)
  tl.store(O+r[:,None]*S[9]+h[:,None]*S[10]+d[None,:]*S[11],tl.where(kl==0,0.0,a/z[:,None]),act[:,None])
  tl.store(L+r*S[12]+h*S[13],m+tl.log2(z),act)

@gluon.jit
def _add(a,b):return a+b

@gluon.jit
def _tinfo(QO,KO,pid,nt,B:gl.constexpr,MT:gl.constexpr,BN:gl.constexpr,RV:gl.constexpr,NW:gl.constexpr,LT:gl.constexpr):
 ti=pid//4;g=pid%4
 if RV:ti=nt-1-ti
 if B==1:
  seq=0;qs=gl.load(QO);qe=gl.load(QO+1);cn=(qe-qs+MT-1)//MT
  f=qs+(cn-1-ti)*MT;ht=(ti<cn)&(f<qe)
 else:
  rq=gl.arange(0,triton.next_power_of_2(B),layout=gl.BlockedLayout([1],[32],[NW],[0]))
  if LT:qb=gl.load(QO+rq,rq<B,0);qn=gl.load(QO+rq+1,rq<B,0)
  else:
   qb,qn=gl.inline_asm_elementwise(
    "{.reg .pred v;setp.ne.b32 v,$4,0;mov.b32 $0,0;mov.b32 $1,0;@v ld.global.b32 $0,[$2];@v ld.global.b32 $1,[$3];}",
    "=r,=r,l,l,r",[QO+rq,QO+rq+1,(rq<B).to(gl.int32)],dtype=(gl.int32,gl.int32),is_pure=True,pack=1)
  cn=(qn-qb+MT-1)//MT;en=gl.associative_scan(cn,0,_add);ow=(ti<en)&(en-cn<=ti)
  seq=gl.sum(gl.where(ow,rq,0),0);qs=gl.sum(gl.where(ow,qb,0),0);qe=gl.sum(gl.where(ow,qn,0),0)
  f=qs+gl.sum(gl.where(ow,en-1-ti,0),0)*MT;ht=f<qe
 ks=gl.load(KO+seq);ke=gl.load(KO+seq+1);kl=ke-ks
 hi=gl.maximum(0,gl.minimum(f+MT,qe)+kl-qe)
 nb=gl.where(ht,(hi+BN-1)//BN,0)
 return ht,g,f,qe,ks,kl,nb

# Producer-ring and Tensor Core barriers follow the Triton Gluon warp-specialization tutorial (MIT).
@gluon.jit
def _load_tiles(Q,K,V,QO,KO,qb,kb,vb,ho,rd,fr,nt,nw,B:gl.constexpr,MT:gl.constexpr,BN:gl.constexpr,ST:gl.constexpr,RV:gl.constexpr,LT:gl.constexpr):
 qr,qf=ho.index(0),ho.index(1);qi=0;ki=0
 for pid in range(gl.program_id(0),nw,gl.num_programs(0)):
  ht,g,f,qe,ks,kl,nb=_tinfo(QO,KO,pid,nt,B,MT,BN,RV,1,LT)
  if ht&(nb>0):
   if qi>0:mbarrier.wait(qf,(qi-1)&1)
   mbarrier.expect(qr,Q.block_type.nbytes)
   tma.async_copy_global_to_shared(Q,[f,g,0,0],qr,qb);qi+=1
   for i in range(nb):
    sl=ki%ST
    if ki>=ST:mbarrier.wait(fr.index(sl),(ki//ST-1)&1)
    bar=rd.index(sl);mbarrier.expect(bar,K.block_type.nbytes+V.block_type.nbytes)
    tma.async_copy_global_to_shared(K,[ks+i*BN,g,0],bar,kb.index(sl))
    tma.async_copy_global_to_shared(V,[ks+i*BN,g,0],bar,vb.index(sl));ki+=1

@gluon.jit
def _matrix_pipe(QO,KO,qb,kb,vb,ho,rd,fr,sc,pr,ac,nt,nw,B:gl.constexpr,MT:gl.constexpr,BN:gl.constexpr,ST:gl.constexpr,RV:gl.constexpr,LT:gl.constexpr):
 qr,qf,sr,sd,p_r,o_r=ho.index(0),ho.index(1),ho.index(2),ho.index(3),ho.index(4),ho.index(5)
 qi=0;ki=0
 for pid in range(gl.program_id(0),nw,gl.num_programs(0)):
  ht,g,f,qe,ks,kl,nb=_tinfo(QO,KO,pid,nt,B,MT,BN,RV,1,LT)
  if ht&(nb>0):
   mbarrier.wait(qr,qi&1);qi+=1
   for i in range(nb):
    sl=ki%ST;mbarrier.wait(rd.index(sl),(ki//ST)&1)
    if ki>0:mbarrier.wait(sd,(ki-1)&1)
    keys=kb.index(sl).reshape((BN,128)).permute((1,0))
    if i==nb-1:tcgen05_mma(qb.reshape((MT*8,128)),keys,sc,use_acc=False,mbarriers=[sr,qf])
    else:tcgen05_mma(qb.reshape((MT*8,128)),keys,sc,use_acc=False,mbarriers=[sr])
    if i>0:
     pv=ki-1;mbarrier.wait(p_r,pv&1)
     tcgen05_mma(pr,vb.index(pv%ST).reshape((BN,128)),ac,use_acc=i>1,mbarriers=[o_r,fr.index(pv%ST)])
    ki+=1
   la=ki-1;mbarrier.wait(p_r,la&1)
   tcgen05_mma(pr,vb.index(la%ST).reshape((BN,128)),ac,use_acc=nb>1,mbarriers=[o_r,fr.index(la%ST)])

@gluon.jit
def _sm_step(i,st,sr,sd,p_r,o_r,sc,pr,ac,m,sm,co,r,c,sf,BN:gl.constexpr,MG:gl.constexpr,SL:gl.constexpr,PL:gl.constexpr,OL:gl.constexpr,MK:gl.constexpr):
 mbarrier.wait(sr,st&1);s=sc.load(SL)
 gt=gl.inline_asm_elementwise("bar.sync 7,128;mov.b32 $0,$1;","=r,r",[st],dtype=gl.int32,is_pure=False,pack=1)
 mbarrier.arrive(sd,pred=gt>=0)
 if MK:s=gl.where(c[None,:]<=((co-i*BN)+r//8)[:,None],s*sf,-float("inf"))
 else:s=s*sf
 tm=gl.max(s,1);nm=gl.where(tm>m,tm+MG,m);b=gl.where(nm==-float("inf"),0.0,nm)
 p=gl.exp2(s-b[:,None]);pp=gl.convert_layout(p.to(gl.bfloat16),PL)
 if i==0:sm=gl.sum(p,1)
 else:
  al=gl.exp2(m-b);sm=sm*al+gl.sum(p,1);mbarrier.wait(o_r,(st-1)&1)
  if gl.max((nm!=m).to(gl.int32),0)!=0:ac.store(ac.load(OL)*gl.convert_layout(al,gl.SliceLayout(1,OL))[:,None])
 pr.store(pp)
 gt=gl.inline_asm_elementwise("bar.sync 7,128;mov.b32 $0,$1;","=r,r",[st],dtype=gl.int32,is_pure=False,pack=1)
 mbarrier.arrive(p_r,pred=gt>=0)
 return nm,sm

@gluon.jit
def _sm_pipe(QO,KO,O,L,ho,sc,pr,ac,nt,nw,sf,B:gl.constexpr,MT:gl.constexpr,BN:gl.constexpr,RV:gl.constexpr,MG:gl.constexpr,LT:gl.constexpr,SL:gl.constexpr,PL:gl.constexpr,OL:gl.constexpr):
 sr,sd,p_r,o_r=ho.index(2),ho.index(3),ho.index(4),ho.index(5);st=0
 for pid in range(gl.program_id(0),nw,gl.num_programs(0)):
  ht,g,f,qe,ks,kl,nb=_tinfo(QO,KO,pid,nt,B,MT,BN,RV,4,LT)
  if ht:
   m=gl.full((MT*8,),-float("inf"),gl.float32,layout=gl.SliceLayout(1,SL))
   sm=gl.full((MT*8,),0.0,gl.float32,layout=gl.SliceLayout(1,SL))
   if nb>0:
    fb=gl.minimum(gl.maximum(0,f+1+kl-qe)//BN,nb)
    for i in range(0,fb):
     m,sm=_sm_step(i,st,sr,sd,p_r,o_r,sc,pr,ac,m,sm,0,0,0,sf,BN,MG,SL,PL,OL,False);st+=1
    r=gl.arange(0,MT*8,layout=gl.SliceLayout(1,SL));c=gl.arange(0,BN,layout=gl.SliceLayout(0,SL));co=f+kl-qe
    for i in range(fb,nb):
     m,sm=_sm_step(i,st,sr,sd,p_r,o_r,sc,pr,ac,m,sm,co,r,c,sf,BN,MG,SL,PL,OL,True);st+=1
    mbarrier.wait(o_r,(st-1)&1)
   x=gl.arange(0,MT*8,layout=gl.SliceLayout(1,OL));d=gl.arange(0,128,layout=gl.SliceLayout(0,OL))
   row=f+x//8;rh=row*32+g*8+x%8;act=row<qe
   gl.store(L+rh,gl.convert_layout(m+gl.log2(sm),gl.SliceLayout(1,OL)),act)
   if nb>0:out=(ac.load(OL)/gl.convert_layout(sm,gl.SliceLayout(1,OL))[:,None]).to(gl.bfloat16)
   else:out=(gl.full((MT*8,128),0.0,gl.float32,OL)+gl.where(kl==0,0.0,float("nan"))).to(gl.bfloat16)
   gl.store(O+rh[:,None]*128+d[None,:],out,act[:,None])

@gluon.jit
def _gluon_long(Q,K,V,QO,KO,O,L,sf,nt,nw,B:gl.constexpr,MT:gl.constexpr,BN:gl.constexpr,ST:gl.constexpr,RV:gl.constexpr,MG:gl.constexpr,LT:gl.constexpr):
 qb=gl.allocate_shared_memory(gl.bfloat16,Q.block_type.shape,Q.layout)
 kb=gl.allocate_shared_memory(gl.bfloat16,[ST]+K.block_type.shape,K.layout)
 vb=gl.allocate_shared_memory(gl.bfloat16,[ST]+V.block_type.shape,V.layout)
 ho=gl.allocate_shared_memory(gl.int64,[6,1],mbarrier.MBarrierLayout())
 for i in gl.static_range(6):mbarrier.init(ho.index(i),count=1)
 rd=gl.allocate_shared_memory(gl.int64,[ST,1],mbarrier.MBarrierLayout())
 fr=gl.allocate_shared_memory(gl.int64,[ST,1],mbarrier.MBarrierLayout())
 for sl in gl.static_range(ST):mbarrier.init(rd.index(sl),count=1);mbarrier.init(fr.index(sl),count=1)
 st:gl.constexpr=TensorMemoryLayout([MT*8,BN],col_stride=1)
 ot:gl.constexpr=TensorMemoryLayout([MT*8,128],col_stride=1)
 sc=allocate_tensor_memory(gl.float32,[MT*8,BN],st)
 pr=allocate_tensor_memory(gl.bfloat16,[MT*8,BN],st)
 ac=allocate_tensor_memory(gl.float32,[MT*8,128],ot)
 if LT:
  sl_l:gl.constexpr=get_tmem_reg_layout(gl.float32,(MT*8,BN),st,4)
  pl_l:gl.constexpr=get_tmem_reg_layout(gl.bfloat16,(MT*8,BN),st,4)
  ol_l:gl.constexpr=get_tmem_reg_layout(gl.float32,(MT*8,128),ot,4)
 else:
  sl_l:gl.constexpr=sc.get_reg_layout(4);pl_l:gl.constexpr=pr.get_reg_layout(4);ol_l:gl.constexpr=ac.get_reg_layout(4)
 gl.warp_specialize([
  (_sm_pipe,(QO,KO,O,L,ho,sc,pr,ac,nt,nw,sf,B,MT,BN,RV,MG,LT,sl_l,pl_l,ol_l)),
  (_load_tiles,(Q,K,V,QO,KO,qb,kb,vb,ho,rd,fr,nt,nw,B,MT,BN,ST,RV,LT)),
  (_matrix_pipe,(QO,KO,qb,kb,vb,ho,rd,fr,sc,pr,ac,nt,nw,B,MT,BN,ST,RV,LT)),
 ],[1,1],[40,40])
 for i in gl.static_range(6):mbarrier.invalidate(ho.index(i))
 for sl in gl.static_range(ST):mbarrier.invalidate(rd.index(sl));mbarrier.invalidate(fr.index(sl))

def _eligible(q,k,v,qo,ko,o,l):
 if not all(t.is_contiguous() for t in (q,k,v,qo,ko,o,l)):return 0
 if (q.data_ptr()|k.data_ptr()|v.data_ptr())&15:return 0
 d=q.device;i=d.index if d.index is not None else torch.cuda.current_device()
 info=_ARCH.get(i)
 if info is None:
  p=torch.cuda.get_device_properties(d)
  info=(p.major==10 and p.shared_memory_per_block_optin>=161*1024,p.multi_processor_count);_ARCH[i]=info
 return info[1] if info[0] else 0

def _launch_gluon(q,k,v,qo,ko,o,l,sf,b,ns):
 mt,bn,st=16,64,4;nq=q.shape[0]
 qd=GTD(q,[nq,4,8,128],[4096,1024,128,1],[mt,1,8,128],gl.NVMMASharedLayout(128,16,rank=4))
 kd=GTD(k,list(k.shape),[512,128,1],[bn,1,128],gl.NVMMASharedLayout(128,16,rank=3))
 vd=GTD(v,list(v.shape),[512,128,1],[bn,1,128],gl.NVMMASharedLayout(128,16,rank=3))
 nt=(nq+(mt-1)*b)//mt;nw=nt*4
 _gluon_long[(min(nw,ns),)](qd,kd,vd,qo,ko,o,l,sf,nt,nw,b,mt,bn,st,True,8.0,get_tmem_reg_layout is not None,num_warps=4)

def run(q,k,v,qo_indptr,kv_indptr,sm_scale,output,lse):
 nq,nk,b=q.shape[0],k.shape[0],qo_indptr.shape[0]-1
 if nq==0:return
 sf=sm_scale*1.4426950408889634
 if nq>=512 and nk>0:
  ns=_eligible(q,k,v,qo_indptr,kv_indptr,output,lse)
  if ns:_launch_gluon(q,k,v,qo_indptr,kv_indptr,output,lse,sf,b,ns);return
 S=(*q.stride(),*k.stride(),*v.stride(),*output.stride(),*lse.stride())
 if nq==nk==b==1:_one_key_gqa[(4,)](q,k,v,output,lse,sf,S,num_warps=4,num_stages=1)
 elif b==1 and nq<=64 and 0<nk<=8:_tiny[(nq,32)](q,k,v,output,lse,sf,S,nq,nk,_TINY_BN[nk],num_warps=1,num_stages=1)
 elif b==1 and nq<=64 and 8<nk<=64:_short_gqa[(triton.cdiv(nq,2),4)](q,k,v,output,lse,sf,S,nq,nk,2,32,num_warps=2,num_stages=1)
 else:
  mt,bn,st,w,rv,sp=_PCFG[4096 if nq>=4096 else 512 if nq>=512 else 128 if nq>=128 else 0]
  S+=(qo_indptr.stride(0),kv_indptr.stride(0));nt=(nq+(mt-1)*b)//mt
  _packed[(nt,4)](q,k,v,qo_indptr,kv_indptr,output,lse,sf,S,b,mt,bn,rv,sp,num_warps=w,num_stages=st)
