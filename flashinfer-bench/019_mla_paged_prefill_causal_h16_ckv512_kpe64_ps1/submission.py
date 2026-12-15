# SPDX-License-Identifier: Apache-2.0
# B200 MLA (gen5_v2): Same-iter BN=64 ST=2 Gluon (tot>=128,320-TMEM,adaptive gather)+Unsplit BM=32+1h Short+w=8 DIR+bf16 Split-KV.
# Attribution: 019 seeds c18c0fe/c64fc642, repo 011/016 Gluon (Apache-2.0); Triton Gluon tutorials, AKO4X 2D PDL merge (MIT).

import inspect,torch,triton
import triton.language as tl
from triton.language import arange as _A,load as _L,store as _S,where as _W
from triton.language.extra.cuda import gdc_launch_dependents as gdc_go,gdc_wait
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
TML,atm,tmc,mma,_gtr=bw.TensorMemoryLayout,bw.allocate_tensor_memory,bw.tcgen05_commit,bw.tcgen05_mma,getattr(bw,"get_tmem_reg_layout",None)
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared as fsh,mbarrier as mb,tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GD

_L2E=1.4426950408889634
_cp,_gw=tma.async_copy_global_to_shared,gl.where
GF,GB,GI,G6=gl.float32,gl.bfloat16,gl.int32,gl.int64
TF,TB,T6=tl.float32,tl.bfloat16,tl.int64
_COL_STRIDE=gl.constexpr("col_stride" in inspect.signature(bw.TensorMemoryLayout).parameters)
_LEGACY_TMEM=gl.constexpr(_gtr is not None)
_GWS,_SWS,_DEV=[None,None],[None,None],{}

def _di(d):
 k=d.index;v=_DEV.get(k)
 if v is None:p=torch.cuda.get_device_properties(d);v=(p.major==10 and p.shared_memory_per_block_optin>=225*1024,p.multi_processor_count);_DEV[k]=v
 return v

@gluon.jit
def _add(a,b):return a+b

@gluon.jit
def _sm(sh:gl.constexpr,ly:gl.constexpr):return gl.allocate_shared_memory(GB,sh,ly)

@gluon.jit
def _sm4(sh:gl.constexpr,ly:gl.constexpr):return _sm(sh,ly),_sm(sh,ly),_sm(sh,ly),_sm(sh,ly)

@gluon.jit
def _mkb(N:gl.constexpr):
 b=gl.allocate_shared_memory(G6,[N,1],mb.MBarrierLayout())
 for i in gl.static_range(N):mb.init(b.index(i),count=1)
 return b

@gluon.jit
def _rmb(b,N:gl.constexpr):
 for i in gl.static_range(N):mb.invalidate(b.index(i))

@gluon.jit
def _tma4(d,r,b,x0,x1,x2,x3):
 _cp(d,[r,0],b,x0);_cp(d,[r,128],b,x1);_cp(d,[r,256],b,x2);_cp(d,[r,384],b,x3)

@gluon.jit
def _m(a,b,d,u=True):mma(a,b.permute((1,0)),d,use_acc=u)

@gluon.jit
def _pv(c0,c1,c2,c3,pb,oa,s,p):
 u=p>0
 _m(c0.index(s).permute((1,0)),pb,oa.index(0),u);_m(c1.index(s).permute((1,0)),pb,oa.index(1),u)
 _m(c2.index(s).permute((1,0)),pb,oa.index(2),u);_m(c3.index(s).permute((1,0)),pb,oa.index(3),u)

@gluon.jit
def _arr(b,i):
 g=gl.inline_asm_elementwise("bar.sync 7, 128; mov.b32 $0, $1;","=r,r",[i],dtype=GI,is_pure=False,pack=1)
 mb.arrive(b,pred=g>=0)

@gluon.jit
def _g_load(qd,rd,cd,kd,q0,q1,q2,q3,qr,c0,c1,c2,c3,kp,cb,ry,fr,fst,ks,nb,ST:gl.constexpr):
 if nb>0:
  qb=cb.index(0);mb.expect(qb,4*qd.block_type.nbytes+rd.block_type.nbytes);qr0=fst*16
  _tma4(qd,qr0,qb,q0,q1,q2,q3);_cp(rd,[qr0,0],qb,qr)
  kb:gl.constexpr=4*cd.block_type.nbytes+kd.block_type.nbytes
  for i in range(nb):
   s=i%ST
   if i>=ST:mb.wait(fr.index(s),((i//ST)-1)&1)
   b=ry.index(s);mb.expect(b,kb);kr=ks+i*64
   _tma4(cd,kr,b,c0.index(s),c1.index(s),c2.index(s),c3.index(s));_cp(kd,[kr,0],b,kp.index(s))

@gluon.jit
def _g_mma(q0,q1,q2,q3,qr,c0,c1,c2,c3,kp,pb,cb,ry,fr,ss,oa,nb,ST:gl.constexpr):
 if nb>0:
  qb,pb_,ob,sr=cb.index(0),cb.index(1),cb.index(2),cb.index(3);mb.wait(qb,0)
  for i in range(nb):
   s=i%ST;mb.wait(ry.index(s),(i//ST)&1)
   _m(qr,kp.index(s),ss,False);_m(q0,c0.index(s),ss);_m(q1,c1.index(s),ss);_m(q2,c2.index(s),ss);_m(q3,c3.index(s),ss)
   tmc(sr);mb.wait(pb_,i&1);_pv(c0,c1,c2,c3,pb,oa,s,i);tmc(ob);tmc(fr.index(s))

@gluon.jit
def _g_soft(O,L,sc,pb,cb,ss,oa,fst,qe,kl,nb,SL:gl.constexpr,OL:gl.constexpr):
 pb_,ob,sr=cb.index(1),cb.index(2),cb.index(3)
 s1:gl.constexpr=gl.SliceLayout(1,SL);al_l:gl.constexpr=gl.SliceLayout(0,OL)
 r=gl.arange(0,64,layout=s1);c=gl.arange(0,64,layout=gl.SliceLayout(0,SL))
 tr=fst+r//16;rlim=_gw(tr<qe,kl-qe+tr+1,0);fnb=gl.maximum(0,kl-qe+fst+1)//64
 m=gl.full((64,),-float("inf"),GF,s1);z=gl.full((64,),0.0,GF,s1)
 for i in range(nb):
  mb.wait(sr,i&1);s=ss.load(SL)
  s=s*sc if i<fnb else _gw(i*64+c[None,:]<rlim[:,None],s*sc,-float("inf"))
  tm=gl.max(s,1);nm=_gw(tm>m,tm+8.0,m);pv=nm if i<fnb else _gw(nm==-float("inf"),0.0,nm)
  p=gl.exp2(s-pv[:,None]);al=gl.exp2(m-pv);z=z*al+gl.sum(p,1)
  if i>0:
   mb.wait(ob,(i-1)&1)
   if gl.max((nm!=m).to(GI),0)!=0:
    cr=gl.convert_layout(al,al_l)
    for k in gl.static_range(4):oa.index(k).store(oa.index(k).load(OL)*cr[None,:])
  m=nm;pb.store(p.to(GB));fsh();_arr(pb_,i)
 f64=fst.to(G6)*16;ro=f64+gl.arange(0,64,layout=al_l);co=gl.arange(0,128,layout=gl.SliceLayout(1,OL))
 rm=(ro//16)<qe;ef=_gw(kl>0,float("nan"),0.0);op=O+ro[None,:]*512+co[:,None]
 if nb>0:
  mb.wait(ob,(nb-1)&1);dn=gl.convert_layout(z,al_l);iv=1.0/_gw(dn>0.0,dn,1.0);vd=dn>0.0
  for k in gl.static_range(4):gl.store(op+k*128,_gw(vd[None,:],oa.index(k).load(OL)*iv[None,:],ef).to(GB),rm[None,:])
 else:
  zt=(gl.full((128,64),0.0,GF,OL)+ef).to(GB)
  for k in gl.static_range(4):gl.store(op+k*128,zt,rm[None,:])
 rl=f64+r;gl.store(L+rl,m+gl.log2(z),(rl//16)<qe)

@gluon.jit
def _gluon_wide(qd,rd,cd,kd,QO,KO,O,L,sc,B,SGL:gl.constexpr,BS:gl.constexpr,ST:gl.constexpr):
 pid=gl.program_id(0)
 if SGL:seq=0;qs,qe=gl.load(QO),gl.load(QO+1);fst=qs+(gl.num_programs(0)-1-pid)*4
 else:
  req=gl.arange(0,BS,layout=gl.BlockedLayout([1],[32],[4],[0]))
  if _LEGACY_TMEM:qb,qn=gl.load(QO+req,req<B,0),gl.load(QO+req+1,req<B,0)
  else:qb,qn=gl.inline_asm_elementwise("{.reg .pred p;setp.ne.b32 p,$4,0;mov.b32 $0,0;mov.b32 $1,0;@p ld.global.b32 $0,[$2];@p ld.global.b32 $1,[$3];}","=r,=r,l,l,r",[QO+req,QO+req+1,(req<B).to(GI)],dtype=(GI,GI),is_pure=True,pack=1)
  cnt=(qn-qb+3)//4;end=gl.associative_scan(cnt,0,_add);ow=(pid<end)&(end-cnt<=pid)
  seq=gl.sum(_gw(ow,req,0),0);qs=gl.sum(_gw(ow,qb,0),0);qe=gl.sum(_gw(ow,qn,0),0);fst=qs+gl.sum(_gw(ow,end-1-pid,0),0)*4
 if fst<qe:
  ks,ke=gl.load(KO+seq),gl.load(KO+seq+1);kl=ke-ks
  nb=(gl.maximum(0,kl-qe+gl.minimum(fst+4,qe))+63)//64
  ql:gl.constexpr=qd.layout;cl:gl.constexpr=cd.layout;rl:gl.constexpr=rd.layout;el:gl.constexpr=kd.layout
  q0,q1,q2,q3=_sm4([64,128],ql);qr,pb=_sm([64,64],rl),_sm([64,64],rl)
  c0,c1,c2,c3=_sm4([ST,64,128],cl);kp=_sm([ST,64,64],el)
  cb,ry,fr=_mkb(4),_mkb(ST),_mkb(ST)
  if _COL_STRIDE:st_t:gl.constexpr=TML([64,64],col_stride=1);ot_t:gl.constexpr=TML([128,64],col_stride=1)
  else:st_t:gl.constexpr=TML([64,64],unpacked=True);ot_t:gl.constexpr=TML([128,64],unpacked=True)
  ss=atm(GF,[64,64],st_t);oa=atm(GF,[4,128,64],ot_t)
  if _LEGACY_TMEM:sl:gl.constexpr=_gtr(GF,(64,64),st_t,4);ol:gl.constexpr=_gtr(GF,(128,64),ot_t,4)
  else:sl:gl.constexpr=ss.get_reg_layout(4);ol:gl.constexpr=oa.index(0).get_reg_layout(4)
  gl.warp_specialize([
   (_g_soft,(O,L,sc,pb,cb,ss,oa,fst,qe,kl,nb,sl,ol)),
   (_g_load,(qd,rd,cd,kd,q0,q1,q2,q3,qr,c0,c1,c2,c3,kp,cb,ry,fr,fst,ks,nb,ST)),
   (_g_mma,(q0,q1,q2,q3,qr,c0,c1,c2,c3,kp,pb,cb,ry,fr,ss,oa,nb,ST)),
  ],[1,1],[24,24])
  _rmb(cb,4);_rmb(ry,ST);_rmb(fr,ST)

@triton.jit(do_not_specialize=["K"])
def _gather_kv(CKV,KPE,IX,GC,GE,K,sck,skp,BK:tl.constexpr):
 k=tl.program_id(0)*BK+_A(0,BK);mk=k<K;pg=_L(IX+k,mk,0).to(T6);d,e=_A(0,512),_A(0,64);k64=k[:,None].to(T6)
 _S(GC+k64*512+d[None,:],_L(CKV+pg[:,None]*sck+d[None,:],mk[:,None],0),mk[:,None])
 _S(GE+k64*64+e[None,:],_L(KPE+pg[:,None]*skp+e[None,:],mk[:,None],0),mk[:,None])

@triton.jit
def _s1(C,E,PG,k0,pos,lim,c0,e0,d,e,q,r,sc):
 pv=pos<lim;pg=_L(PG+k0+pos,pv,0).to(T6)
 ck=_L(C+pg[:,None]*c0+d[None,:],pv[:,None],0).to(TF);kp=_L(E+pg[:,None]*e0+e[None,:],pv[:,None],0).to(TF)
 return ck,_W(pv,(tl.sum(ck*q[None,:],1)+tl.sum(kp*r[None,:],1))*sc,-float("inf"))

@triton.jit(do_not_specialize=["B"])
def _short_1h(Q,R,C,E,QO,KO,PG,O,L,sc,a0,a1,b0,b1,c0,e0,o0,o1,l0,B,SGL:tl.constexpr,BS:tl.constexpr,BN:tl.constexpr,LOOP:tl.constexpr):
 tok,h=tl.program_id(0),tl.program_id(1)
 if SGL:seq,qe=0,_L(QO+1)
 else:
  rb=_A(0,BS);qb,qn=_L(QO+rb,rb<B,0),_L(QO+rb+1,rb<B,0)
  ow=(tok>=qb)&(tok<qn);seq=tl.sum(_W(ow,rb,0),0);qe=tl.sum(_W(ow,qn,0),0)
 k0,k1=_L(KO+seq),_L(KO+seq+1);kl=k1-k0;lim=tl.maximum(0,kl-qe+tok+1)
 d,e,n=_A(0,512),_A(0,64),_A(0,BN);t64=tok.to(T6)
 q=_L(Q+t64*a0+h*a1+d).to(TF);r=_L(R+t64*b0+h*b1+e).to(TF)
 if LOOP:
  mx=tl.full((), -float("inf"),TF);z=tl.zeros((),TF);acc=tl.zeros((512,),TF)
  for st in range(0,lim,BN):
   ck,lg=_s1(C,E,PG,k0,st+n,lim,c0,e0,d,e,q,r,sc)
   nmx=tl.maximum(mx,tl.max(lg,0));piv=_W(nmx==-float("inf"),0.0,nmx)
   al=tl.exp2(mx-piv);p=tl.exp2(lg-piv);z=z*al+tl.sum(p,0);acc=acc*al+tl.sum(ck*p[:,None],0);mx=nmx
 else:
  ck,lg=_s1(C,E,PG,k0,n,lim,c0,e0,d,e,q,r,sc)
  mx=tl.max(lg,0);p=tl.exp2(lg-_W(mx==-float("inf"),0.0,mx));z=tl.sum(p,0);acc=tl.sum(ck*p[:,None],0)
 acc=_W((z==0.0)&(kl>0),float("nan"),acc/_W(z>0.0,z,1.0))
 _S(O+t64*o0+h*o1+d,acc.to(TB));_S(L+t64*l0+h,mx+tl.log2(z))

@triton.jit(do_not_specialize=["B"])
def _prefill(Q,R,C,E,QO,KO,PG,O,L,sc,a0,a1,b0,b1,c0,e0,o0,o1,l0,B,SGL:tl.constexpr,BS:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,SP:tl.constexpr=1,DIR:tl.constexpr=0):
 BT:tl.constexpr=BM//16
 part,tile=(tl.program_id(0),tl.program_id(1))if SP>1 else(0,tl.program_id(0))
 if SGL:
  seq,qs,qe=0,_L(QO),_L(QO+1)
  fst=qs+(qe-1-tile if BT==1 else(tl.num_programs(1 if SP>1 else 0)-1-tile)*BT)
 else:
  rb=_A(0,BS);qb,qn=_L(QO+rb,rb<B,0),_L(QO+rb+1,rb<B,0)
  if BT==1:ow=(tile>=qb)&(tile<qn);rf=qn-1-tile
  else:cnt=tl.cdiv(qn-qb,BT);aft=tl.cumsum(cnt,0);ow=(tile<aft)&(tile>=aft-cnt);rf=(aft-1-tile)*BT
  seq,qs,qe=tl.sum(_W(ow,rb,0),0),tl.sum(_W(ow,qb,0),0),tl.sum(_W(ow,qn,0),0);fst=qs+tl.sum(_W(ow,rf,0),0)
 if fst<qe:
  k0,k1=_L(KO+seq),_L(KO+seq+1);kl=k1-k0
  m,n,d,e=_A(0,BM),_A(0,BN),_A(0,512),_A(0,64)
  tok,hd=fst+m//16,m%16;qm=tok<qe;t1=tok.to(T6);t2=t1[:,None]
  q=_L(Q+t2*a0+hd[:,None]*a1+d[None,:],qm[:,None],0);r=_L(R+t2*b0+hd[:,None]*b1+e[None,:],qm[:,None],0)
  lim=tl.maximum(0,kl-qe+tl.minimum(fst+BT,qe))
  if DIR:
   pv=n<lim;pg=_L(PG+k0+n,pv,0).to(T6)
   ck=_L(C+pg[:,None]*c0+d[None,:],pv[:,None],0);kp=_L(E+pg[:,None]*e0+e[None,:],pv[:,None],0)
   lg=_W(pv[None,:],tl.dot(r,tl.trans(kp),tl.dot(q,tl.trans(ck)))*sc,-float("inf"))
   mx=tl.max(lg,1);p=tl.exp2(lg-_W(mx==-float("inf"),0.0,mx)[:,None]);z=tl.sum(p,1);acc=tl.dot(p.to(TB),ck)
  else:
   mx=tl.full((BM,),-float("inf"),TF);z=tl.full((BM,),0.0,TF);acc=tl.full((BM,512),0.0,TF);lps=tl.cdiv(lim,BN)
   if SP>1:w=tl.cdiv(lps,SP);bg=tl.minimum(part*w,lps);fn=tl.minimum(bg+w,lps)
   else:bg,fn=0,lps
   for t in range(bg,fn):
    pos=t*BN+n;pv=pos<lim;pg=_L(PG+k0+pos,pv,0).to(T6)
    ck=_L(C+pg[:,None]*c0+d[None,:],pv[:,None],0);kp=_L(E+pg[:,None]*e0+e[None,:],pv[:,None],0)
    st=tl.dot(r,tl.trans(kp),tl.dot(q,tl.trans(ck)))
    lg=_W(pos[None,:]<=(kl-qe+tok[:,None]),st*sc,-float("inf"))
    nmx=tl.maximum(mx,tl.max(lg,1));piv=_W(nmx==-float("inf"),0.0,nmx)
    al=tl.exp2(mx-piv);p=tl.exp2(lg-piv[:,None]);z=z*al+tl.sum(p,1);acc=tl.dot(p.to(TB),ck,acc*al[:,None]);mx=nmx
  acc=acc/_W(z>0.0,z,1.0)[:,None]
  if SP>1:
   orow=(t1*SP+part)*16+hd
   _S(O+orow[:,None]*512+d[None,:],acc,qm[:,None]);_S(L+orow,mx+tl.log2(z),qm)
  else:
   acc=_W(((z==0.0)&(kl>0))[:,None],float("nan"),acc)
   _S(O+t2*o0+hd[:,None]*o1+d[None,:],acc,qm[:,None]);_S(L+t1*l0+hd,mx+tl.log2(z),qm)
 if SP>1:gdc_go()

@triton.jit(do_not_specialize=["B"])
def _merge(P,Z,QO,KO,O,L,o0,o1,l0,B,SGL:tl.constexpr,BS:tl.constexpr,SP:tl.constexpr,DC:tl.constexpr):
 tok,db=tl.program_id(0),tl.program_id(1);h,d=_A(0,16),db*DC+_A(0,DC);t64=tok.to(T6);b=t64*SP
 gdc_wait();os_=_A(0,SP)
 la=_L(Z+(b+os_[:,None])*16+h[None,:]);mf=tl.max(la,0);ms=_W(mf==-float("inf"),0.0,mf)
 wa=_W(la==-float("inf"),0.0,tl.exp2(la-ms[None,:]));sw=tl.sum(wa,0)
 if SP<=8:
  oa=_L(P+((b+os_[:,None,None])*16+h[None,:,None])*512+d[None,None,:]).to(TF);acc=tl.sum(wa[:,:,None]*oa,0)
 else:
  acc=tl.zeros((16,DC),TF);ss=_A(0,8)
  for s0 in tl.static_range(0,SP,8):
   si=s0+ss;wb=_L(Z+(b+si[:,None])*16+h[None,:]);wb=_W(wb==-float("inf"),0.0,tl.exp2(wb-ms[None,:]))
   ob=_L(P+((b+si[:,None,None])*16+h[None,:,None])*512+d[None,None,:]).to(TF);acc+=tl.sum(wb[:,:,None]*ob,0)
 out=acc/_W(sw>0.0,sw,1.0)[:,None]
 if tl.min(sw,0)==0.0:
  if SGL:seq=0
  else:rb=_A(0,BS);qb,qn=_L(QO+rb,rb<B,0),_L(QO+rb+1,rb<B,0);seq=tl.sum(_W((tok>=qb)&(tok<qn),rb,0),0)
  if _L(KO+seq)<_L(KO+seq+1):out=_W((sw==0.0)[:,None],float("nan"),out)
 _S(O+t64*o0+h[:,None]*o1+d[None,:],out)
 if db==0:_S(L+t64*l0+h,mf+tl.log2(sw))

def run(q_nope,q_pe,ckv_cache,kpe_cache,qo_indptr,kv_indptr,kv_indices,sm_scale,output,lse):
 qn,qp,ck,kp,qo,ko,ix,o,ls=q_nope,q_pe,ckv_cache,kpe_cache,qo_indptr,kv_indptr,kv_indices,output,lse
 tot=qn.size(0)
 if tot==0:return
 cd,np2,em,BF,F3=triton.cdiv,triton.next_power_of_2,torch.empty,torch.bfloat16,torch.float32
 B,K=qo.numel()-1,ix.numel();sgl=B==1;bs=1 if sgl else max(16,np2(B));sc=float(sm_scale)*_L2E
 st=(*qn.stride()[:2],*qp.stride()[:2],ck.stride(0),kp.stride(0),*o.stride()[:2],ls.stride(0))
 inp=(qn,qp,ck,kp,qo,ko,ix)
 if K<=64:
  if(tot<=32 and K<=32)or(tot<=4 and K<=64):
   bn,lp,nw=(8,False,2)if K<=8 else((16,False,4)if K<=16 else((32,False,8)if K<=32 else(16,True,4)))
   _short_1h[(tot,16)](*inp,o,ls,sc,*st,B,sgl,bs,bn,lp,num_warps=nw);return
  bn=16 if K<=16 else(32 if K<=32 else 64)
  _prefill[(tot,)](*inp,o,ls,sc,*st,B,sgl,bs,16,bn,1,1,num_warps=(8 if bn==64 else 4),num_stages=1);return
 dev=qn.device;gok,sms=_di(dev);b4=cd(tot,4)+(0 if sgl else B-1);b2=cd(tot,2)+(0 if sgl else B-1)
 if tot>=128 and gok and K>0 and ck.stride(-1)==1==kp.stride(-1)and all(t.is_contiguous()for t in(qn,qp,qo,ko,ix,o,ls))and not((qn.data_ptr()|qp.data_ptr()|o.data_ptr())&15):
  gc,ge=_GWS
  if gc is None or gc.device!=dev or gc.size(0)<K:
   gc=em((K,512),device=dev,dtype=BF);ge=em((K,64),device=dev,dtype=BF);_GWS[0],_GWS[1]=gc,ge
  bk=4 if K<=512 else(8 if K<=2048 else(16 if K<=8192 else 32))
  _gather_kv[(cd(K,bk),)](ck,kp,ix,gc,ge,K,st[4],st[5],bk,num_warps=(4 if bk<=16 else 8))
  df,ft=gl.NVMMASharedLayout.get_default_for,GD.from_tensor;l128,l64=df([64,128],GB),df([64,64],GB)
  _gluon_wide[(b4,)](ft(qn.view(-1,512),[64,128],l128),ft(qp.view(-1,64),[64,64],l64),ft(gc[:K],[64,128],l128),ft(ge[:K],[64,64],l64),qo,ko,o,ls,sc,B,sgl,bs,2,num_warps=4);return
 if tot>=32 and K<=256:_prefill[(b2,)](*inp,o,ls,sc,*st,B,sgl,bs,32,64,1,0,num_warps=4,num_stages=2);return
 if tot>128:bm,parts,bn,nst,gr=32,2,64,2,(2,b2)
 else:bm=16;parts,bn,nst=((4,16,2)if tot<=16 else(2,64,2))if K<=256 else(min(32,np2(max(2,cd(4*sms,tot)))),32,3);gr=(parts,tot)
 n=tot*parts;par,sta=_SWS;pdt=BF if parts>4 else F3
 if par is None or par.device!=dev or par.size(0)<n or par.dtype!=pdt:
  par=em((n,16,512),device=dev,dtype=pdt);sta=em((n,16),device=ls.device,dtype=F3);_SWS[0],_SWS[1]=par,sta
 _prefill[gr](*inp,par,sta,sc,*st,B,sgl,bs,bm,bn,parts,0,num_warps=4,num_stages=nst,launch_pdl=True)
 _merge[(tot,8)](par,sta,qo,ko,o,ls,*st[6:],B,sgl,bs,parts,64,num_warps=(8 if parts>16 else 4),launch_pdl=True)
