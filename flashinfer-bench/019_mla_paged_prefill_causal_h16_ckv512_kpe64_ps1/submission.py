# SPDX-License-Identifier: Apache-2.0
# B200 MLA (gen6_v3): Gluon BN=32 ST=4 cross-iter + hidden-CP _gs + evict_first gather + bf16 _s1h + decode bypass + opt _pf.
# Attribution: 019 seeds c18c0fe/c64fc642, repo 011/016 Gluon (Apache-2.0); Triton Gluon tutorials, AKO4X 2D PDL merge (MIT).

import inspect,torch,triton
import triton.language as tl
from triton.language import arange as _A,load as _L,store as _S,where as _W,constexpr as _TC,dot as _TD,exp2 as _TE,sum as _TU,max as _TM
from triton.language.extra.cuda import gdc_launch_dependents as gdc_go,gdc_wait
from triton.experimental import gluon as gn
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import constexpr as _C,where as _GW,arange as _GA,static_range as _SR,SliceLayout as _SL,exp2 as _GE,sum as _GU,max as _GM,load as _GL
from triton.experimental.gluon.language.nvidia import blackwell as bw,hopper as hp
TML,atm,tmc,mma,_gtr=bw.TensorMemoryLayout,bw.allocate_tensor_memory,bw.tcgen05_commit,bw.tcgen05_mma,getattr(bw,"get_tmem_reg_layout",None)
fsh,mb,tc=hp.fence_async_shared,hp.mbarrier,hp.tma.async_copy_global_to_shared
_MW=mb.wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GD
_L2E=1.4426950408889634
_BF,_F3,_I3,_I6=gl.bfloat16,gl.float32,gl.int32,gl.int64
_TB,_TF,_TI=tl.bfloat16,tl.float32,tl.int64
_CS=_C("col_stride" in inspect.signature(TML).parameters)
_LT=_C(_gtr is not None)
_J=triton.jit(do_not_specialize=["B"])
_GWS,_SWS,_DEV=[None,None],[None,None],{}

def _di(d):
 k=d.index;v=_DEV.get(k)
 if v is None:p=torch.cuda.get_device_properties(d);v=(p.major==10 and p.shared_memory_per_block_optin>=225*1024,p.multi_processor_count);_DEV[k]=v
 return v

@gn.jit
def _add(a,b):return a+b
@gn.jit
def _sm(sh:_C,ly:_C):return gl.allocate_shared_memory(_BF,sh,ly)
@gn.jit
def _sm4(sh:_C,ly:_C):return _sm(sh,ly),_sm(sh,ly),_sm(sh,ly),_sm(sh,ly)
@gn.jit
def _mkb(N:_C):
 b=gl.allocate_shared_memory(_I6,[N,1],mb.MBarrierLayout())
 for i in _SR(N):mb.init(b.index(i),count=1)
 return b
@gn.jit
def _rmb(b,N:_C):
 for i in _SR(N):mb.invalidate(b.index(i))
@gn.jit
def _t4(d,r,b,x0,x1,x2,x3):tc(d,[r,0],b,x0);tc(d,[r,128],b,x1);tc(d,[r,256],b,x2);tc(d,[r,384],b,x3)
@gn.jit
def _mb(a,b,c,u:_C):mma(a,b.permute((1,0)),c,use_acc=u)
@gn.jit
def _ma(a,b,c,u):mma(a.permute((1,0)),b,c,use_acc=u)
@gn.jit
def _pv(c0,c1,c2,c3,pb,oa,ps,p):
 pt=pb.permute((1,0));u=p>0;_ma(c0.index(ps),pt,oa.index(0),u);_ma(c1.index(ps),pt,oa.index(1),u);_ma(c2.index(ps),pt,oa.index(2),u);_ma(c3.index(ps),pt,oa.index(3),u)
@gn.jit
def _arr(b,i):
 g=gl.inline_asm_elementwise("bar.sync 7, 128; mov.b32 $0, $1;","=r,r",[i],dtype=_I3,is_pure=False,pack=1);mb.arrive(b,pred=g>=0)
@gn.jit
def _rs(oa,al,aL:_C,OL:_C):
 cr=gl.convert_layout(al,aL)
 for k in _SR(4):oa.index(k).store(oa.index(k).load(OL)*cr[None,:])
@gn.jit
def _sp(pb,p,p_,i):pb.store(p.to(_BF));fsh();_arr(p_,i)

@gn.jit
def _gl(qd,rd,cd,kd,q0,q1,q2,q3,qr,c0,c1,c2,c3,kp,cb,ry,fr,fs,ks,nb,ST:_C):
 if nb>0:
  qb=cb.index(0);mb.expect(qb,4*qd.block_type.nbytes+rd.block_type.nbytes);r0=fs*16;_t4(qd,r0,qb,q0,q1,q2,q3);tc(rd,[r0,0],qb,qr)
  kb:_C=4*cd.block_type.nbytes+kd.block_type.nbytes
  for i in range(nb):
   s=i%ST
   if i>=ST:_MW(fr.index(s),((i//ST)-1)&1)
   b=ry.index(s);mb.expect(b,kb);kr=ks+i*32;_t4(cd,kr,b,c0.index(s),c1.index(s),c2.index(s),c3.index(s));tc(kd,[kr,0],b,kp.index(s))

@gn.jit
def _gm(q0,q1,q2,q3,qr,c0,c1,c2,c3,kp,pb,cb,sr,sd,ry,fr,ss,oa,nb,ST:_C):
 if nb>0:
  qb,p_,ob=cb.index(0),cb.index(1),cb.index(2);_MW(qb,0)
  for i in range(nb):
   s=i%ST;_MW(ry.index(s),(i//ST)&1);sl=i&1
   if i>=2:_MW(sd.index(sl),((i-2)//2)&1)
   d=ss.index(sl);_mb(qr,kp.index(s),d,False);_mb(q0,c0.index(s),d,True);_mb(q1,c1.index(s),d,True);_mb(q2,c2.index(s),d,True);_mb(q3,c3.index(s),d,True);tmc(sr.index(sl))
   if i>0:p=i-1;ps=p%ST;_MW(p_,p&1);_pv(c0,c1,c2,c3,pb,oa,ps,p);tmc(ob);tmc(fr.index(ps))
  p=nb-1;_MW(p_,p&1);_pv(c0,c1,c2,c3,pb,oa,p%ST,p);tmc(ob)

@gn.jit
def _gs(O,L,sc,pb,cb,sr,sd,ss,oa,fs,qe,kl,nb,SL:_C,OL:_C):
 p_,ob=cb.index(1),cb.index(2);s1:_C=_SL(1,SL);aL:_C=_SL(0,OL)
 r=_GA(0,64,layout=s1);c=_GA(0,32,layout=_SL(0,SL))
 tr=fs+r//16;rl=_GW(tr<qe,kl-qe+tr+1,0);fn=gl.maximum(0,kl-qe+fs+1)//32
 m=gl.full((64,),-float("inf"),_F3,s1);z=gl.full((64,),0.0,_F3,s1)
 for i in range(fn):
  sl=i&1;ph=(i>>1)&1;_MW(sr.index(sl),ph);s=ss.index(sl).load(SL);_arr(sd.index(sl),i)
  tm=_GM(s,1)*sc;upd=tm>m
  if i>0 and _GM(upd.to(_I3),0)==0:
   p=_GE(s*sc-m[:,None]);_MW(ob,(i-1)&1);_sp(pb,p,p_,i);z=z+_GU(p,1)
  else:
   nm=_GW(upd,tm+8.0,m);pv=_GW(nm==-float("inf"),0.0,nm);al=_GE(m-pv);p=_GE(s*sc-pv[:,None])
   if i>0:_MW(ob,(i-1)&1);_rs(oa,al,aL,OL)
   _sp(pb,p,p_,i);z=z*al+_GU(p,1);m=nm
 for i in range(fn,nb):
  sl=i&1;ph=(i>>1)&1;_MW(sr.index(sl),ph);s=ss.index(sl).load(SL);_arr(sd.index(sl),i)
  s=_GW(i*32+c[None,:]<rl[:,None],s*sc,-float("inf"))
  tm=_GM(s,1);upd=tm>m;nm=_GW(upd,tm+8.0,m);pv=_GW(nm==-float("inf"),0.0,nm)
  p=_GE(s-pv[:,None]);al=_GE(m-pv)
  if i>0:
   _MW(ob,(i-1)&1)
   if _GM(upd.to(_I3),0)!=0:_rs(oa,al,aL,OL)
  _sp(pb,p,p_,i);z=z*al+_GU(p,1);m=nm
 f6=fs.to(_I6)*16;ro=f6+_GA(0,64,layout=aL);co=_GA(0,128,layout=_SL(1,OL))
 rm=(ro//16)<qe;ef=_GW(kl>0,float("nan"),0.0);op=O+ro[None,:]*512+co[:,None]
 if nb>0:
  _MW(ob,(nb-1)&1);dn=gl.convert_layout(z,aL);iv=1.0/_GW(dn>0.0,dn,1.0);vd=dn>0.0
  for k in _SR(4):gl.store(op+k*128,_GW(vd[None,:],oa.index(k).load(OL)*iv[None,:],ef).to(_BF),rm[None,:])
 else:
  zt=(gl.full((128,64),0.0,_F3,OL)+ef).to(_BF)
  for k in _SR(4):gl.store(op+k*128,zt,rm[None,:])
 ry=f6+r;gl.store(L+ry,m+gl.log2(z),(ry//16)<qe)

@gn.jit
def _gw(qd,rd,cd,kd,QO,KO,O,L,sc,B,S:_C,BS:_C,ST:_C,PL:_C):
 id=gl.program_id(0)
 if S:sq=0;qs,qe=_GL(QO),_GL(QO+1);fs=qs+(gl.num_programs(0)-1-id)*4
 else:
  rq=_GA(0,BS,layout=gl.BlockedLayout([1],[32],[4],[0]))
  if _LT:qb,qn=_GL(QO+rq,rq<B,0),_GL(QO+rq+1,rq<B,0)
  else:qb,qn=gl.inline_asm_elementwise("{.reg .pred p;setp.ne.b32 p,$4,0;mov.b32 $0,0;mov.b32 $1,0;@p ld.global.b32 $0,[$2];@p ld.global.b32 $1,[$3];}","=r,=r,l,l,r",[QO+rq,QO+rq+1,(rq<B).to(_I3)],dtype=(_I3,_I3),is_pure=True,pack=1)
  cn=(qn-qb+3)//4;en=gl.associative_scan(cn,0,_add);ow=(id<en)&(en-cn<=id)
  sq=_GU(_GW(ow,rq,0),0);qs=_GU(_GW(ow,qb,0),0);qe=_GU(_GW(ow,qn,0),0);fs=qs+_GU(_GW(ow,en-1-id,0),0)*4
 if fs<qe:
  ks,ke=_GL(KO+sq),_GL(KO+sq+1);kl=ke-ks;nb=(gl.maximum(0,kl-qe+gl.minimum(fs+4,qe))+31)//32
  ql:_C=qd.layout;cl:_C=cd.layout;rl:_C=rd.layout;el:_C=kd.layout
  q0,q1,q2,q3=_sm4([64,128],ql);qr,pb=_sm([64,64],rl),_sm([64,32],PL)
  c0,c1,c2,c3=_sm4([ST,32,128],cl);kp=_sm([ST,32,64],el)
  cb,sr,sd,ry,fr=_mkb(4),_mkb(2),_mkb(2),_mkb(ST),_mkb(ST)
  if _CS:st:_C=TML([64,32],col_stride=1);ot:_C=TML([128,64],col_stride=1)
  else:st:_C=TML([64,32],unpacked=True);ot:_C=TML([128,64],unpacked=True)
  ss=atm(_F3,[2,64,32],st);oa=atm(_F3,[4,128,64],ot)
  if _LT:sl:_C=_gtr(_F3,(64,32),st,4);ol:_C=_gtr(_F3,(128,64),ot,4)
  else:sl:_C=ss.index(0).get_reg_layout(4);ol:_C=oa.index(0).get_reg_layout(4)
  gl.warp_specialize([
   (_gs,(O,L,sc,pb,cb,sr,sd,ss,oa,fs,qe,kl,nb,sl,ol)),
   (_gl,(qd,rd,cd,kd,q0,q1,q2,q3,qr,c0,c1,c2,c3,kp,cb,ry,fr,fs,ks,nb,ST)),
   (_gm,(q0,q1,q2,q3,qr,c0,c1,c2,c3,kp,pb,cb,sr,sd,ry,fr,ss,oa,nb,ST)),
  ],[1,1],[24,24])
  _rmb(cb,4);_rmb(sr,2);_rmb(sd,2);_rmb(ry,ST);_rmb(fr,ST)

@triton.jit
def _lf(p,m):return _L(p,m,0,eviction_policy="evict_first")

@triton.jit(do_not_specialize=["K"])
def _gk(C,E,I,GC,GE,K,sc,se,BK:_TC):
 k=tl.program_id(0)*BK+_A(0,BK);mk=k<K;pg=_L(I+k,mk,0).to(_TI);d,e=_A(0,512),_A(0,64);k6=k[:,None].to(_TI)
 _S(GC+k6*512+d[None,:],_lf(C+pg[:,None]*sc+d[None,:],mk[:,None]),mk[:,None])
 _S(GE+k6*64+e[None,:],_lf(E+pg[:,None]*se+e[None,:],mk[:,None]),mk[:,None])

@triton.jit
def _s1(C,E,PG,k0,ps,lm,c0,e0,d,e,q,r,sc):
 pv=ps<lm;pg=_L(PG+k0+ps,pv,0).to(_TI);ck=_lf(C+pg[:,None]*c0+d[None,:],pv[:,None]);kp=_lf(E+pg[:,None]*e0+e[None,:],pv[:,None])
 return ck,_W(pv,(_TU(ck.to(_TF)*q[None,:],1)+_TU(kp.to(_TF)*r[None,:],1))*sc,-float("inf"))

@_J
def _s1h(Q,R,C,E,QO,KO,PG,O,L,sc,a0,a1,b0,b1,c0,e0,o0,o1,l0,B,S:_TC,BS:_TC,BN:_TC,LP:_TC):
 tk,h=tl.program_id(0),tl.program_id(1)
 if S:sq,qe=0,_L(QO+1)
 else:rb=_A(0,BS);qb,qn=_L(QO+rb,rb<B,0),_L(QO+rb+1,rb<B,0);ow=(tk>=qb)&(tk<qn);sq=_TU(_W(ow,rb,0),0);qe=_TU(_W(ow,qn,0),0)
 k0,k1=_L(KO+sq),_L(KO+sq+1);kl=k1-k0;lm=tl.maximum(0,kl-qe+tk+1);n,d,e=_A(0,BN),_A(0,512),_A(0,64);t6=tk.to(_TI)
 q=_L(Q+t6*a0+h*a1+d).to(_TF);r=_L(R+t6*b0+h*b1+e).to(_TF)
 if not LP:
  ck,lg=_s1(C,E,PG,k0,n,lm,c0,e0,d,e,q,r,sc);mx=_TM(lg,0);p=_TE(lg-_W(mx==-float("inf"),0.0,mx));z=_TU(p,0);ac=_TU(ck.to(_TF)*p[:,None],0)
 else:
  mx=tl.full((), -float("inf"),_TF);z=tl.full((),0.0,_TF);ac=tl.zeros((512,),_TF)
  for st in range(0,lm,BN):
   ck,lg=_s1(C,E,PG,k0,st+n,lm,c0,e0,d,e,q,r,sc);nm=tl.maximum(mx,_TM(lg,0));pi=_W(nm==-float("inf"),0.0,nm)
   al=_TE(mx-pi);p=_TE(lg-pi);z=z*al+_TU(p,0);ac=ac*al+_TU(ck.to(_TF)*p[:,None],0);mx=nm
 _S(O+t6*o0+h*o1+d,_W((z==0.0)&(kl>0),float("nan"),ac/_W(z>0.0,z,1.0)));_S(L+t6*l0+h,mx+tl.log2(z))

@_J
def _pf(Q,R,C,E,QO,KO,PG,O,L,sc,a0,a1,b0,b1,c0,e0,o0,o1,l0,B,S:_TC,BS:_TC,BM:_TC,BN:_TC,SP:_TC=1,DR:_TC=0):
 BT:_TC=BM//16
 pt,t0=(tl.program_id(0),tl.program_id(1))if SP>1 else(0,tl.program_id(0))
 if S:sq,qs,qe=0,_L(QO),_L(QO+1);fs=qs+(qe-1-t0 if BT==1 else(tl.num_programs(1 if SP>1 else 0)-1-t0)*BT)
 else:
  rb=_A(0,BS);qb,qn=_L(QO+rb,rb<B,0),_L(QO+rb+1,rb<B,0)
  if BT==1:ow=(t0>=qb)&(t0<qn);rf=qn-1-t0
  else:cn=tl.cdiv(qn-qb,BT);af=tl.cumsum(cn,0);ow=(t0<af)&(t0>=af-cn);rf=(af-1-t0)*BT
  sq,qs,qe=_TU(_W(ow,rb,0),0),_TU(_W(ow,qb,0),0),_TU(_W(ow,qn,0),0);fs=qs+_TU(_W(ow,rf,0),0)
 if fs<qe:
  k0,k1=_L(KO+sq),_L(KO+sq+1);kl=k1-k0;m,n,d,e=_A(0,BM),_A(0,BN),_A(0,512),_A(0,64)
  tk,hd=fs+m//16,m%16;qm=tk<qe;t1=tk.to(_TI);t2=t1[:,None]
  q=_L(Q+t2*a0+hd[:,None]*a1+d[None,:],qm[:,None],0);r=_L(R+t2*b0+hd[:,None]*b1+e[None,:],qm[:,None],0);lm=tl.maximum(0,kl-qe+tl.minimum(fs+BT,qe))
  if DR:
   pv=n<lm;pg=_L(PG+k0+n,pv,0).to(_TI);ck=_lf(C+pg[:,None]*c0+d[None,:],pv[:,None]);kp=_lf(E+pg[:,None]*e0+e[None,:],pv[:,None])
   lg=_W(pv[None,:],_TD(r,tl.trans(kp),_TD(q,tl.trans(ck)))*sc,-float("inf"));mx=_TM(lg,1);p=_TE(lg-_W(mx==-float("inf"),0.0,mx)[:,None]);z=_TU(p,1);ac=_TD(p.to(_TB),ck)
  else:
   mx=tl.full((BM,),-float("inf"),_TF);z=tl.full((BM,),0.0,_TF);ac=tl.full((BM,512),0.0,_TF);lp=tl.cdiv(lm,BN);tlim=kl-qe+tk
   if SP>1:w=tl.cdiv(lp,SP);bg=tl.minimum(pt*w,lp);fn=tl.minimum(bg+w,lp)
   else:bg,fn=0,lp
   for t in range(bg,fn):
    ps=t*BN+n;pv=ps<lm;pg=_L(PG+k0+ps,pv,0).to(_TI);ck=_lf(C+pg[:,None]*c0+d[None,:],pv[:,None]);kp=_lf(E+pg[:,None]*e0+e[None,:],pv[:,None])
    lg=_W(ps[None,:]<=tlim[:,None],_TD(r,tl.trans(kp),_TD(q,tl.trans(ck)))*sc,-float("inf"));nm=tl.maximum(mx,_TM(lg,1));pi=_W(nm==-float("inf"),0.0,nm)
    al=_TE(mx-pi);p=_TE(lg-pi[:,None]);z=z*al+_TU(p,1)
    ac=_TD(p.to(_TB),ck)if t==bg else _TD(p.to(_TB),ck,ac*al[:,None]);mx=nm
  ac=ac/_W(z>0.0,z,1.0)[:,None]
  if SP>1:rw=(t1*SP+pt)*16+hd;_S(O+rw[:,None]*512+d[None,:],ac,qm[:,None]);_S(L+rw,mx+tl.log2(z),qm)
  else:ac=_W(((z==0.0)&(kl>0))[:,None],float("nan"),ac);_S(O+t2*o0+hd[:,None]*o1+d[None,:],ac,qm[:,None]);_S(L+t1*l0+hd,mx+tl.log2(z),qm)
 if SP>1:gdc_go()

@_J
def _mg(P,Z,QO,KO,O,L,o0,o1,l0,B,S:_TC,BS:_TC,SP:_TC,DC:_TC):
 tk,db=tl.program_id(0),tl.program_id(1);h,d=_A(0,16),db*DC+_A(0,DC);t6=tk.to(_TI);b=t6*SP
 gdc_wait();os=_A(0,SP)
 la=_L(Z+(b+os[:,None])*16+h[None,:]);mf=_TM(la,0);ms=_W(mf==-float("inf"),0.0,mf);wa=_W(la==-float("inf"),0.0,_TE(la-ms[None,:]));sw=_TU(wa,0)
 if SP<=8:oa=_L(P+((b+os[:,None,None])*16+h[None,:,None])*512+d[None,None,:]).to(_TF);ac=_TU(wa[:,:,None]*oa,0)
 else:
  ac=tl.zeros((16,DC),_TF);ss=_A(0,8)
  for s0 in tl.static_range(0,SP,8):
   si=s0+ss;wb=_L(Z+(b+si[:,None])*16+h[None,:]);wb=_W(wb==-float("inf"),0.0,_TE(wb-ms[None,:]))
   ac+=_TU(wb[:,:,None]*_L(P+((b+si[:,None,None])*16+h[None,:,None])*512+d[None,None,:]).to(_TF),0)
 ou=ac/_W(sw>0.0,sw,1.0)[:,None]
 if tl.min(sw,0)==0.0:
  if S:sq=0
  else:rb=_A(0,BS);qb,qn=_L(QO+rb,rb<B,0),_L(QO+rb+1,rb<B,0);sq=_TU(_W((tk>=qb)&(tk<qn),rb,0),0)
  if _L(KO+sq)<_L(KO+sq+1):ou=_W((sw==0.0)[:,None],float("nan"),ou)
 _S(O+t6*o0+h[:,None]*o1+d[None,:],ou)
 if db==0:_S(L+t6*l0+h,mf+tl.log2(sw))

def run(q_nope,q_pe,ckv_cache,kpe_cache,qo_indptr,kv_indptr,kv_indices,sm_scale,output,lse):
 qn,qp,ck,kp,qo,ko,ix,o,ls=q_nope,q_pe,ckv_cache,kpe_cache,qo_indptr,kv_indptr,kv_indices,output,lse
 tot=qn.size(0)
 if tot==0:return
 cd,np2,em,bf,f3=triton.cdiv,triton.next_power_of_2,torch.empty,torch.bfloat16,torch.float32
 B,K=qo.numel()-1,ix.numel();sgl=B==1;bs=1 if sgl else max(16,np2(B));sc=float(sm_scale)*_L2E
 st=(*qn.stride()[:2],*qp.stride()[:2],ck.stride(0),kp.stride(0),*o.stride()[:2],ls.stride(0))
 inp=(qn,qp,ck,kp,qo,ko,ix);ca=(*inp,o,ls,sc,*st,B,sgl,bs)
 def pf(g,bm,bn,dr,nw,ns):_pf[g](*ca,bm,bn,1,dr,num_warps=nw,num_stages=ns)
 if K<=64:
  if tot<=16 and K<=16:_s1h[(tot,16)](*ca,(8 if K<=8 else 16),False,num_warps=2);return
  if tot<=4:_s1h[(tot,16)](*ca,16,True,num_warps=4,num_stages=2);return
  if K<=32:pf((tot,),16,(16 if K<=16 else 32),1,4,1);return
  pf((tot,),16,32,0,4,2);return
 dev=qn.device;gok,sms=_di(dev);b4=cd(tot,4)+(0 if sgl else B-1)
 if tot>=120 and sc>0.0 and gok and K>0 and ck.stride(-1)==1==kp.stride(-1)and all(t.is_contiguous()for t in(qn,qp,qo,ko,ix,o,ls))and not((qn.data_ptr()|qp.data_ptr()|o.data_ptr())&15):
  gc,ge=_GWS
  if gc is None or gc.device!=dev or gc.size(0)<K:gc=em((K,512),device=dev,dtype=bf);ge=em((K,64),device=dev,dtype=bf);_GWS[0],_GWS[1]=gc,ge
  bk=2 if K<=512 else(8 if K<=2048 else(16 if K<=8192 else 32))
  _gk[(cd(K,bk),)](ck,kp,ix,gc,ge,K,st[4],st[5],bk,num_warps=(2 if bk==2 else(4 if bk<=16 else 8)))
  df,ft=gl.NVMMASharedLayout.get_default_for,GD.from_tensor
  a,b,c,d,p=df([64,128],_BF),df([64,64],_BF),df([32,128],_BF),df([32,64],_BF),df([64,32],_BF)
  _gw[(b4,)](ft(qn.view(-1,512),[64,128],a),ft(qp.view(-1,64),[64,64],b),ft(gc[:K],[32,128],c),ft(ge[:K],[32,64],d),qo,ko,o,ls,sc,B,sgl,bs,4,p,num_warps=4);return
 if tot>=512:pf((cd(tot,2)+(0 if sgl else B-1),),32,64,0,4,2);return
 if 32<=tot<120 and K<=256:pf((tot,),16,32,0,4,3);return
 if tot<=8 and K<=256:_s1h[(tot,16)](*ca,16,True,num_warps=4,num_stages=2);return
 if tot>128:bm,p,bn,ns,gr=32,2,64,2,(2,cd(tot,2)+(0 if sgl else B-1))
 else:bm=16;p,bn,ns=((4,16,2)if tot<=16 else(2,64,2))if K<=256 else(min(32,np2(max(2,cd(4*sms,tot)))),32,3);gr=(p,tot)
 n=tot*p;par,sta=_SWS;pdt=bf if p>4 else f3
 if par is None or par.device!=dev or par.size(0)<n or par.dtype!=pdt:par=em((n,16,512),device=dev,dtype=pdt);sta=em((n,16),device=ls.device,dtype=f3);_SWS[0],_SWS[1]=par,sta
 _pf[gr](*inp,par,sta,sc,*st,B,sgl,bs,bm,bn,p,0,num_warps=4,num_stages=ns,launch_pdl=True)
 _mg[(tot,8)](par,sta,qo,ko,o,ls,*st[6:],B,sgl,bs,p,64,num_warps=(8 if p>16 else 4),launch_pdl=True)
