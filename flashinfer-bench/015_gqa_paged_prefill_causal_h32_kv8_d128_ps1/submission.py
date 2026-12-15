# SPDX-License-Identifier: Apache-2.0
import ctypes as C,shutil,subprocess,tempfile,torch
from functools import lru_cache
from pathlib import Path
_CUDA=r"""
#include "cuda_runtime.h"
#define DF __device__ __forceinline__
#define U _Pragma("unroll")
#define AV asm volatile
#define F(i,n) U for(Z i=0;i<n;++i)
#define SHX(v,k) __shfl_xor_sync(~0u,v,k)
#define MX fmaxf
#define B1(n,o) DF W n(W a,W b){W p;asm(o " %0,%1,%2;":"=l"(p):"l"(a),"l"(b));return p;}
#define F1(n,o) DF R n(R x){R y;asm(o " %0,%1;":"=f"(y):"f"(x));return y;}
#define LM(n,t) DF void n(I&a,I&b,I&c,I&d,I p){AV("ldmatrix.sync.aligned.m8n8.x4" t ".shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"r"(p));}
#define KG static __global__ __launch_bounds__(128,4) void
#define GC const __grid_constant__ Ctx
#define CX const Ctx&x
#define SH __shared__
#define A1 alignas(128)
#define S0 __syncthreads();
#define SW __syncwarp();
#define BX blockIdx.x
#define TX threadIdx.x
#define LD __ldg
#define G8 "{%0,%1,%2,%3,%4,%5,%6,%7}"
#define S8 "{%1,%2,%3,%4,%5,%6,%7,%8}"
#define W8(v) "=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3]),"=r"(v.x[4]),"=r"(v.x[5]),"=r"(v.x[6]),"=r"(v.x[7])
#define R8(v) "r"(v.x[0]),"r"(v.x[1]),"r"(v.x[2]),"r"(v.x[3]),"r"(v.x[4]),"r"(v.x[5]),"r"(v.x[6]),"r"(v.x[7])
using Z=int;using H=unsigned short;using I=unsigned;using W=unsigned long long;using L=long long;using R=float;using CP=const void*;using Q4=uint4;
struct alignas(16) V8{I x[8];};
struct RSm{Z qs[64],qe[64],ks[64],kl[64],as[64];};
union Sm{A1 I z[4096];struct{A1 Q4 q[256];A1 Q4 kv[1024];}qkv;A1 R o[8192];struct{V8 v[4][4][8];R s[4][4];}sh;};
struct Ctx{const H*q,*k,*v;const Z*qo,*ko,*ki;H*o;R*l;R s;Z tq,nr,a;L qs,os,ls,kp,kh,vp,vh;};
DF W pr(I a,I b){W p;asm("mov.b64 %0,{%1,%2};":"=l"(p):"r"(a),"r"(b));return p;}
DF W wd(I v){return pr(v<<16,v&0xffff0000u);}
DF W sp2(R f){I b=__float_as_uint(f);return pr(b,b);}
B1(a2,"add.rn.f32x2")B1(m2,"mul.rn.f32x2")
DF W fm2(W a,W b,W c){W p;asm("fma.rn.f32x2 %0,%1,%2,%3;":"=l"(p):"l"(a),"l"(b),"l"(c));return p;}
DF I pk2(R a,R b){I v;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(v):"f"(b),"f"(a));return v;}
DF I pk(W p){R a,b;asm("mov.b64 {%0,%1},%2;":"=f"(a),"=f"(b):"l"(p));return pk2(a,b);}
DF R hs(W p){R a,b;asm("mov.b64 {%0,%1},%2;":"=f"(a),"=f"(b):"l"(p));return a+b;}
F1(ex2,"ex2.approx.ftz.f32")F1(lg2,"lg2.approx.ftz.f32")F1(rcp,"rcp.rn.f32")
DF R ni(){return __uint_as_float(0xff800000u);}
DF I smp(CP p){return(I)__cvta_generic_to_shared(p);}
DF Z swz(Z r,Z c){return c^(r&7);}
DF R rmx4(R v){v=MX(v,SHX(v,1));return MX(v,SHX(v,2));}
DF R rsm4(R v){v+=SHX(v,1);return v+SHX(v,2);}
DF V8 ld8(const H*p,Z a){V8 v;if(a)AV("ld.global.nc.v8.b32 " G8 ",[%8];":W8(v):"l"(p));else{const I*q=(const I*)p;F(i,8)v.x[i]=LD(q+i);}return v;}
DF void st8(H*p,const V8&v,Z a){if(a)AV("st.global.L1::evict_first.v8.b32 [%0]," S8 ";"::"l"(p),R8(v):"memory");else{I*q=(I*)p;F(i,8)q[i]=v.x[i];}}
DF void stz8(H*p,Z a){I z=0;if(a)AV("st.global.L1::evict_first.v8.b32 [%0],{%1,%1,%1,%1,%1,%1,%1,%1};"::"l"(p),"r"(z):"memory");else{I*q=(I*)p;F(i,8)q[i]=0;}}
LM(ldm4,"")LM(ldm4t,".trans")
DF void mma(R(&d)[4],I a0,I a1,I a2,I a3,I b0,I b1){AV("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
DF void sto(CX,Z q,Z h,Z c,Z d0,const W(&oa)[8],R m,R l){W iv=sp2(rcp(l));V8 ov;F(i,8)ov.x[i]=pk(m2(oa[i],iv));st8(x.o+(L)q*x.os+h*128+d0,ov,x.a);if(!c)x.l[(L)q*x.ls+h]=m+lg2(l);}
DF R dt(const V8&q,const V8&k){W x0=0,x1=0;U for(Z i=0;i<8;i+=2){x0=fm2(wd(q.x[i]),wd(k.x[i]),x0);x1=fm2(wd(q.x[i+1]),wd(k.x[i+1]),x1);}R d=hs(a2(x0,x1));d+=SHX(d,4);return rsm4(d);}
DF void up1(const V8&qv,const V8&kv,const V8&vv,R sc,W(&oa)[8],R&m,R&l){R s=dt(qv,kv)*sc,mn=MX(m,s),al=l>0?ex2(m-mn):0.f,pv=ex2(s-mn);l=l*al+pv;m=mn;W c0=sp2(al),c1=sp2(pv);F(i,8)oa[i]=fm2(c1,wd(vv.x[i]),m2(oa[i],c0));}
DF Z fr(const Z*qo,Z nr,Z q){Z l=0,h=nr;while(l+1<h){Z m=(l+h)>>1;if(qo[m]<=q)l=m;else h=m;}return l;}
DF void lr(CX,Z t,RSm&rs){if(x.nr<=64&&t<x.nr){Z qs=x.qo[t],qe=x.qo[t+1],ks=x.ko[t],kl=x.ko[t+1]-ks,a=kl<qe-qs?kl:qe-qs;rs.qs[t]=qs;rs.qe[t]=qe;rs.ks[t]=ks;rs.kl[t]=kl;rs.as[t]=qe-(a>0?a:0);}}
DF Z gas(CX,const RSm&rs,Z r){if(x.nr>1&&x.nr<=64)return rs.as[r];Z qs=LD(x.qo+r),qe=LD(x.qo+r+1),kl=LD(x.ko+r+1)-LD(x.ko+r),a=kl<qe-qs?kl:qe-qs;return qe-(a>0?a:0);}
DF Z mp(CX,const RSm&rs,Z t,Z md,Z&oq,Z&oqe,Z&oks,Z&ov0,Z&okl,Z&osl){
Z acc=0,sl=0;
for(Z r=0;r<x.nr;++r){
Z qs,qe,ks,kl,as;
if(x.nr>1&&x.nr<=64){qs=rs.qs[r];qe=rs.qe[r];ks=rs.ks[r];kl=rs.kl[r];as=rs.as[r];}
else{qs=LD(x.qo+r);qe=LD(x.qo+r+1);ks=LD(x.ko+r);kl=LD(x.ko+r+1)-ks;Z a=kl<qe-qs?kl:qe-qs;as=qe-(a>0?a:0);}
Z act=qe-as;if(act<=0)continue;Z el=(kl>=256&&act<=64);
if(((md==1||md==4)&&!el)||(md==2&&el))continue;
Z cnt=(md>=3)?act:((act+3)>>2);
if(t<acc+cnt){Z lc=t-acc;oq=(md>=3)?(as+lc):(as+(lc<<2));oqe=qe;oks=ks;okl=kl;ov0=(kl-(qe-qs))+(oq-qs)+1;osl=sl+(md>=3?lc:(lc<<2));return 1;}
acc+=cnt;if(md==1)sl+=act;
}return 0;
}
DF void tz(CX,I*sz0,const RSm&rs,Z ti,Z eid,Z ec){
Q4 z4{},*sz=(Q4*)sz0;F(i,8)sz[ti+i*128]=z4;
S0 if(!ti)AV("fence.proxy.async.shared::cta;":::"memory");
Z nb=(x.tq+15)>>4,s1=(x.nr==1),sqe=s1?LD(x.qo+1):0,sas=s1?gas(x,rs,0):0;
I sma=smp(sz0),nv=0xff800000u;R nf=ni();const Z*qb=(x.nr>1&&x.nr<=64)?rs.qs:x.qo;
for(Z b=eid;b<nb;b+=ec){
Z q0=b<<4,q1=q0+15,r0=s1?0:fr(qb,x.nr,q0),qe0=s1?sqe:((x.nr<=64)?rs.qe[r0]:x.qo[r0+1]),as0=s1?sas:gas(x,rs,r0);
if(q1<x.tq&&q1<qe0&&q1<as0&&x.a&&x.os==4096){
if(!ti){W db=(W)(x.o+(L)q0*4096);F(i,8){W d=db+(W)i*16384ull;AV("cp.async.bulk.global.shared::cta.bulk_group [%0],[%1],16384;"::"l"(d),"r"(sma):"memory");}AV("cp.async.bulk.commit_group;":::"memory");}
if(x.ls==32){R*ld=x.l+(L)q0*32+(ti<<2);AV("st.global.L1::evict_first.v4.u32 [%0],{%1,%1,%1,%1};"::"l"(ld),"r"(nv):"memory");}
else if(ti<32){F(dr,16)x.l[(L)(q0+dr)*x.ls+ti]=nf;}
}else{
Z r=r0,qe=qe0,as=as0;
for(Z dr=0;dr<16;++dr){
Z q=q0+dr;if(q>=x.tq)break;
if(q>=qe){while(r+1<x.nr&&q>=qb[r+1])++r;qe=(x.nr<=64)?rs.qe[r]:x.qo[r+1];as=gas(x,rs,r);}
if(q<as){H*rp=x.o+(L)q*x.os+(ti<<5);stz8(rp,x.a);stz8(rp+16,x.a);if(ti<32)x.l[(L)q*x.ls+ti]=nf;}
}
}
}
if(!ti)AV("cp.async.bulk.wait_group.read 0;":::"memory");
}
DF void sw(Q4*d,Z r,Z cs,const V8&v){const Q4*u=(const Q4*)v.x;d[r*16+swz(r,cs*2)]=u[0];d[r*16+swz(r,cs*2+1)]=u[1];}
DF void lk(Q4*wk,const H*bs,L ps,L hs,Z kh,Z pl,Z ln,Z a){U for(Z j=0;j<16;j+=4){Z r=j+(ln>>3),cs=ln&7,pg=__shfl_sync(~0u,pl,r);V8 v{};if(pg>=0)v=ld8(bs+(L)pg*ps+(L)kh*hs+(cs<<4),a);sw(wk,r,cs,v);}}
DF void sr(R&m,R&l,R&cr,R&a,R&b,R&c,R&d,Z kb,Z t,Z lim,R sc,R nf){a*=sc;b*=sc;c*=sc;d*=sc;Z c0=kb+(t<<1);if(c0>=lim)a=nf;if(c0+1>=lim)b=nf;if(c0+8>=lim)c=nf;if(c0+9>=lim)d=nf;R mt=rmx4(MX(MX(a,b),MX(c,d))),mn=MX(m,mt),ms=(mn>nf)?mn:0.f;cr=(m>nf)?ex2(m-ms):0.f;a=ex2(a-ms);b=ex2(b-ms);c=ex2(c-ms);d=ex2(d-ms);l=l*cr+rsm4((a+b)+(c+d));m=mn;}
DF void hm(CX,Q4*sq,Q4*skv,R*so,R*ml,Z qb,Z qe,Z ks,Z v0,Z klo,Z khi,Z kh,Z ip,R*pt,Z sb,Z si){
Z ti=TX,w=ti>>5,ln=ti&31,g=ln>>2,t=ln&3,mr=qe-1-qb;if(mr>3)mr=3;
Z km=v0+mr;if(km>khi)km=khi;R nf=ni();
if(klo>=km){if(ip){Z m=ti>>3,c=ti&7,dr=m>>2;if(!c&&qb+dr<qe){L b=(((L)(sb+dr)*16+si)*32+(kh*4+(m&3)))*130;pt[b+128]=nf;pt[b+129]=0;}}return;}
{Z m=ti>>3,cs=ti&7,qr=qb+(m>>2);V8 qv{};if(qr<qe)qv=ld8(x.q+(L)qr*x.qs+(kh*4+(m&3))*128+(cs<<4),x.a);sw(sq,m,cs,qv);}
S0 Q4*wk=skv+w*256;R oa[16][4]={},m0=nf,m1=nf,l0=0,l1=0;
Z lo=v0+(g>>2);if(lo>km)lo=km;Z hi=v0+(g>>2)+2;if(hi>km)hi=km;
Z qr=ln&15,qc=ln>>4,kr=((ln>>4)<<3)+(ln&7),kc=(ln>>3)&1,vr=ln&15,vc=ln>>4;
for(Z kb=klo+(w<<4);kb<km;kb+=64){
Z pl=(ln<16&&kb+ln<km)?x.ki[ks+kb+ln]:-1;
lk(wk,x.k,x.kp,x.kh,kh,pl,ln,x.a);SW R s0[4]={},s1[4]={};
F(k,8){I q0,q1,q2,q3,b0,b1,b2,b3;ldm4(q0,q1,q2,q3,smp(sq+qr*16+swz(qr,k*2+qc)));ldm4(b0,b1,b2,b3,smp(wk+kr*16+swz(kr,k*2+kc)));mma(s0,q0,q1,q2,q3,b0,b1);mma(s1,q0,q1,q2,q3,b2,b3);}
SW lk(wk,x.v,x.vp,x.vh,kh,pl,ln,x.a);
R cr0,cr1;sr(m0,l0,cr0,s0[0],s0[1],s1[0],s1[1],kb,t,lo,x.s,nf);sr(m1,l1,cr1,s0[2],s0[3],s1[2],s1[3],kb,t,hi,x.s,nf);
F(d,16){oa[d][0]*=cr0;oa[d][1]*=cr0;oa[d][2]*=cr1;oa[d][3]*=cr1;}
I p0=pk2(s0[0],s0[1]),p1=pk2(s0[2],s0[3]),p2=pk2(s1[0],s1[1]),p3=pk2(s1[2],s1[3]);SW
U for(Z d=0;d<16;d+=2){I v0,v1,v2,v3;ldm4t(v0,v1,v2,v3,smp(wk+vr*16+swz(vr,d+vc)));mma(oa[d],p0,p1,p2,p3,v0,v1);mma(oa[d+1],p0,p1,p2,p3,v2,v3);}
SW
}
S0 R*wo=so+w*2048;
F(d,16){Z dc=(d<<3)+(t<<1);wo[g*128+dc]=oa[d][0];wo[g*128+dc+1]=oa[d][1];wo[(g+8)*128+dc]=oa[d][2];wo[(g+8)*128+dc+1]=oa[d][3];}
if(!t){ml[w*32+g]=m0;ml[w*32+g+8]=m1;ml[128+w*32+g]=l0;ml[128+w*32+g+8]=l1;}
S0 Z m=ti>>3,c=ti&7,dr=m>>2,qr2=qb+dr;if(qr2>=qe)return;
R ms[4],ls[4],mm=nf;F(s,4){ms[s]=ml[s*32+m];ls[s]=ml[128+s*32+m];if(ls[s]>0)mm=MX(mm,ms[s]);}
R lt=0;W ot[8]={};Z d0=c<<4,h=kh*4+(m&3);
F(s,4)if(ls[s]>0){R cr=ex2(ms[s]-mm);lt+=ls[s]*cr;W c2=sp2(cr);const W*p0=(const W*)(so+s*2048+m*128+d0);F(i,8)ot[i]=fm2(c2,p0[i],ot[i]);}
if(ip){L b=(((L)(sb+dr)*16+si)*32+h)*130;W*ds=(W*)(pt+b+d0);F(i,8)ds[i]=ot[i];if(!c){pt[b+128]=mm;pt[b+129]=lt;}}
else sto(x,qr2,h,c,d0,ot,mm,lt);
}
static __global__ __launch_bounds__(256,2) void wk(GC x){
Z qi=BX>>3,kh=BX&7,ti=TX,w=ti>>5,ln=ti&31,qh=ln>>3,c=ln&7,h=(kh<<2)+qh,d0=c<<4;
if(qi>=x.tq)return;
Z r=(x.nr==1)?0:fr(x.qo,x.nr,qi),qe=LD(x.qo+r+1),ks=LD(x.ko+r),kl=LD(x.ko+r+1)-ks,vis=(qi-qe+1)+kl;
if(kl<=0||vis<=0){if(!w){stz8(x.o+(L)qi*x.os+h*128+d0,x.a);if(!c)x.l[(L)qi*x.ls+h]=ni();}return;}
V8 qv=ld8(x.q+(L)qi*x.qs+h*128+d0,x.a);W oa[8]={};R mw=ni(),lw=0;
L kb=(L)kh*x.kh+d0,vb=(L)kh*x.vh+d0;
if(w<vis){
L pg=LD(x.ki+ks+w);V8 k0=ld8(x.k+pg*x.kp+kb,x.a),v0=ld8(x.v+pg*x.vp+vb,x.a);
for(Z kn=w+8;kn<vis;kn+=8){L pn=LD(x.ki+ks+kn);V8 k1=ld8(x.k+pn*x.kp+kb,x.a),v1=ld8(x.v+pn*x.vp+vb,x.a);up1(qv,k0,v0,x.s,oa,mw,lw);k0=k1;v0=v1;}
up1(qv,k0,v0,x.s,oa,mw,lw);
}
SH W so[8][4][64];SH R sm[8][4],sl[8][4];
F(i,8)so[w][qh][(c<<3)+i]=oa[i];if(!c){sm[w][qh]=mw;sl[w][qh]=lw;}S0
if(!w){
R mm=ni();F(j,8)if(sl[j][qh]>0)mm=MX(mm,sm[j][qh]);
R lt=0;W ot[8]={};F(j,8)if(sl[j][qh]>0){R cr=ex2(sm[j][qh]-mm);lt+=sl[j][qh]*cr;W c2=sp2(cr);F(i,8)ot[i]=fm2(c2,so[j][qh][(c<<3)+i],ot[i]);}
sto(x,qi,h,c,d0,ot,mm,lt);
}
}
KG sk(GC x,Z ac,Z ec){
SH Sm sm;SH RSm rs;Z ti=TX;if(x.nr>1)lr(x,ti,rs);
if(BX>=ac){tz(x,sm.z,rs,ti,BX-ac,ec);return;}
if(x.nr>1)S0 Z q,qe,ks,vis,kl,sl,kh=BX&7;
if(!mp(x,rs,BX>>3,3,q,qe,ks,vis,kl,sl))return;
Z w=ti>>5,ln=ti&31,qh=ln>>3,c=ln&7,h=(kh<<2)+qh,d0=c<<4;
if(w<vis){
L pg=x.ki[ks+w];V8 qv=ld8(x.q+(L)q*x.qs+h*128+d0,x.a),kv=ld8(x.k+pg*x.kp+(L)kh*x.kh+d0,x.a),vv=ld8(x.v+pg*x.vp+(L)kh*x.vh+d0,x.a);
R d=dt(qv,kv)*x.s;
if(vis==1){if(!c)x.l[(L)q*x.ls+h]=d;st8(x.o+(L)q*x.os+h*128+d0,vv,x.a);return;}
sm.sh.v[w][qh][c]=vv;if(!c)sm.sh.s[w][qh]=d;
}
if(vis==1)return;S0 if(w)return;
R sc[4],mm=ni();F(k,4)if(k<vis){sc[k]=sm.sh.s[k][qh];mm=MX(mm,sc[k]);}
R lt=0;W ot[8]={};F(k,4)if(k<vis){R p=ex2(sc[k]-mm);lt+=p;W p2=sp2(p);V8 vv=sm.sh.v[k][qh][c];F(i,8)ot[i]=fm2(p2,wd(vv.x[i]),ot[i]);}
sto(x,q,h,c,d0,ot,mm,lt);
}
KG pk_(GC x,R*pt){
SH Sm sm;SH R ml[256];SH RSm rs;if(x.nr>1){lr(x,TX,rs);S0}
Z qb,qe,ks,v0,kl,sl,sp=(BX>>3)&15;
if(mp(x,rs,BX>>7,1,qb,qe,ks,v0,kl,sl)){Z ch=(kl+15)>>4,k0=sp*ch,k1=k0+ch;if(k1>kl)k1=kl;hm(x,sm.qkv.q,sm.qkv.kv,sm.o,ml,qb,qe,ks,v0,k0,k1,BX&7,1,pt,sl,sp);}
AV("griddepcontrol.launch_dependents;");
}
KG mk(GC x,const R*pt,Z rc,Z ec,Z md){
SH Sm sm;SH R ml[256];SH RSm rs;Z ti=TX;if(x.nr>1)lr(x,ti,rs);
if(BX<rc){if(x.nr>1)S0 Z qb,qe,ks,v0,kl,sl;if(mp(x,rs,BX>>3,md,qb,qe,ks,v0,kl,sl))hm(x,sm.qkv.q,sm.qkv.kv,sm.o,ml,qb,qe,ks,v0,0,kl,BX&7,0,0,0,0);return;}
if(BX<rc+ec){tz(x,sm.z,rs,ti,BX-rc,ec);return;}
if(x.nr>1)S0 Z mid=BX-rc-ec,sl=mid>>1,hf=mid&1,q,qe,ks,v0,kl,sl2;
if(!mp(x,rs,sl,4,q,qe,ks,v0,kl,sl2))return;
AV("griddepcontrol.wait;":::"memory");
Z h=(hf<<4)+(ti>>3),c=ti&7,d0=c<<4;R ms[16],ls[16],mm=ni();
F(s,16){L b=(((L)sl*16+s)*32+h)*130;ms[s]=pt[b+128];ls[s]=pt[b+129];if(ls[s]>0)mm=MX(mm,ms[s]);}
R lt=0;W ot[8]={};F(s,16)if(ls[s]>0){R cr=ex2(ms[s]-mm);lt+=ls[s]*cr;W c2=sp2(cr);const W*p0=(const W*)(pt+(((L)sl*16+s)*32+h)*130+d0);F(i,8)ot[i]=fm2(c2,p0[i],ot[i]);}
sto(x,q,h,c,d0,ot,mm,lt);
}
extern "C" int lg(CP q,CP k,CP v,CP qo,CP ko,CP ki,void*pt,void*op,void*lp,R sc,Z tq,Z nr,Z nk,Z mr,Z ms,Z a,L qs,L os,L ls,L kp,L kh,L vp,L vh,void*s){
Ctx x{(const H*)q,(const H*)k,(const H*)v,(const Z*)qo,(const Z*)ko,(const Z*)ki,(H*)op,(R*)lp,sc,tq,nr,a,qs,os,ls,kp,kh,vp,vh};
cudaStream_t st=(cudaStream_t)s;Z ec=(tq+15)>>4;if(ec>296)ec=296;
Z au=tq<nk?tq:nk,mt=(au+3*nr)>>2;if(mt>au)mt=au;
if(nk>=512&&ms>0){
pk_<<<ms*128,128,0,st>>>(x,(R*)pt);cudaError_t e=cudaGetLastError();if(e!=cudaSuccess)return(Z)e;
Z rc=mt*8;cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(rc+ec+mr*2,1,1);cfg.blockDim=dim3(128,1,1);cfg.stream=st;
cudaLaunchAttribute at{};at.id=cudaLaunchAttributeProgrammaticStreamSerialization;at.val.programmaticStreamSerializationAllowed=1;
cfg.attrs=&at;cfg.numAttrs=1;return(Z)cudaLaunchKernelEx(&cfg,mk,x,(const R*)pt,rc,ec,2);
}
if(tq<=2&&nk>8&&nk<512)wk<<<8*tq,256,0,st>>>(x);
else if(nk<=4){Z ac=au*8;sk<<<ac+ec,128,0,st>>>(x,ac,ec);}
else{Z ac=mt*8;mk<<<ac+ec,128,0,st>>>(x,(const R*)0,ac,ec,0);}
return(Z)cudaGetLastError();
}
"""
_WS={}
@lru_cache(None)
def _c(cap):
 n=shutil.which("nvcc")
 if not n:
  from torch.utils.cpp_extension import CUDA_HOME as H
  if not H:raise RuntimeError("nvcc")
  n=str(Path(H)/"bin/nvcc")
 a,b=cap;r=f"-arch=sm_{a}{b}"+("a"if a>=9 else"")
 with tempfile.TemporaryDirectory()as w:
  s,o=Path(w)/"g.cu",Path(w)/"g.so";s.write_text(_CUDA)
  subprocess.run([n,r,"-O3","-std=c++17","-cudart=shared","--shared","-Xcompiler=-fPIC",f"-Xlinker=-rpath,{Path(n).resolve().parent.parent/'lib64'}",str(s),"-o",str(o)],check=True)
  l=C.CDLL(str(o))
 f=l.lg;f.argtypes=[C.c_void_p]*9+[C.c_float]+[C.c_int]*6+[C.c_int64]*7+[C.c_void_p];f.restype=C.c_int;f._l=l;return f
def run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse):
 tq=q.shape[0]
 if not tq:return
 nr,nk=qo_indptr.numel()-1,kv_indices.numel()
 qs,os,ls=q.stride(0),output.stride(0),lse.stride(0)
 kp,kh,vp,vh=k_cache.stride(0),k_cache.stride(-2),v_cache.stride(0),v_cache.stride(-2)
 qp,k,v,o,l=q.data_ptr(),k_cache.data_ptr(),v_cache.data_ptr(),output.data_ptr(),lse.data_ptr()
 a=int(((qp|k|v|o)&31)==0==(l&15)==((qs|os|kp|kh|vp|vh)&15)==(ls&3)and q.stride(-1)==k_cache.stride(-1)==v_cache.stride(-1)==output.stride(-1)==lse.stride(-1)==1)
 sc,d=float(sm_scale)*1.4426950408889634,q.device
 f=_c(torch.cuda.get_device_capability(d))
 with torch.cuda.device(d):
  st=torch.cuda.current_stream(d).cuda_stream
  au=min(tq,nk);mt=min(au,(au+3*nr)//4);er=min(nr,nk//256)if nk>=512 else 0
  mr,ms,pp=(min(au,er*64),min(mt,er*16),0)if er else(0,0,0)
  if ms:
   nd=mr*66560;b=_WS.get(d)
   if b is None or b.numel()<nd:b=torch.empty(nd,dtype=torch.float32,device=d);_WS[d]=b
   pp=b.data_ptr()
  e=f(qp,k,v,qo_indptr.data_ptr(),kv_indptr.data_ptr(),kv_indices.data_ptr(),pp,o,l,sc,tq,nr,nk,mr,ms,a,qs,os,ls,kp,kh,vp,vh,st)
 if e:raise RuntimeError(e)
