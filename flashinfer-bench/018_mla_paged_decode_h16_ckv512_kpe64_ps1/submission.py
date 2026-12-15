# Copyright 2026 The ForgeKernel Authors. Apache-2.0 License.
import ctypes as C,shutil,subprocess,tempfile,torch
_S=r"""
#include "cuda_runtime.h"
#include "cuda_bf16.h"
#include "stdint.h"
#define TD typedef
TD __nv_bfloat16 bf;TD uint32_t U;TD int64_t I;TD float F;TD int J;TD uint4 Q;TD float4 F4;TD float2 F2;TD const void*CV;TD void*V;TD const bf*CB;TD const J*CI;
#define DF __device__ __forceinline__
#define DV DF void
#define G __global__ void __launch_bounds__
#define AV asm volatile
#define FE(i,n) _Pragma("unroll") for(J i=0;i<(n);++i)
#define T __syncthreads()
#define SX(x,m) __shfl_xor_sync(~0u,x,m)
#define SS(x,r) __shfl_sync(~0u,x,r)
#define FM fmaxf
#define G1 __ldg
#define U2 __uint_as_float
#define NI U2(0xff800000u)
#define IZ(x) (__float_as_uint(x)==0xff800000u)
#define Z(x) ((x)>0.f?1.f/(x):0.f)
#define LG(m,l) ((l)>0.f?(m)+log2f(l):NI)
#define Q4 "{%0,%1,%2,%3}"
#define P8 "{%0,%1,%2,%3,%4,%5,%6,%7}"
#define O4(w) "=r"(w[0]),"=r"(w[1]),"=r"(w[2]),"=r"(w[3])
#define OR(x) "=r"(x)
#define IR(x) "r"(x)
#define W8(m,w) m(w[0].x),m(w[0].y),m(w[0].z),m(w[0].w),m(w[1].x),m(w[1].y),m(w[1].z),m(w[1].w)
#define A4(a,b,c) a.x+=b.x*(c);a.y+=b.y*(c);a.z+=b.z*(c);a.w+=b.w*(c)
#define SP(X,a) ((X*)__cvta_shared_to_generic(a))
#define L4(a) (*SP(Q,a))
#define S1(a,v) (*SP(U,a)=(v))
#define S2(a,x,y) (*SP(F2,a)={x,y})
#define C1 AV("cp.async.commit_group;":::"memory")
#define WG(n) AV("cp.async.wait_group " #n ";":::"memory")
#define PO(r,h) (p.o+I(r)*p.o0+I(h)*p.o1)
#define PL(r,h) p.l[I(r)*p.l0+(h)*p.l1]
#define SW(r,c) sw((r)*128u+(c)*2u)
#define K2(a,i) pk((a)[i],(a)[i+1])
#define AL(p,s) (!((uintptr_t)(p)&31)&&!((s)&15))
#define LX "ldmatrix.sync.aligned.m8n8.x4."
#define L8(s) AV("ld.global.nc." s "v8.b32 " P8 ",[%8];":W8(OR,w):"l"(p))
#define SH extern __shared__ __align__(128) uint8_t sm[];
#define TX threadIdx.x
#define BX blockIdx.x
#define BY blockIdx.y
struct P{CB q,p,c,k;CI i,x;bf*a,*o;F*f,*l;F s;J B,h,q0,q1,p0,p1;I c0,k0;J n0,x0,o0,o1,l0,l1;bool qa,ca,oa;};
DF U smu(CV p){return U(__cvta_generic_to_shared(p));}
DF U sw(U o){return o^(((o>>7)&7)<<4);}
DF F e2(F x){F y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
DF U pk(F a,F b){U r;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(r):"f"(b),"f"(a));return r;}
DV up(U p,F&a,F&b){a=U2((p&0xffffu)<<16);b=U2(p&0xffff0000u);}
DV up4(Q v,F*o){up(v.x,o[0],o[1]);up(v.y,o[2],o[3]);up(v.z,o[4],o[5]);up(v.w,o[6],o[7]);}
DF F ew(F a,F m){return!IZ(a)&&!IZ(m)?(a==m?1.f:e2(a-m)):0.f;}
DF F hs(F v,J w){for(J d=w;d>0;d>>=1)v+=SX(v,d);return v;}
template<bool NA=0> DV l8(CV p,Q(&w)[2],bool v=1){
#if __CUDA_ARCH__>=1000
if(v){if constexpr(NA)L8("L1::no_allocate.");else L8("");return;}
#endif
if(!((uintptr_t)p&15)){auto*q=(const Q*)p;w[0]=G1(q);w[1]=G1(q+1);}else memcpy(w,p,32);}
DV s8(V p,const Q(&w)[2],bool v){
#if __CUDA_ARCH__>=1000
if(v){AV("st.global.v8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(p),W8(IR,w):"memory");return;}
#endif
if(!((uintptr_t)p&15)){auto*q=(Q*)p;q[0]=w[0];q[1]=w[1];}else memcpy(p,w,32);}
DV wr(const P&p,J r,J h,J l,const F*a,F m,F d){F v=Z(d);U o[8];FE(i,8)o[i]=pk(a[2*i]*v,a[2*i+1]*v);Q y[2]={{o[0],o[1],o[2],o[3]},{o[4],o[5],o[6],o[7]}};s8(PO(r,h)+l*16,y,p.oa);if(!l)PL(r,h)=LG(m,d);}
DV M4(U(&r)[4],U a){AV(LX "shared.b16 " Q4 ",[%4];":O4(r):"r"(a):"memory");}
DV MT(U(&r)[4],U a){AV(LX "trans.shared.b16 " Q4 ",[%4];":O4(r):"r"(a):"memory");}
DV HM(F(&c)[4],const U(&a)[4],U f,U g){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 " Q4 ",{%4,%5,%6,%7},{%8,%9}," Q4 ";":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(f),"r"(g));}
DV CP(U d,CV s,J z=16){AV("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(d),"l"(s),"r"(z):"memory");}
#if __CUDA_ARCH__>=900
DV gdw(){AV("griddepcontrol.wait;":::"memory");}DV gdl(){AV("griddepcontrol.launch_dependents;");}
#else
DV gdw(){}DV gdl(){}
#endif
DF F d4(Q v,const F*q){F t[8],s=0;up4(v,t);FE(i,8)s+=q[i]*t[i];return s;}
DV a4f(Q v,F w,F*o){F t[8];up4(v,t);FE(i,8)o[i]+=w*t[i];}
DV s4u(const Q(&k)[4][2],const U(&kp)[4],J c,F s2,const F(&q)[16],F p0,F p1,F&m,F&d,F(&a)[16]){
F s[4];FE(u,4)if(u<c){F x,y;up(kp[u],x,y);s[u]=hs(p0*x+p1*y+d4(k[u][0],q)+d4(k[u][1],q+8),16)*s2;}else s[u]=NI;
F n=FM(m,FM(FM(s[0],s[1]),FM(s[2],s[3]))),z=ew(m,n);d*=z;FE(i,16)a[i]*=z;
FE(u,4)if(u<c){F w=ew(s[u],n);d+=w;a4f(k[u][0],w,a);a4f(k[u][1],w,a+8);}m=n;}
G(32,1) k_d1(P p){J h=BX,l=TX;Q qr[2];l8(p.q+I(h)*p.q1+l*16,qr,p.qa);U qp=G1((const U*)(p.p+I(h)*p.p1+l*2));
J b=G1(p.i),nt=G1(p.i+p.n0)-b;if(nt<=0){Q z[2]={};s8(PO(0,h)+l*16,z,p.oa);if(!l)PL(0,h)=NI;return;}
J pg=l<nt?G1(p.x+(b+l)*p.x0):0;F qf[16],p0,p1,m=NI,d=0,a[16]={};up4(qr[0],qf);up4(qr[1],qf+8);up(qp,p0,p1);
for(J t=0;t<nt;t+=4){Q kv[4][2];U kp[4];J c=min(4,nt-t);FE(u,4)if(u<c){J g=SS(pg,t+u);l8(p.c+I(g)*p.c0+l*16,kv[u],p.ca);kp[u]=G1((const U*)(p.k+I(g)*p.k0+l*2));}s4u(kv,kp,c,p.s,qf,p0,p1,m,d,a);}
wr(p,0,h,l,a,m,d);}
DV lk32(const P&p,U dst,J pg,J c64,U swk){J sz=pg>=0?16:0,sp=pg>=0?pg:0;CB ck=p.c+I(sp)*p.c0,kp=p.k+I(sp)*p.k0;FE(kb,8)CP(dst+kb*4096+swk,ck+kb*64+c64,sz);CP(dst+32768+swk,kp+c64,sz);C1;}
DV qkm(U sq,U sk,F(&a0)[4],F(&a1)[4]){U q[4],k[4];M4(q,sq);M4(k,sk);HM(a0,q,k[0],k[2]);HM(a1,q,k[1],k[3]);}
DV sc8(F(&a)[8][4],F x,F y){FE(n,8){a[n][0]*=x;a[n][1]*=x;a[n][2]*=y;a[n][3]*=y;}}
G(256,2) k_m3(P p){SH U sb=smu(sm),sQ=sb+73728,sS=sb+92160,sP=sb+102400;F*st=(F*)(sm+103680);J*mt=(J*)(sm+103872);
J t=TX,w=t>>5,l=t&31,rg=l>>2,rt=l&3,s=BX;
if(t<32){J fd=-1;for(J c=(p.B-1)>>5;c>=0;--c){J j=c*32+t;U mk=__ballot_sync(~0u,j<p.B&&G1(p.i+j*p.n0)/p.h+j<=s);if(mk){fd=c*32+31-__clz(mk);break;}}
if(!t){mt[0]=fd;if(fd>=0){J bg=G1(p.i+fd*p.n0);mt[1]=bg;mt[2]=G1(p.i+(fd+1)*p.n0);mt[3]=bg/p.h+fd;}}}
T;J r=mt[0],b=mt[1],e=mt[2],s0=mt[3];if(r<0)return;
if(b>=e){if(s==s0){Q z[2]={};FE(j,2)s8(PO(r,w*2+j)+l*16,z,p.oa);if(t<16)PL(r,t)=NI;}return;}
J c0=b+(s-s0)*p.h;if(c0>=e)return;J c1=min(c0+p.h,e);
F ao[8][4]={};if(t<16){st[t]=NI;st[16+t]=0;}J ti=l>>3,tj=l&7,lb=ti&1,cb=ti>>1;
J nt=(c1-c0+31)>>5,kr=t>>3,kc=(t&7)*8;U swk=SW(kr,kc);CB qb=p.q+I(r)*p.q0,pb=p.p+I(r)*p.p0;
for(J i=t;i<1152;i+=256){J kb=i>>7,rm=i&127,h=rm>>3,c=(rm&7)*8;CP(sQ+kb*2048+SW(h,c),kb<8?(CV)(qb+I(h)*p.q1+kb*64+c):(CV)(pb+I(h)*p.p1+c));}
lk32(p,sb,c0+kr<c1?G1(p.x+(c0+kr)*p.x0):-1,kc,swk);J npg=1<nt&&c0+32+kr<c1?G1(p.x+(c0+32+kr)*p.x0):-1;WG(0);T;
J nh=w>>2,qg=w&3,lr=(l&7)+((l>>3)&1)*8,co=(l>>4)*8,sh=t>>4,sp=t&15;
for(J tl=0;tl<nt;++tl){J tt=c0+tl*32;U kc0=sb+U(tl&1)*36864,kn0=sb+U((tl^1)&1)*36864;
if(tl+1<nt)lk32(p,kn0,npg,kc,swk);
F aS[2][4]={};FE(b0,2){J kb=qg*2+b0;FE(j,4){J c=j*16+co;qkm(sQ+kb*2048+SW(lr,c),kc0+kb*4096+SW(nh*16+lr,c),aS[0],aS[1]);}}
{J c=qg*16+co;qkm(sQ+16384+SW(lr,c),kc0+32768+SW(nh*16+lr,c),aS[0],aS[1]);}
FE(n,2){U o=sS+((qg*16+rg)*40+nh*16+n*8+2*rt)*4;S2(o,aS[n][0],aS[n][1]);S2(o+1280,aS[n][2],aS[n][3]);}
T;npg=tl+2<nt&&c0+(tl+2)*32+kr<c1?G1(p.x+(c0+(tl+2)*32+kr)*p.x0):-1;
F x0=0,x1=0;FE(g,4){F2 v=*SP(F2,sS+((g*16+sh)*40+2*sp)*4);x0+=v.x;x1+=v.y;}
F f0=tt+2*sp<c1?x0*p.s:NI,f1=tt+2*sp+1<c1?x1*p.s:NI,mq=FM(f0,f1);for(J d=1;d<16;d<<=1)mq=FM(mq,SX(mq,d));
F mo=st[sh];__syncwarp();F mn=FM(mo,mq),al=ew(mo,mn),p0=ew(f0,mn),p1=ew(f1,mn),lt=hs(p0+p1,8);
if(!sp){st[sh]=mn;st[16+sh]=st[16+sh]*al+lt;st[32+sh]=al;}S1(sP+(sh*40+2*sp)*2,pk(p0,p1));T;
if(tl){F a0=st[32+rg],a1=st[32+rg+8];if(a0!=1.f||a1!=1.f)sc8(ao,a0,a1);}
FE(ko,2){U pf[4];M4(pf,sP+(lr*40+ko*16+co)*2);
FE(md,4){U vf[4];MT(vf,kc0+w*4096+SW(ko*16+cb*8+tj,md*16+lb*8));HM(ao[md*2],pf,vf[0],vf[2]);HM(ao[md*2+1],pf,vf[1],vf[3]);}}
if(tl+1<nt){WG(0);T;}}
T;bool dr=e-b<=p.h;sc8(ao,Z(st[16+rg]),Z(st[16+rg+8]));
FE(jp,4)AV("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};"::"r"(sb+((lb*8+tj)*520+w*64+jp*16+cb*8)*2),"r"(K2(ao[jp*2],0)),"r"(K2(ao[jp*2],2)),"r"(K2(ao[jp*2+1],0)),"r"(K2(ao[jp*2+1],2)):"memory");
T;FE(j,2){J h=w*2+j;U sa=sb+(h*520+l*16)*2;Q w8[2]={L4(sa),L4(sa+16)};if(dr)s8(PO(r,h)+l*16,w8,p.oa);else s8(p.a+(I(s)*16+h)*512+l*16,w8,1);}
if(t<16){F lv=LG(st[t],st[16+t]);if(dr)PL(r,t)=lv;else p.f[I(s)*16+t]=lv;}if(!dr)gdl();}
G(128,8) k_mg(P p){gdw();J r=BX,h=BY,b=G1(p.i+r*p.n0),e=G1(p.i+(r+1)*p.n0),n=e>b?(e-b+p.h-1)/p.h:0;if(n<=1)return;
J f=b/p.h+r,w=TX>>5,l=TX&31;F m=NI,d=0,a[16]={};
for(J s=w;s<n;s+=4){J k=f+s;F l0;
#if __CUDA_ARCH__>=1000
AV("ld.global.nc.L1::no_allocate.f32 %0,[%1];":"=f"(l0):"l"(p.f+I(k)*16+h));
#else
l0=G1(p.f+I(k)*16+h);
#endif
Q v[2];l8<1>(p.a+(I(k)*16+h)*512+l*16,v);
F mn=FM(m,l0),cw=ew(m,mn),b0=ew(l0,mn);d=d*cw+b0;FE(i,16)a[i]*=cw;a4f(v[0],b0,a);a4f(v[1],b0,a+8);m=mn;}
__shared__ F M[4],D[4];__shared__ F4 W[4][128];if(!l){M[w]=m;D[w]=d;}FE(j,4)W[w][j*32+l]={a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]};T;
if(!w){F mt=FM(FM(M[0],M[1]),FM(M[2],M[3])),dt=0;F4 o[4]={};
if(!IZ(mt))FE(k,4)if(!IZ(M[k])){F sc=M[k]==mt?1.f:e2(M[k]-mt);dt+=D[k]*sc;FE(j,4){F4 ak=W[k][j*32+l];A4(o[j],ak,sc);}}
wr(p,r,h,l,&o[0].x,mt,dt);}}
template<class K> J klx(K f,dim3 g,dim3 b,J s,cudaStream_t t,P p,bool pdl){
if(s>49152){auto e=cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,s);if(e)return e;}
cudaLaunchConfig_t c{};c.gridDim=g;c.blockDim=b;c.dynamicSmemBytes=s;c.stream=t;cudaLaunchAttribute a{};
if(pdl){a.id=cudaLaunchAttributeProgrammaticStreamSerialization;a.val.programmaticStreamSerializationAllowed=1;c.attrs=&a;c.numAttrs=1;}
return cudaLaunchKernelEx(&c,f,p);}
extern "C" J launch(CV q,CV qp,CV c,CV k,CV ip,CV ix,V pa,V pl,V o,V l,F s2,J B,J N,J dv,J wc,J q0,J q1,J p0,J p1,I c0,I k0,J n0,J x0,J o0,J o1,J l0,J l1,V sr){
if(!B)return 0;cudaStream_t st=(cudaStream_t)sr;
P p{(CB)q,(CB)qp,(CB)c,(CB)k,(CI)ip,(CI)ix,(bf*)pa,(bf*)o,(F*)pl,(F*)l,s2,B,32,q0,q1,p0,p1,c0,k0,n0,x0,o0,o1,l0,l1,AL(q,q0|q1),AL(c,c0),AL(o,o0|o1)};
auto K=[&](auto f,dim3 g,dim3 b,J s,bool pdl){return klx(f,g,b,s,st,p,pdl);};
if(B==1&&N<=16)return K(k_d1,16,32,0,0);
J sms=148,cc=10;cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dv);cudaDeviceGetAttribute(&cc,cudaDevAttrComputeCapabilityMajor,dv);
J ch=B==1?(N<=4096?32:max(32,((N+4*sms-1)/(4*sms)+31)&~31)):max(32,((N+max(sms,4*sms-B)-1)/max(sms,4*sms-B)+31)&~31);
if(wc>B&&B+N/ch>wc){J rm=wc-B;ch=((N+rm)/rm+31)&~31;}
p.h=ch;J e=K(k_m3,B+N/ch,256,103936,0);if(e)return e;
return N>ch?K(k_mg,{U(B),16},128,0,cc>=9):0;}
"""
_W,_M={},{}
_tc=torch.cuda
def _c(k):
 if k in _M:return _M[k]
 nv=shutil.which("nvcc")or"/usr/local/cuda/bin/nvcc";m,n=k;s="a"if k in{(9,0),(10,0),(10,3),(12,0)}else""
 with tempfile.TemporaryDirectory()as d:
  u,o=d+"/m.cu",d+"/m.so";open(u,"w").write(_S)
  subprocess.run([nv,f"-arch=sm_{m}{n}{s}","-O3","-use_fast_math","-std=c++17","-shared","-Xcompiler=-fPIC",u,"-o",o],check=1,capture_output=1,timeout=110)
  b=C.CDLL(o)
 f=b.launch;v,i,q,fl=C.c_void_p,C.c_int,C.c_int64,C.c_float;f.argtypes=[v]*10+[fl]+[i]*8+[q]*2+[i]*6+[v];f.restype=i;_M[k]=(f,b);return f,b
if _tc.is_available():_c(_tc.get_device_capability())
def run(q_nope,q_pe,ckv_cache,kpe_cache,kv_indptr,kv_indices,sm_scale,output,lse):
 g=lambda x:x if x.stride(-1)==1 else x.contiguous();z=lambda x:x if x.dtype==torch.int32 else x.to(torch.int32)
 q,p,c,k=map(g,(q_nope,q_pe,ckv_cache,kpe_cache));ip,ix=map(z,(kv_indptr,kv_indices));o,l=output,lse;B=q.shape[0]
 if not B:return None
 d=q.device;f,_=_c(_tc.get_device_capability(d));N=ix.numel();pp=lp=cp=0
 if N>32:
  nd=max(1024,B+N//32+8);w=_W.get(d)
  if not w or w[2]<nd:w=(torch.empty((nd,16,512),dtype=q.dtype,device=d),torch.empty((nd,16),dtype=l.dtype,device=d),nd);_W[d]=w
  pp,lp,cp=w[0].data_ptr(),w[1].data_ptr(),w[2]
 xp,x0=(ix.data_ptr(),ix.stride(0))if N else(ip.data_ptr(),1)
 with _tc.device(d):
  e=f(*(t.data_ptr()for t in(q,p,c,k,ip)),xp,pp,lp,o.data_ptr(),l.data_ptr(),float(sm_scale)*1.4426950408889634,B,N,d.index or 0,cp,*q.stride()[:2],*p.stride()[:2],c.stride(0),k.stride(0),ip.stride(0),x0,*o.stride()[:2],*l.stride()[:2],_tc.current_stream(d).cuda_stream)
 if e:raise RuntimeError(e)
