# SPDX-License-Identifier: Apache-2.0
"""FP16 GEMM (005_gemm_n256_k7168). Small-M reduction inspired by QianQu's
CompoundingKernel Explorer; Gluon tcgen05 draws on RSI-Kernel-Tune GEMMs."""
from ctypes import c_int, c_void_p
from functools import lru_cache
import inspect
import torch, triton as tr, triton.language as tl
from cuda.bindings import driver as dr, nvrtc as nv
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared as fas, mbarrier as mb, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GD

_CUDA = r"""
#define DI __device__ __forceinline__
#define UR _Pragma("unroll")
#define F(i,n) UR for(int i=0;i<(n);++i)
#define LD(op) asm("ld.global.nc." op ".v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":"=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3]),"=r"(v.x[4]),"=r"(v.x[5]),"=r"(v.x[6]),"=r"(v.x[7]):"l"(p))
using U32=unsigned int; using U64=unsigned long long; using H=unsigned short;
constexpr int K=7168,N=256;
struct V{U32 x[8];};
struct alignas(16) F4{float x,y,z,w; DI void add(const F4& r){x+=r.x;y+=r.y;z+=r.z;w+=r.w;}};
template<bool W,bool L=false> DI V ld32(const H* p){V v;if constexpr(W&&L){LD("L1::no_allocate.L2::256B");}else if constexpr(W){LD("L1::no_allocate.L2::128B");}else{LD("L1::evict_last");}return v;}
DI void m2(float& a,float& b,U32 x,U32 y){asm("{.reg .b16 a0,a1,b0,b1;mov.b32 {a0,a1},%2;mov.b32 {b0,b1},%3;fma.rn.f32.f16 %0,a0,b0,%0;fma.rn.f32.f16 %1,a1,b1,%1;}":"+f"(a),"+f"(b):"r"(x),"r"(y));}
DI U32 sp(const void* p){return static_cast<U32>(__cvta_generic_to_shared(p));}
DI U32 mp(const void* p,U32 r){U32 o;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(o):"r"(sp(p)),"r"(r));return o;}
DI void arm(U64* b,U32 n){U32 a=sp(b);asm volatile("mbarrier.init.shared::cta.b64 [%0],1;fence.mbarrier_init.release.cluster;mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(a),"r"(n):"memory");}
DI void ca(){asm volatile("barrier.cluster.arrive.aligned;":::"memory");}
DI void cw(){asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");}
DI void st4(H* p,const F4& v){U32 l,h;asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(l):"f"(v.y),"f"(v.x));asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(h):"f"(v.w),"f"(v.z));asm volatile("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(l),"r"(h):"memory");}
DI void mma(float(&c)[4],U32 a0,U32 a1,U32 a2,U32 a3,U32 b0,U32 b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
__global__ __launch_bounds__(224,2) void gemv_1_7(const H* __restrict__ A,const H* __restrict__ B,H* __restrict__ C,int){
__shared__ float pt[7];
int tid=threadIdx.x,k0=16*tid,k1=k0+3584,w0=blockIdx.x;
V a0=ld32<false>(A+k0),a1=ld32<false>(A+k1),b0=ld32<true,true>(B+(U64)w0*K+k0),b1=ld32<true,true>(B+(U64)w0*K+k1);
float c0=0,c1=0,c2=0,c3=0;
F(i,8){m2(c0,c1,a0.x[i],b0.x[i]);m2(c2,c3,a1.x[i],b1.x[i]);}
float v=(c0+c1)+(c2+c3);
UR for(int o=16;o>=1;o>>=1)v+=__shfl_down_sync(0xffffffffu,v,o);
if((tid&31)==0)pt[tid>>5]=v;
__syncthreads();
if(tid==0){float s=0;F(w,7)s+=pt[w];H h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(s));C[w0]=h;}
}
template<int TM,int TN,int CL,int W,bool SW=false>
__global__ __cluster_dims__(CL,1,1) __launch_bounds__(32*W,1)
void gemm_cl(const H* __restrict__ A,const H* __restrict__ B,H* __restrict__ C,int m){
constexpr int PN=TN+8,G=TM*TN/4,PO=(G+CL-1)/CL,KPR=K/CL,KPW=KPR/W,MM=SW?TN/16:TM/16,MN=SW?TM/8:TN/8;
static_assert(K==KPW*W*CL&&KPW%64==0&&G<=32*W);
int grp=blockIdx.x/CL,rk=blockIdx.x%CL,m0=blockIdx.y*TM,n0=grp*TN,tid=threadIdx.x;
int wp=tid>>5,g=(tid&31)>>2,t=tid&3,k=((rk+grp)%CL)*KPR+wp*KPW+t*16;
int os=rk*PO,vg=min(m-m0,TM)*(TN/4),oe=min(os+PO,vg),rot=os<vg?os:0;
__shared__ __align__(8) U64 bar;
extern __shared__ __align__(16) unsigned char sh[];
auto red=reinterpret_cast<float(*)[TM][PN]>(sh);
__shared__ F4 pt[CL][PO];
float acc[MM][MN][4]={};
UR for(int st=0;st<KPW;st+=64){
V a[TM/8],b[TN/8];
F(j,TN/8)b[j]=ld32<true>(B+(U64)(n0+j*8+g)*K+k+st);
F(i,TM/8){int r=m0+i*8+g;a[i]=r<m?ld32<false>(A+(U64)r*K+k+st):V{};}
if(st==0){if(tid==0&&os<oe)arm(&bar,(U32)(oe-os)*(U32)(CL-1)*16u);__syncthreads();ca();}
F(i,MM)F(j,MN){const V &l0=SW?b[2*i]:a[2*i],&l1=SW?b[2*i+1]:a[2*i+1],&rh=SW?a[j]:b[j];UR for(int w=0;w<8;w+=2)mma(acc[i][j],l0.x[w],l1.x[w],l0.x[w+1],l1.x[w+1],rh.x[w],rh.x[w+1]);}
}
F(i,MM)F(j,MN)F(l,4){int r=i*16+g+8*(l>>1),c=j*8+2*t+(l&1);if constexpr(SW)red[wp][c][r]=acc[i][j][l];else red[wp][r][c]=acc[i][j][l];}
__syncthreads();cw();
F4 own{};
if(tid<vg){
int i=tid+rot;if(i>=vg)i-=vg;
int r=i/(TN/4),c=(i%(TN/4))*4,ow=i/PO;
F4 s{};F(w,W)s.add(*reinterpret_cast<const F4*>(&red[w][r][c]));
if(ow==rk)own=s;
else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0],{%1,%2,%3,%4},[%5];"::"r"(mp(&pt[rk][i%PO],(U32)ow)),"f"(s.x),"f"(s.y),"f"(s.z),"f"(s.w),"r"(mp(&bar,(U32)ow)):"memory");
}
if(tid<oe-os){
asm volatile("{.reg .pred r;L:mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 r,[%0],0;@!r bra L;}"::"r"(sp(&bar)):"memory");
F(p,CL)if(p!=rk)own.add(pt[p][tid]);
int i=os+tid;st4(C+(U64)(m0+i/(TN/4))*N+n0+(i%(TN/4))*4,own);
}
__syncthreads();ca();cw();
}
__global__ __launch_bounds__(448,2)
void gemm_nc(const H* __restrict__ A,const H* __restrict__ B,H* __restrict__ C,int m){
int m0=blockIdx.y*16,n0=blockIdx.x*8,tid=threadIdx.x,wp=tid>>5,g=(tid&31)>>2,t=tid&3,k=wp*512+t*16;
__shared__ __align__(16) float red[14][16][16];
float c[4]={};
UR for(int st=0;st<512;st+=64){
V b=ld32<true>(B+(U64)(n0+g)*K+k+st);
int r0=m0+g,r1=r0+8;
V a0=r0<m?ld32<false>(A+(U64)r0*K+k+st):V{},a1=r1<m?ld32<false>(A+(U64)r1*K+k+st):V{};
UR for(int w=0;w<8;w+=2)mma(c,a0.x[w],a1.x[w],a0.x[w+1],a1.x[w+1],b.x[w],b.x[w+1]);
}
F(l,4)red[wp][g+8*(l>>1)][2*t+(l&1)]=c[l];
__syncthreads();
if(tid<32){int r=tid>>1,col=(tid&1)*4;if(m0+r<m){F4 s{};F(w,14)s.add(*reinterpret_cast<const F4*>(&red[w][r][col]));st4(C+(U64)(m0+r)*N+n0+col,s);}}
}
"""

def _chk(res):
  c, *v = res
  if int(c): raise RuntimeError(f"CUDA error {c}")
  return v[0] if len(v) == 1 else v

_VARS = {
    "v": ("&gemv_1_7", 0),
    "c0": ("&gemm_cl<8,16,4,14,true>", 14 * 8 * 24 * 4),
    "c1": ("&gemm_cl<16,8,4,14,false>", 14 * 16 * 16 * 4),
    "c2": ("&gemm_cl<16,8,2,14,false>", 14 * 16 * 16 * 4),
    "nc": ("&gemm_nc", 0),
}

@lru_cache(maxsize=None)
def _mod(maj, mn, ctx):
  p = _chk(nv.nvrtcCreateProgram(_CUDA.encode(), b"g5.cu", 0, [], []))
  try:
    for e, _ in _VARS.values(): _chk(nv.nvrtcAddNameExpression(p, e.encode()))
    fl = [f"--gpu-architecture=sm_{maj}{mn}a".encode(), b"--std=c++17"]
    if int(nv.nvrtcCompileProgram(p, len(fl), fl)[0]):
      lg = bytearray(_chk(nv.nvrtcGetProgramLogSize(p)))
      _chk(nv.nvrtcGetProgramLog(p, lg))
      raise RuntimeError(lg.decode(errors="replace").strip("\x00"))
    low = {k: bytes(_chk(nv.nvrtcGetLoweredName(p, e.encode()))) for k, (e, _) in _VARS.items()}
    cb = bytearray(_chk(nv.nvrtcGetCUBINSize(p)))
    _chk(nv.nvrtcGetCUBIN(p, cb))
  finally: _chk(nv.nvrtcDestroyProgram(p))
  m, fns = _chk(dr.cuModuleLoadData(cb)), {}
  for k, sym in low.items():
    fn, sm = _chk(dr.cuModuleGetFunction(m, sym)), _VARS[k][1]
    if sm: _chk(dr.cuFuncSetAttribute(fn, dr.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, sm))
    fns[k] = (fn, sm)
  return m, fns

@lru_cache(maxsize=None)
def _bal():
  a = dr.CUlaunchAttribute()
  a.id = dr.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
  a.value.clusterSchedulingPolicyPreference = dr.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
  return [a]

@lru_cache(maxsize=None)
def _sms(i): return torch.cuda.get_device_properties(i).multi_processor_count

def _nat(A, B, C, nm, x, y, thr, cl):
  d = A.device
  with torch.cuda.device(d):
    st, (_, fns) = torch.cuda.current_stream(d).cuda_stream, _mod(*torch.cuda.get_device_capability(d), int(_chk(dr.cuCtxGetCurrent())))
    fn, sm = fns[nm]
    pr = ((A.data_ptr(), B.data_ptr(), C.data_ptr(), A.shape[0]), (c_void_p, c_void_p, c_void_p, c_int))
    if cl:
      at, cg = _bal(), dr.CUlaunchConfig()
      cg.gridDimX, cg.gridDimY, cg.gridDimZ, cg.blockDimX, cg.blockDimY, cg.blockDimZ = x, y, 1, thr, 1, 1
      cg.hStream, cg.sharedMemBytes, cg.attrs, cg.numAttrs = st, sm, at, len(at)
      _chk(dr.cuLaunchKernelEx(cg, fn, pr, 0))
    else: _chk(dr.cuLaunchKernel(fn, x, y, 1, thr, 1, 1, sm, st, pr, 0))

@tr.jit
def _strided(A, B, C, M, AM, AK, BM, BK, CM, CN):
  r, c, k = tl.program_id(0) * 32 + tl.arange(0, 32), tl.program_id(1) * 32 + tl.arange(0, 32), tl.arange(0, 64)
  r6, c6, k6 = r.to(tl.int64)[:, None], c.to(tl.int64), k.to(tl.int64)[None, :]
  a, b, acc = A + r6 * AM + k6 * AK, B + c6[:, None] * BM + k6 * BK, tl.full((32, 32), 0, tl.float32)
  for i in range(112): acc = tl.dot(tl.load(a + i * 64 * AK, r[:, None] < M, 0), tl.trans(tl.load(b + i * 64 * BK)), acc)
  tl.store(C + r6 * CM + c6[None, :] * CN, acc.to(tl.float16), r[:, None] < M)

@tr.jit
def _sum_p(P, C, M, SP: tl.constexpr, RM: tl.constexpr):
  r = tl.program_id(0) * RM + tl.arange(0, RM)
  mk, o = r[:, None] < M, r[:, None] * 256 + tl.arange(0, 256)[None, :]
  acc = tl.load(P + o, mk, 0.0)
  for s in tl.static_range(1, SP): acc += tl.load(P + s * M * 256 + o, mk, 0.0)
  tl.store(C + o, acc.to(tl.float16), mk)

_LWS = gl.constexpr("functions_and_args" in inspect.signature(gl.warp_specialize).parameters)
_CS = gl.constexpr("col_stride" in inspect.signature(bw.TensorMemoryLayout).parameters)

@gluon.jit
def _bars(N: gl.constexpr):
  b = gl.allocate_shared_memory(gl.int64, [N, 1], mb.MBarrierLayout())
  for i in gl.static_range(N): mb.init(b.index(i), count=1)
  return b

@gluon.jit
def _tc_load(st):
  A, B, O, sa, sb, rd, fr, ac, dn, rl, m = st
  S: gl.constexpr = sa.shape[0]
  SP: gl.constexpr = 1 if ac.shape[0] == 2 else 4
  STEPS: gl.constexpr = 112 // SP
  tot, kb, sq = gl.cdiv(m, 64) * 2, gl.program_id(1) * (7168 // SP), 0
  for t in range(gl.program_id(0), tot, gl.num_programs(0)):
    r, c = (t // 2) * 64, (t % 2) * 128
    for i in range(STEPS):
      s, w = sq % S, (sq // S) & 1
      mb.wait(fr.index(s), w ^ 1)
      b = rd.index(s)
      mb.expect(b, 24576)
      k = kb + i * 64
      tma.async_copy_global_to_shared(A, [r, k], b, sa.index(s))
      tma.async_copy_global_to_shared(B, [c, k], b, sb.index(s))
      sq += 1

@gluon.jit
def _tc_mma(st):
  A, B, O, sa, sb, rd, fr, ac, dn, rl, m = st
  S: gl.constexpr = sa.shape[0]
  AC: gl.constexpr = ac.shape[0]
  STEPS: gl.constexpr = 112 if AC == 2 else 28
  tot, sq, od = gl.cdiv(m, 64) * 2, 0, 0
  for t in range(gl.program_id(0), tot, gl.num_programs(0)):
    sl, ph = od & (AC - 1), (od // AC) & 1
    mb.wait(rl.index(sl), ph ^ 1)
    dst = ac.index(sl)
    for i in range(STEPS):
      s, w = sq % S, (sq // S) & 1
      mb.wait(rd.index(s), w)
      bw.tcgen05_mma(sb.index(s), sa.index(s).permute((1, 0)), dst, use_acc=i != 0)
      bw.tcgen05_commit(fr.index(s))
      sq += 1
    bw.tcgen05_commit(dn.index(sl))
    od += 1

@gluon.jit
def _tc_store(st):
  A, B, O, sa, sb, rd, fr, ac, dn, rl, m = st
  AC: gl.constexpr = ac.shape[0]
  tot, od = gl.cdiv(m, 64) * 2, 0
  lay: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [4, 1], [0, 1])
  if AC == 2: sm = gl.allocate_shared_memory(gl.float16, [32, 128], O.layout)
  else: base = O + gl.program_id(1) * (m * 256)
  for t in range(gl.program_id(0), tot, gl.num_programs(0)):
    r0, c0, sl = (t // 2) * 64, (t % 2) * 128, od & (AC - 1)
    mb.wait(dn.index(sl), (od // AC) & 1)
    src = ac.index(sl)
    if AC == 2:
      for u in gl.static_range(2):
        h = src.slice(u * 32, 32).load(lay).to(gl.float16).permute((1, 0))
        tma.store_wait(pendings=0)
        sm.store(h)
        fas()
        tma.async_copy_shared_to_global(O, [r0 + u * 32, c0], sm)
      mb.arrive(rl.index(sl), count=1)
    else:
      v = src.load(lay)
      mb.arrive(rl.index(sl), count=1)
      r = r0 + gl.arange(0, 64, layout=gl.SliceLayout(0, v.type.layout))
      c = c0 + gl.arange(0, 128, layout=gl.SliceLayout(1, v.type.layout))
      gl.store(base + r[None, :] * 256 + c[:, None], v, r[None, :] < m)
    od += 1
  if AC == 2: tma.store_wait(pendings=0)

@gluon.jit
def _tcgen05(A, B, O, m, S: gl.constexpr, AC: gl.constexpr):
  sa, sb = gl.allocate_shared_memory(gl.float16, [S, 64, 64], A.layout), gl.allocate_shared_memory(gl.float16, [S, 128, 64], B.layout)
  if _CS: tl_: gl.constexpr = bw.TensorMemoryLayout([128, 64], col_stride=1)
  else: tl_: gl.constexpr = bw.TensorMemoryLayout([128, 64], unpacked=True)
  args = ((A, B, O, sa, sb, _bars(S), _bars(S), bw.allocate_tensor_memory(gl.float32, [AC, 128, 64], tl_), _bars(AC), _bars(AC), m),)
  if _LWS: gl.warp_specialize([(_tc_store, args), (_tc_load, args), (_tc_mma, args)], [1, 1], [24, 24])
  else: gl.warp_specialize(default_args=args, default_partition=_tc_store, worker_args=args, worker_partitions=[_tc_load, _tc_mma], worker_num_warps=[1, 1], worker_num_regs=[24, 24])

def _desc(t, sh): return GD.from_tensor(t, sh, gl.NVMMASharedLayout.get_default_for(sh, gl.float16))

def _gluon(A, B, C, sp, st):
  m, tl_ = A.shape[0], tr.cdiv(A.shape[0], 64) * 2
  sms = _sms(A.device.index if A.device.index is not None else torch.cuda.current_device())
  dA, dB = _desc(A, [64, 64]), _desc(B, [128, 64])
  if sp > 1:
    p = torch.empty((sp * m, 256), device=A.device, dtype=torch.float32)
    _tcgen05[(min(tl_, max(1, sms // sp)), sp)](dA, dB, p, m, st, 1, num_warps=4)
    _sum_p[(tr.cdiv(m, 4),)](p, C, m, sp, 4, num_warps=4)
  else: _tcgen05[(min(tl_, sms), 1)](dA, dB, _desc(C, [32, 128]), m, st, 2, num_warps=4)

def run(A, B, C):
  m = A.shape[0]
  if m == 0: return
  if not (A.is_contiguous() and B.is_contiguous() and C.is_contiguous()) or (A.data_ptr() | B.data_ptr() | C.data_ptr()) & 31:
    _strided[(tr.cdiv(m, 32), 8)](A, B, C, m, *A.stride(), *B.stride(), *C.stride(), num_warps=4, num_stages=3)
  elif m == 1: _nat(A, B, C, "v", 256, 1, 224, False)
  elif m <= 8: _nat(A, B, C, "c0", 64, tr.cdiv(m, 8), 448, True)
  elif m <= 16: _nat(A, B, C, "c1", 128, tr.cdiv(m, 16), 448, True)
  elif m <= 32: _nat(A, B, C, "c2", 64, tr.cdiv(m, 16), 448, True)
  elif m <= 128: _nat(A, B, C, "nc", 32, tr.cdiv(m, 16), 448, False)
  elif m <= 1024: _gluon(A, B, C, 4, 5)
  else: _gluon(A, B, C, 1, 6)
