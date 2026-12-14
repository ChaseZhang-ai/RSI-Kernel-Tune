# SPDX-License-Identifier: Apache-2.0
# FP16 GEMM (N=4096, K=4096, FP32 acc): CUDA GEMV/Cluster-DSMEM (FlashInfer 005);
# Triton/Gluon pipeline (007, Triton Gluon tutorial, CompoundingKernel Explorer, RSI-Kernel-Tune H100).

from ctypes import c_int, c_void_p
from functools import lru_cache

import torch
import triton
import triton.language as tl
from cuda.bindings import driver as dr, nvrtc as nv
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GDesc
from triton.tools.tensor_descriptor import TensorDescriptor

_CUDA = r"""
using U32=unsigned int;using U64=unsigned long long;using Half=unsigned short;
constexpr int N=4096,K=4096;
struct Vec{U32 x[8];};
struct alignas(16) Float4{float x,y,z,w;__device__ __forceinline__ void add(const Float4& r){x+=r.x;y+=r.y;z+=r.z;w+=r.w;}};
#define F __device__ __forceinline__
#define R const Half* __restrict__
#define V asm volatile
#define U _Pragma("unroll")
F Vec ldW(R p){Vec v;asm("ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":"=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3]),"=r"(v.x[4]),"=r"(v.x[5]),"=r"(v.x[6]),"=r"(v.x[7]):"l"(p));return v;}
F Vec ldA(R p){Vec v;asm("ld.global.nc.L1::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];":"=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3]),"=r"(v.x[4]),"=r"(v.x[5]),"=r"(v.x[6]),"=r"(v.x[7]):"l"(p));return v;}
F float dot2(U32 a,U32 b){float v;asm("{.reg .b16 a0,a1,b0,b1;.reg .f32 p;mov.b32 {a0,a1},%1;mov.b32 {b0,b1},%2;fma.rn.f32.f16 p,a0,b0,0f00000000;fma.rn.f32.f16 %0,a1,b1,p;}":"=f"(v):"r"(a),"r"(b));return v;}
F float warp_dot(const Vec& a,const Vec& b){float v=((dot2(a.x[0],b.x[0])+dot2(a.x[1],b.x[1]))+(dot2(a.x[2],b.x[2])+dot2(a.x[3],b.x[3])))+((dot2(a.x[4],b.x[4])+dot2(a.x[5],b.x[5]))+(dot2(a.x[6],b.x[6])+dot2(a.x[7],b.x[7])));for(int o=16;o>=1;o/=2)v+=__shfl_down_sync(0xffffffffu,v,o);return v;}
F Half fp16(float v){Half h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(v));return h;}
F U32 sm(const void* p){return(U32)__cvta_generic_to_shared(p);}
F U32 mp(const void* p,U32 r){U32 o;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(o):"r"(sm(p)),"r"(r));return o;}
F void arm(U64* b,U32 n){U32 a=sm(b);V("mbarrier.init.shared::cta.b64 [%0],1;fence.mbarrier_init.release.cluster;mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(a),"r"(n):"memory");}
F void recv(U64* b){V("{.reg .pred r;L:mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 r,[%0],0;@!r bra L;}"::"r"(sm(b)):"memory");}
F void mma(float(&c)[4],U32 a0,U32 a1,U32 a2,U32 a3,U32 b0,U32 b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
F void send4(Float4* d,const Float4& v,U64* b,U32 o){V("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0],{%1,%2,%3,%4},[%5];"::"r"(mp(d,o)),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(mp(b,o)):"memory");}
__global__ __launch_bounds__(256,4) void gemv_256bit_8(R A,R B,Half* __restrict__ C,int m){
(void)m;__shared__ float pt[8][9];int w0=blockIdx.x*8,k=16*threadIdx.x,ln=threadIdx.x&31,wp=threadIdx.x>>5;Vec a=ldA(A+k);
U for(int j=0;j<8;++j){float s=warp_dot(a,ldW(B+(w0+j)*K+k));if(ln==0)pt[j][wp]=s;}
__syncthreads();if(threadIdx.x<8){float s=0.f;for(int w=0;w<8;++w)s+=pt[threadIdx.x][w];C[w0+threadIdx.x]=fp16(s);}
}
#define DEFINE_GEMM_CLUSTER(NAME,TM,TN,CL,WP,SW,MB,UR) \
__global__ __cluster_dims__(CL,1,1) __launch_bounds__(32*WP,MB) void NAME(R A,R B,Half* __restrict__ C,int m){ \
constexpr int pn=TN+8,gr=TM*TN/4,po=(gr+CL-1)/CL,kr=K/CL,kw=kr/WP,mm=SW?TN/16:TM/16,mn=SW?TM/8:TN/8; \
int gp=blockIdx.x/CL,rk=blockIdx.x%CL,m0=blockIdx.y*TM,n0=gp*TN,tid=threadIdx.x,wp=tid/32,g=(tid%32)/4,t=tid%4; \
int k=((rk+gp)%CL)*kr+wp*kw+t*16,os=rk*po,oe=min(os+po,gr); \
__shared__ U64 bar;extern __shared__ __align__(16) unsigned char sh[];auto red=(float(*)[TM][pn])(sh);__shared__ Float4 pt[CL][po];float acc[mm][mn][4]={}; \
_Pragma(UR) \
for(int step=0;step<kw;step+=64){ \
if(step==0){if(tid==0&&os<oe)arm(&bar,(oe-os)*CL*sizeof(Float4));V("barrier.cluster.arrive.relaxed.aligned;":::"memory");} \
if constexpr(SW||TM>TN){ \
constexpr int S=SW?TM/8:TN/8;Vec s[S];U for(int j=0;j<S;++j)if constexpr(SW){int r=m0+j*8+g;s[j]=r<m?ldA(A+r*K+k+step):Vec{};}else s[j]=ldW(B+(n0+j*8+g)*K+k+step); \
U for(int i=0;i<mm;++i){Vec l0,l1;if constexpr(SW){l0=ldW(B+(n0+2*i*8+g)*K+k+step);l1=ldW(B+(n0+(2*i+1)*8+g)*K+k+step);} \
else{int r0=m0+2*i*8+g,r1=r0+8;l0=r0<m?ldA(A+r0*K+k+step):Vec{};l1=r1<m?ldA(A+r1*K+k+step):Vec{};} \
U for(int j=0;j<mn;++j)U for(int w=0;w<8;w+=2)mma(acc[i][j],l0.x[w],l1.x[w],l0.x[w+1],l1.x[w+1],s[j].x[w],s[j].x[w+1]);} \
}else{ \
Vec a[TM/8];U for(int i=0;i<TM/8;++i){int r=m0+i*8+g;a[i]=r<m?ldA(A+r*K+k+step):Vec{};} \
U for(int j=0;j<mn;++j){Vec bj=ldW(B+(n0+j*8+g)*K+k+step);U for(int i=0;i<mm;++i)U for(int w=0;w<8;w+=2)mma(acc[i][j],a[2*i].x[w],a[2*i+1].x[w],a[2*i].x[w+1],a[2*i+1].x[w+1],bj.x[w],bj.x[w+1]);} \
}} \
U for(int i=0;i<mm;++i)U for(int j=0;j<mn;++j)U for(int l=0;l<4;++l){int r=i*16+g+8*(l/2),c=j*8+2*t+l%2;if constexpr(SW)red[wp][c][r]=acc[i][j][l];else red[wp][r][c]=acc[i][j][l];} \
__syncthreads();V("barrier.cluster.wait.acquire.aligned;":::"memory"); \
for(int i=tid;i<gr;i+=32*WP){int r=i/(TN/4),c=(i%(TN/4))*4;Float4 v{};U for(int w=0;w<WP;++w)v.add(*(const Float4*)(&red[w][r][c]));send4(&pt[rk][i%po],v,&bar,i/po);} \
for(int i=os+tid;i<oe;i+=32*WP){recv(&bar);Float4 v{};U for(int p=0;p<CL;++p)v.add(pt[p][i-os]);int r=m0+i/(TN/4),c=n0+(i%(TN/4))*4; \
if(r<m){U32 lo,hi;asm("cvt.rn.f16x2.f32 %0,%2,%1;":"=r"(lo):"f"(v.x),"f"(v.y));asm("cvt.rn.f16x2.f32 %0,%2,%1;":"=r"(hi):"f"(v.z),"f"(v.w));V("st.global.v2.b32 [%0],{%1,%2};"::"l"(C+r*N+c),"r"(lo),"r"(hi):"memory");}} \
}
DEFINE_GEMM_CLUSTER(mma_8_64_8_8_swap,8,64,8,8,true,2,"unroll")
DEFINE_GEMM_CLUSTER(mma_16_64_8_8_normal,16,64,8,8,false,2,"unroll")
DEFINE_GEMM_CLUSTER(mma_32_64_4_8_normal,32,64,4,8,false,2,"unroll")
DEFINE_GEMM_CLUSTER(mma_64_32_2_8_normal,64,32,2,8,false,2,"unroll 1")
"""

_NAMES = ("gemv_256bit_8", "mma_8_64_8_8_swap", "mma_16_64_8_8_normal", "mma_32_64_4_8_normal", "mma_64_32_2_8_normal")


def _ck(res):
  c, *v = res
  if int(c):
    raise RuntimeError(f"CUDA error {c}")
  return v[0] if len(v) == 1 else v


@lru_cache(maxsize=None)
def _module(maj, min_, ctx):
  p = _ck(nv.nvrtcCreateProgram(_CUDA.encode(), b"gemm.cu", 0, [], []))
  try:
    for n in _NAMES:
      _ck(nv.nvrtcAddNameExpression(p, f"&{n}".encode()))
    flags = [f"-arch=sm_{maj}{min_}a".encode(), b"-std=c++17"]
    if int(nv.nvrtcCompileProgram(p, len(flags), flags)[0]):
      log = bytearray(_ck(nv.nvrtcGetProgramLogSize(p)))
      _ck(nv.nvrtcGetProgramLog(p, log))
      raise RuntimeError(log.decode(errors="replace").rstrip(chr(0)))
    syms = {n: bytes(_ck(nv.nvrtcGetLoweredName(p, f"&{n}".encode()))) for n in _NAMES}
    cubin = bytearray(_ck(nv.nvrtcGetCUBINSize(p)))
    _ck(nv.nvrtcGetCUBIN(p, cubin))
  finally:
    _ck(nv.nvrtcDestroyProgram(p))
  mod = _ck(dr.cuModuleLoadData(cubin))
  fns, attr = {}, dr.CUfunction_attribute
  for name, sym in syms.items():
    fn = _ck(dr.cuModuleGetFunction(mod, sym))
    smem = 0
    if name.startswith("mma_"):
      tm, tn, _, w = map(int, name.split("_")[1:5])
      smem = w * tm * (tn + 8) * 4
      _ck(dr.cuFuncSetAttribute(fn, attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
      _ck(dr.cuFuncSetAttribute(fn, attr.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1))
    fns[name] = (fn, smem)
  return fns


@lru_cache(maxsize=None)
def _balance():
  a = dr.CUlaunchAttribute()
  a.id = dr.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
  a.value.clusterSchedulingPolicyPreference = dr.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
  return [a]


def _native(A, B, C, name, x, y, clustered):
  m, dev = A.shape[0], A.device
  with torch.cuda.device(dev):
    st = torch.cuda.current_stream(dev).cuda_stream
    ctx = _ck(dr.cuCtxGetCurrent())
    fn, smem = _module(*torch.cuda.get_device_capability(dev), int(ctx))[name]
    params = ((A.data_ptr(), B.data_ptr(), C.data_ptr(), m), (c_void_p, c_void_p, c_void_p, c_int))
    if clustered:
      attrs = _balance()
      cfg = dr.CUlaunchConfig()
      cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = x, y, 1
      cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 256, 1, 1
      cfg.hStream, cfg.sharedMemBytes, cfg.attrs, cfg.numAttrs = st, smem, attrs, 1
      _ck(dr.cuLaunchKernelEx(cfg, fn, params, 0))
    else:
      _ck(dr.cuLaunchKernel(fn, x, y, 1, 256, 1, 1, smem, st, params, 0))


@triton.jit(do_not_specialize=["M"])
def _strided_gemm(A, B, C, M, AM, AK, BN, BK, CM, CN):
  rows = tl.program_id(0) * 32 + tl.arange(0, 32)
  cols = tl.program_id(1) * 64 + tl.arange(0, 64)
  k = tl.arange(0, 64)
  a, b = A + rows[:, None] * AM + k[None, :] * AK, B + cols[:, None] * BN + k[None, :] * BK
  acc = tl.full((32, 64), 0, tl.float32)
  for step in range(64):
    acc = tl.dot(tl.load(a + step * 64 * AK, rows[:, None] < M, 0), tl.trans(tl.load(b + step * 64 * BK)), acc)
  tl.store(C + rows[:, None] * CM + cols[None, :] * CN, acc.to(tl.float16), rows[:, None] < M)


@triton.jit(do_not_specialize=["M"])
def _single_gemm(da, db, C, M):
  rb, cb = tl.program_id(0) * 128, tl.program_id(1) * 32
  acc = tl.zeros((128, 32), dtype=tl.float32)
  for step in range(64):
    k = step * 64
    acc = tl.dot(da.load([rb, k]), tl.trans(db.load([cb, k])), acc)
  rows, cols = rb + tl.arange(0, 128), cb + tl.arange(0, 32)
  tl.store(C + rows[:, None] * 4096 + cols[None, :], acc.to(tl.float16), mask=rows[:, None] < M)


@gluon.jit
def _tile_origin(tile, m, GR: gl.constexpr):
  fm = tile // (GR * 16) * GR
  rg = gl.minimum(GR, gl.cdiv(m, 128) - fm)
  lt = tile % (GR * 16)
  return (fm + lt % rg) * 128, lt // rg * 256


@gluon.jit
def _read_tiles(a, b, ar, br, lf, lr, W, GR: gl.constexpr):
  tot = gl.cdiv(a.shape[0], 128) * 16
  step = 0
  for tile in range(gl.program_id(0), tot, W):
    r, c = _tile_origin(tile, a.shape[0], GR)
    for k in range(64):
      idx, ph = step % 4, step // 4 & 1
      mbarrier.wait(lf.index(idx), ph ^ 1)
      rd = lr.index(idx)
      mbarrier.expect(rd, 49152)
      tma.async_copy_global_to_shared(a, [r, k * 64], rd, ar.index(idx))
      tma.async_copy_global_to_shared(b, [c, k * 64], rd, br.index(idx))
      step += 1


@gluon.jit
def _multiply_tiles(m, ar, br, lf, lr, acc, af, ard, W):
  tot = gl.cdiv(m, 128) * 16
  step, wave = 0, 0
  for tile in range(gl.program_id(0), tot, W):
    ai, ap = wave % 2, wave // 2 & 1
    mbarrier.wait(af.index(ai), ap ^ 1)
    out = acc.index(ai)
    for k in range(64):
      idx, ph = step % 4, step // 4 & 1
      mbarrier.wait(lr.index(idx), ph)
      bw.tcgen05_mma(ar.index(idx), br.index(idx).permute((1, 0)), out, use_acc=k != 0)
      bw.tcgen05_commit(lf.index(idx))
      step += 1
    bw.tcgen05_commit(ard.index(ai))
    wave += 1


if hasattr(bw, "get_tmem_reg_layout"):
  _get_tmem_reg_layout = bw.get_tmem_reg_layout

  @gluon.jit
  def _load_output(t):
    layout: gl.constexpr = _get_tmem_reg_layout(t.dtype, t.shape, t.layout, gl.num_warps())
    return t.load(layout).to(gl.float16)
else:
  @gluon.jit
  def _load_output(t):
    return t.load().to(gl.float16)


@gluon.jit
def _write_tiles(c, m, acc, af, ard, W, GR: gl.constexpr):
  tot = gl.cdiv(m, 128) * 16
  tmp = gl.allocate_shared_memory(gl.float16, [128, 64], c.layout)
  wave = 0
  for tile in range(gl.program_id(0), tot, W):
    r, col = _tile_origin(tile, m, GR)
    ai, ap = wave % 2, wave // 2 & 1
    mbarrier.wait(ard.index(ai), ap)
    slot = acc.index(ai)
    for seg in gl.static_range(4):
      vals = _load_output(slot.slice(seg * 64, 64))
      tma.store_wait(pendings=0)
      tmp.store(vals)
      if seg == 3:
        mbarrier.arrive(af.index(ai), count=1)
      fence_async_shared()
      tma.async_copy_shared_to_global(c, [r, col + seg * 64], tmp)
    wave += 1
  tma.store_wait(pendings=0)


@gluon.jit
def _matmul(a, b, c, GR: gl.constexpr):
  W = gl.num_programs(0)
  ar = gl.allocate_shared_memory(gl.float16, [4, 128, 64], a.layout)
  br = gl.allocate_shared_memory(gl.float16, [4, 256, 64], b.layout)
  lf = gl.allocate_shared_memory(gl.int64, [4, 1], mbarrier.MBarrierLayout())
  lr = gl.allocate_shared_memory(gl.int64, [4, 1], mbarrier.MBarrierLayout())
  af = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
  ard = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
  for i in gl.static_range(4):
    mbarrier.init(lf.index(i), count=1)
    mbarrier.init(lr.index(i), count=1)
  for i in gl.static_range(2):
    mbarrier.init(af.index(i), count=1)
    mbarrier.init(ard.index(i), count=1)
  acc = bw.allocate_tensor_memory(gl.float32, [2, 128, 256], bw.TensorMemoryLayout([128, 256], col_stride=1))
  gl.warp_specialize([
      (_write_tiles, (c, a.shape[0], acc, af, ard, W, GR)),
      (_read_tiles, (a, b, ar, br, lf, lr, W, GR)),
      (_multiply_tiles, (a.shape[0], ar, br, lf, lr, acc, af, ard, W)),
  ], [1, 1], [24, 32])


def _desc(t, rows, cols):
  s = [rows, cols]
  return GDesc.from_tensor(t, s, gl.NVMMASharedLayout.get_default_for(s, gl.float16))


def run(A, B, C):
  """Compute C = A @ B.T in FP16 with FP32 accumulation into pre-allocated C."""
  m = A.shape[0]
  if m == 0:
    return
  if any(not t.is_contiguous() or t.data_ptr() % 32 for t in (A, B, C)):
    _strided_gemm[(triton.cdiv(m, 32), 64)](A, B, C, m, *A.stride(), *B.stride(), *C.stride(), num_warps=4, num_stages=3)
  elif m == 1:
    _native(A, B, C, "gemv_256bit_8", 512, 1, False)
  elif m <= 8:
    _native(A, B, C, "mma_8_64_8_8_swap", 512, 1, True)
  elif m <= 16:
    _native(A, B, C, "mma_16_64_8_8_normal", 512, 1, True)
  elif m <= 64:
    _native(A, B, C, "mma_32_64_4_8_normal", 256, triton.cdiv(m, 32), True)
  elif m <= 128:
    _native(A, B, C, "mma_64_32_2_8_normal", 256, triton.cdiv(m, 64), True)
  elif m <= 256:
    _single_gemm[(triton.cdiv(m, 128), 128)](TensorDescriptor.from_tensor(A, [128, 64]), TensorDescriptor.from_tensor(B, [32, 64]), C, m, num_warps=4, num_stages=3)
  else:
    sms = int(torch.cuda.get_device_properties(A.device).multi_processor_count)
    w = min(triton.cdiv(m, 128) * 16, sms)
    _matmul[(w,)](_desc(A, 128, 64), _desc(B, 256, 64), _desc(C, 128, 64), 4 if m <= 1024 else 8, num_warps=4)
