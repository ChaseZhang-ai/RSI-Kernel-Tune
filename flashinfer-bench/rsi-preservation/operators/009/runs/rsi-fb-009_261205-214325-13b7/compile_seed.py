import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon import language as gl
from rsi_kernel_tune.triton_check import _import_kernel

seed = _import_kernel(Path('flashinfer-bench/rsi-preservation/operators/009/current/kernel.py'))
target = GPUTarget('cuda', 100, 32)


def compile_entry(name, signature, constants, warps, stages, *, gluon=False):
    source = (GluonASTSource if gluon else ASTSource)(
        getattr(seed, name), signature | dict.fromkeys(constants, 'constexpr'), constants
    )
    binary = triton.compile(source, target=target,
                            options={'num_warps': warps, 'num_stages': stages})
    ptx_target = next(line.strip() for line in binary.asm['ptx'].splitlines()
                      if line.strip().startswith('.target'))
    print(json.dumps(dict(entry=name, constants=constants, signature=signature, warps=warps,
                          stages=stages, target=ptx_target, shared_bytes=binary.metadata.shared)),
          flush=True)


ptr = dict.fromkeys('ABC', '*fp16')
for m, warps in ((1, 8), (2, 4)):
    compile_entry('_gemv', ptr, {'M': m}, warps, 3)
for tm, tn, tk, warps, stages in ((16, 16, 128, 2, 4), (32, 128, 64, 4, 3)):
    compile_entry('_pointer_gemm', ptr | dict.fromkeys('M AM AK BN BK CM CN'.split(), 'i32'),
                  dict(TM=tm, TN=tn, TK=tk), warps, stages)
for m in (16, 17, 34, 93, 172):
    tm, tn, tk, stages, swap, warps = seed._raster_config(m)
    compile_entry('_raster_gemm', dict(A=f'tensordesc<fp16[{tm}, {tk}]>',
                  B=f'tensordesc<fp16[{tn}, {tk}]>', C='*fp16', M='i32'),
                  dict(TM=tm, TN=tn, TK=tk, SWAP=swap), warps, stages)


def gluon_desc(rows, cols):
    layout = gl.NVMMASharedLayout.get_default_for([rows, cols], gl.float16)
    return f'tensordesc<fp16[{rows}, {cols}],{layout!r}>'


for bn, stages, part in ((128, 5, 64), (256, 4, 128), (256, 4, 32)):
    compile_entry('_persistent_tcgen', dict(A=gluon_desc(128, 64), B=gluon_desc(bn, 64),
                  C=gluon_desc(128, part)), dict(GROUP=4, BN=bn, STAGES=stages), 4, 3, gluon=True)
