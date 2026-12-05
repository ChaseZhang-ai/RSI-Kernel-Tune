"""Check production-shaped short attention lowering without a CUDA device."""
import json
from pathlib import Path
import re

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile
from triton.runtime.jit import mangle_type

from baseline import _single_sequence as baseline
from kernel import _single_sequence as candidate


def build(fn, nq, nk, width, strided):
    bf16 = dict(dtype=torch.bfloat16, device="meta")
    q = torch.empty((nq, 32, 256 if strided else 128), **bf16)[..., ::2 if strided else 1]
    k = torch.empty((nk, 4, 384 if strided else 128), **bf16)[..., ::3 if strided else 1]
    v = torch.empty((4, nk, 128), **bf16).transpose(0, 1) if strided else torch.empty_like(k)
    o = torch.empty((nq, 128, 32), **bf16).transpose(1, 2) if strided else torch.empty_like(q)
    l = (torch.empty((32, nq), dtype=torch.float32, device="meta").T if strided
         else torch.empty((nq, 32), dtype=torch.float32, device="meta"))
    arrays = (q, k, v, o, l)
    strides = tuple(stride for array in arrays for stride in array.stride())
    args = (*arrays, 0.1274825, strides, nq, nk, 16, width)
    sig, const, attrs = {}, {}, {}
    for i, (name, value) in enumerate(zip(fn.arg_names, args, strict=True)):
        if i in fn.constexprs:
            sig[name] = "constexpr"
            const[name] = value
        else:
            sig[name] = mangle_type(value)
            if isinstance(value, torch.Tensor):
                attrs[(i,)] = [["tt.divisibility", 16]]
    return compile(ASTSource(fn, sig, const, attrs), target=GPUTarget("cuda", 100, 32),
                   options={"num_warps": 4, "num_stages": 1})


def report(binary, path_widths):
    ttir = binary.asm["ttir"]
    ptx = binary.asm["ptx"]
    qk_widths = [int(width) for width in re.findall(
        r"tt\.dot [^\n]+ : tensor<16x128xbf16> \* tensor<128x(\d+)xbf16>", ttir)]
    pv_widths = [int(width) for width in re.findall(
        r"tt\.dot [^\n]+ : tensor<16x(\d+)xbf16> \* tensor<\d+x128xbf16>", ttir)]
    assert sorted(qk_widths) == sorted(pv_widths) == path_widths, (qk_widths, pv_widths)
    branches = len(re.findall(r"@!?%p\d+\s+bra\b", ptx))
    assert branches >= len(path_widths) - 1
    hmma = ptx.count("mma.sync.aligned")
    assert hmma > 0
    return dict(widths=path_widths, ptx_conditional_branches=branches, ptx_hmma_sites=hmma,
                shared_bytes=binary.metadata.shared, cubin_bytes=len(binary.asm["cubin"]))


results = []
for nq, nk, width, strided, widths in [
    (34, 34, 64, False, [16, 32, 64]),
    (34, 34, 64, True, [16, 32, 64]),
    (34, 40, 64, True, [32, 64]),
    (35, 57, 64, True, [64]),
    (23, 16, 16, True, [16]),
    (37, 32, 32, True, [32]),
]:
    control = build(baseline, nq, nk, width, strided)
    trial = build(candidate, nq, nk, width, strided)
    results.append(dict(nq=nq, nk=nk, strided=strided,
                        control=report(control, [width]), candidate=report(trial, widths)))
print(json.dumps(dict(triton=triton.__version__, cases=results), indent=2))
