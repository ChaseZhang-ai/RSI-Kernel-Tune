"""Check the three single-sequence KV buckets on SM100 without running a GPU."""
import argparse
import importlib.util
import json
from pathlib import Path

import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile
from triton.runtime.jit import mangle_type


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kernel', type=Path)
    path = parser.parse_args().kernel
    spec = importlib.util.spec_from_file_location('operator016', path)
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    fn = kernel._single_sequence
    target = GPUTarget('cuda', 100, 32)
    pure_cases = ((23, 9, 16), (21, 17, 32), (35, 57, 64))
    results = []
    for nq, nk, bucket in pure_cases:
        for strided in (False, True):
            bf16 = dict(dtype=torch.bfloat16, device='meta')
            q = torch.empty((nq, 32, 128), **bf16)
            k = torch.empty((nk, 4, 128), **bf16)
            v = torch.empty_like(k)
            output = torch.empty_like(q)
            lse = torch.empty((nq, 32), dtype=torch.float32, device='meta')
            if strided:
                q = torch.empty((nq, 32, 256), **bf16)[..., ::2]
                k = torch.empty((nk, 4, 384), **bf16)[..., ::3]
                v = torch.empty((4, nk, 128), **bf16).transpose(0, 1)
                output = torch.empty((nq, 128, 32), **bf16).transpose(1, 2)
                lse = torch.empty((32, nq), dtype=torch.float32, device='meta').transpose(0, 1)
            args = (q, k, v, output, lse)
            strides = tuple(stride for array in args for stride in array.stride())
            positions = (*args, 0.1274825, strides, nq, nk, 2, bucket)
            signature, constants, attrs = {}, {}, {}
            for i, (name, value) in enumerate(zip(fn.arg_names, positions, strict=True)):
                if i in fn.constexprs:
                    signature[name] = 'constexpr'
                    constants[name] = value
                else:
                    signature[name] = mangle_type(value)
                    if isinstance(value, torch.Tensor):
                        attrs[(i,)] = [['tt.divisibility', 16]]
            binary = compile(ASTSource(fn, signature, constants, attrs), target=target,
                             options={'num_warps': 4, 'num_stages': 1})
            instructions = binary.asm['ptx'].count('mma.sync.aligned')
            assert instructions > 0, (bucket, strided, 'expected HMMA instructions')
            results.append({'query_tokens': nq, 'kv_tokens': nk, 'bucket': bucket,
                            'strided': strided, 'hmma_sites': instructions,
                            'shared_bytes': binary.metadata.shared})
    print(json.dumps({'arch': 'sm100', 'checks': results}, indent=2))


if __name__ == '__main__':
    main()
