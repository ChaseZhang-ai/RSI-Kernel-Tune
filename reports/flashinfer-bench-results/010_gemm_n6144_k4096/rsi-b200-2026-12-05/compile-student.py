"""Compile the first student commit through Triton 3.5's normal CUDA backend."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.runtime.jit import create_function_from_signature


def import_source(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('candidate', type=Path)
parser.add_argument('workloads', type=Path)
args = parser.parse_args()
candidate = args.candidate
kernel = import_source('candidate_54d750a', candidate)
workload_path = args.workloads
workloads = [json.loads(line) for line in workload_path.read_text().splitlines()]
target = GPUTarget('cuda', 100, 32)
backend = make_backend(target)
jit = kernel._projection
bind = create_function_from_signature(jit.signature, jit.params, backend)
print(json.dumps({'triton': triton.__version__, 'arch': 'sm100',
                  'source_sha256':sha256(candidate.read_bytes()).hexdigest()}), flush=True)
for workload in workloads:
    m = workload['axes']['M']
    a = torch.empty((m, 4096), dtype=torch.float16, device='meta')
    b = torch.empty((6144, 4096), dtype=torch.float16, device='meta')
    c = torch.empty((m, 6144), dtype=torch.float16, device='meta')
    bm, bn, bk, warps, stages = kernel._CONFIGS[6144, 4096]
    signature_values = {"N": 6144} if "N" in jit.signature.parameters else {"MASK_ROWS": m % bm != 0}
    bound, specialization, kwargs = bind(
        a, b, c, m, *a.stride(), *b.stride(), *c.stride(),
        K=4096, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=warps, num_stages=stages, **signature_values,
    )
    options, signature, constants, attrs = jit._pack_args(backend, kwargs, bound, specialization, None)
    compiled = triton.compile(ASTSource(jit, signature, constants, attrs),
        target=target, options=vars(options))
    assert 'cubin' in compiled.asm
    print(json.dumps({'workload_uuid':workload['uuid'], 'm':m,
                      'shared_bytes':compiled.metadata.shared, 'warps':compiled.metadata.num_warps}), flush=True)
