"""Compile operator 016's dispatch specializations without loading a CUDA driver."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.jit import mangle_type

TARGET = GPUTarget('cuda', 100, 32)


class CompileLaunch:
    def __init__(self, fn, records):
        self.fn = fn
        self.records = records
        self.compiled = {}

    def __getitem__(self, grid):
        def compile_only(*args, **options):
            types, constexprs, attrs = {}, {}, {}
            for index, (name, value) in enumerate(zip(self.fn.arg_names, args, strict=True)):
                if index in self.fn.constexprs:
                    types[name] = 'constexpr'
                    constexprs[name] = value
                else:
                    types[name] = mangle_type(value)
                    if isinstance(value, torch.Tensor):
                        attrs[(index,)] = [['tt.divisibility', 16]]
            source_type = GluonASTSource if self.fn.is_gluon() else ASTSource
            source = source_type(self.fn, types, constexprs, attrs)
            key = repr((types, constexprs, attrs, sorted(options.items())))
            if key not in self.compiled:
                try:
                    binary = triton.compile(source, target=TARGET, options=options)
                except Exception as error:
                    while error.__cause__ is not None:
                        error = error.__cause__
                    self.compiled[key] = dict(status='failed', error=str(error).splitlines()[-1])
                else:
                    self.compiled[key] = dict(status='compiled', hash=binary.hash,
                                              shared_bytes=binary.metadata.shared,
                                              cubin_bytes=len(binary.asm['cubin']))
            self.records.append(dict(kernel=self.fn.__name__, grid=grid, **self.compiled[key]))
        return compile_only


def main():
    source, problem = map(Path, sys.argv[1:])
    spec = importlib.util.spec_from_file_location('operator016', source)
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    workloads = json.loads(problem.read_text())['group']
    records = []
    for name in ('_one_key', '_tiny', '_single_sequence', '_packed', '_gluon_long'):
        setattr(kernel, name, CompileLaunch(getattr(kernel, name), records))
    hardware = SimpleNamespace(major=10, minor=0, shared_memory_per_block_optin=227 * 1024)
    with patch.object(torch.cuda, 'get_device_properties', return_value=hardware):
        for row in workloads:
            workload = row['workload']
            nq, nk, indptr = (workload['axes'][k] for k in ('total_q','total_kv','len_indptr'))
            q = torch.empty((nq, 32, 128), dtype=torch.bfloat16, device='meta')
            k = torch.empty((nk, 4, 128), dtype=torch.bfloat16, device='meta')
            v = torch.empty_like(k)
            offsets = torch.empty((indptr,), dtype=torch.int32, device='meta')
            output = torch.empty_like(q)
            lse = torch.empty((nq, 32), dtype=torch.float32, device='meta')
            scale = workload['inputs']['sm_scale']['value']
            kernel.run(q, k, v, offsets, offsets, scale, output, lse)
            records[-1].update(workload=row['index'], layout='contiguous')
            if nq >= 512:
                strided_q = torch.empty((nq, 32, 256), dtype=torch.bfloat16, device='meta')[..., ::2]
                kernel.run(strided_q, k, v, offsets, offsets, scale, output, lse)
                records[-1].update(workload=row['index'], layout='strided_q')
    print(json.dumps({'triton':triton.__version__, 'target':'sm100', 'results':records}, indent=2))


if __name__ == '__main__':
    main()
