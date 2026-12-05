"""Compile archived MLA prefill specializations without launching a GPU kernel."""

import argparse
import ast
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDAOptions
from triton.compiler import ASTSource
from triton.runtime.jit import JITFunction


class TensorArgument:
    def __init__(self, dtype, count=0, shape=()):
        self.dtype = dtype
        self.count = count
        self.shape = shape
        self.device = 'cuda:0'

    def size(self, axis):
        assert axis == 0
        return self.count

    def numel(self):
        return self.count


class KernelLaunch:
    def __init__(self, kernel, cases):
        self.kernel = kernel
        self.cases = cases

    def __getitem__(self, grid):
        return self.record

    def record(self, *args, num_warps, num_stages=CUDAOptions().num_stages, **kwargs):
        arguments = inspect.signature(self.kernel.fn).bind(*args, **kwargs)
        arguments.apply_defaults()
        constant_names = {self.kernel.arg_names[i] for i in self.kernel.constexprs}
        signature = {}
        constants = {}
        attributes = {}
        for i, (name, value) in enumerate(arguments.arguments.items()):
            if name in constant_names:
                signature[name] = 'constexpr'
                constants[name] = value
            elif isinstance(value, TensorArgument):
                signature[name] = '*' + value.dtype
                attributes[(i,)] = [['tt.divisibility', 16]]
            elif isinstance(value, int):
                signature[name] = 'i32'
            elif isinstance(value, float):
                signature[name] = 'fp32'
            else:
                raise TypeError(f'Unsupported launch argument {name}: {type(value).__name__}')
        key = (self.kernel.__name__, tuple(signature.items()), tuple(constants.items()),
               num_warps, num_stages)
        self.cases[key] = (self.kernel, attributes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kernel', type=Path)
    parser.add_argument('workloads', type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('archived_mla_prefill', args.kernel)
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    candidate.os = SimpleNamespace(getenv=lambda _: None, environ={})
    candidate.torch = SimpleNamespace(
        cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(multi_processor_count=148)),
        empty=lambda shape, *, device, dtype: TensorArgument(dtype),
        float32='fp32',
    )
    cases = {}
    run_source = ast.parse(inspect.getsource(candidate.run))
    launch_names = dict.fromkeys(
        node.value.id for node in ast.walk(run_source)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
        and isinstance(getattr(candidate, node.value.id, None), JITFunction)
    )
    for name in launch_names:
        kernel = getattr(candidate, name)
        setattr(candidate, name, KernelLaunch(kernel, cases))
    records = [json.loads(line) for line in args.workloads.read_text().splitlines() if line]
    for record in records:
        workload = record.get('workload', record)
        axes = workload['axes']
        candidate.run(
            TensorArgument('bf16', axes['total_q'], (axes['total_q'], 16, 512)),
            TensorArgument('bf16', axes['total_q'], (axes['total_q'], 16, 64)),
            TensorArgument('bf16'), TensorArgument('bf16'),
            TensorArgument('i32', axes['len_indptr']), TensorArgument('i32'),
            TensorArgument('i32', axes['num_kv_indices']), workload['inputs']['sm_scale']['value'],
            TensorArgument('bf16'), TensorArgument('fp32'),
        )
    if not cases:
        raise ValueError('No Triton launches were captured from run()')
    failures = 0
    for (name, signature, constants, warps, stages), (kernel, attrs) in cases.items():
        source = ASTSource(kernel, dict(signature), dict(constants), attrs=attrs)
        result = {'kernel': name, 'constants': dict(constants), 'warps': warps, 'stages': stages}
        try:
            compiled = triton.compile(source, target=GPUTarget('cuda', 100, 32),
                                      options={'num_warps': warps, 'num_stages': stages})
            if not compiled.asm['cubin'].startswith(b'\x7fELF'):
                raise ValueError('compiler emitted no ELF cubin')
            result['shared_bytes'] = compiled.metadata.shared
        except Exception as error:
            failures += 1
            message = str(error).replace(str(args.kernel.resolve()), args.kernel.name)
            result['error'] = f'{type(error).__name__}: {message}'
        print(json.dumps(result), flush=True)
    print(json.dumps({'workloads': len(records), 'specializations': len(cases), 'arch': 'sm100',
                      'triton': triton.__version__, 'failures': failures}), flush=True)
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
