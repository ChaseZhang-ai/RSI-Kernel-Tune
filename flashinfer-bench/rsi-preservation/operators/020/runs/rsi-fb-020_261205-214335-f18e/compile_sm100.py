"""Compile the seed's actual launch specializations without a CUDA device."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import JITFunction

from rsi_kernel_tune.triton_check import _import_kernel


POINTER_TYPES = {
    torch.float32: '*fp32',
    torch.bfloat16: '*bf16',
    torch.float8_e4m3fn: '*fp8e4nv',
    torch.int32: '*i32',
}


def capture_launches(source, problem):
    module = _import_kernel(source)
    definition = problem['definition']
    fixed_axes = {
        name: axis['value'] for name, axis in definition['axes'].items()
        if axis['type'] == 'const'
    }
    launches = {}
    workload_uuid = None

    def record_launch(fn, _grid):
        def record(*arguments, **keywords):
            launch_keywords = {name: value for name, value in keywords.items() if name in fn.arg_names}
            options = {name: value for name, value in keywords.items() if name not in fn.arg_names}
            bound = fn.signature.bind(*arguments, **launch_keywords)
            bound.apply_defaults()
            signature = {}
            constants = {}
            attributes = {}
            for param in fn.params:
                name = param.name
                arg = bound.arguments[name]
                if param.is_constexpr:
                    signature[name] = 'constexpr'
                    constants[name] = arg
                elif isinstance(arg, torch.Tensor):
                    signature[name] = POINTER_TYPES[arg.dtype]
                    attributes[(param.num,)] = [['tt.divisibility', 16]]
                elif isinstance(arg, float):
                    signature[name] = 'fp32'
                elif isinstance(arg, int):
                    signature[name] = 'i32'
                    if arg % 16 == 0:
                        attributes[(param.num,)] = [['tt.divisibility', 16]]
                else:
                    raise TypeError(f'Unknown argument type for {name}: {type(arg)}')
            spec = (fn.__name__, signature, constants, options, list(attributes.items()))
            key = json.dumps(spec, sort_keys=True)
            if key not in launches:
                launches[key] = (fn, signature, constants, options, attributes, [])
            launches[key][-1].append(workload_uuid)
        return record

    with (
        patch.object(JITFunction, '__getitem__', record_launch),
        patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(multi_processor_count=148)),
        patch.dict('os.environ', {'FK_TARGET_SMS': '148'}),
    ):
        for entry in problem['group']:
            workload = entry['workload']
            workload_uuid = workload['uuid']
            axes = fixed_axes | workload['axes']
            arguments = []
            for name, arg in (definition['inputs'] | definition['outputs']).items():
                if arg['shape'] is None:
                    arguments.append(workload['inputs'][name]['value'])
                    continue
                shape = [axes[dimension] if isinstance(dimension, str) else dimension for dimension in arg['shape']]
                arguments.append(torch.empty(shape, dtype=getattr(torch, arg['dtype']), device='meta'))
            module.run(*arguments)
    return launches.values()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('problem', type=Path)
    args = parser.parse_args()
    problem = json.loads(args.problem.read_text())
    results = []
    for fn, signature, constants, options, attributes, workloads in capture_launches(args.source, problem):
        row = {'kernel': fn.__name__, 'constexprs': constants, 'options': options, 'workloads': workloads}
        try:
            compiled = triton.compile(
                ASTSource(fn, signature, constants, attributes),
                target=GPUTarget('cuda', 100, 32),
                options=options,
            )
            row.update(status='compiled', shared_bytes=compiled.metadata.shared, ptx_bytes=len(compiled.asm['ptx']))
        except Exception as exc:
            row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        results.append(row)
    print(json.dumps({
        'target': 'sm100', 'triton': triton.__version__,
        'candidate_sha256': hashlib.sha256(args.source.read_bytes()).hexdigest(),
        'results': results,
    }, indent=2))
    return int(any(result['status'] != 'compiled' for result in results))


if __name__ == '__main__':
    raise SystemExit(main())
