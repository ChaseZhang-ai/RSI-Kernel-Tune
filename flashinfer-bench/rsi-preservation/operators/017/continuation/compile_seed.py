#!/usr/bin/env python3
"""Cross-compile the archived 017 seed's card launches without a CUDA device."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


SIGNATURE_TYPES = {torch.bfloat16: '*bf16', torch.float32: '*fp32', torch.int32: '*i32'}


class LaunchCapture:
    def __init__(self, kernel):
        self.kernel = kernel
        self.workload = None
        self.results = {}

    def __getitem__(self, grid):
        return self.compile

    def compile(self, *args, **options):
        signature = {}
        constants = {}
        attributes = {}
        for index, (name, value) in enumerate(zip(self.kernel.arg_names, args, strict=True)):
            if index in self.kernel.constexprs:
                signature[name] = 'constexpr'
                constants[name] = value
            elif isinstance(value, torch.Tensor):
                signature[name] = SIGNATURE_TYPES[value.dtype]
                # The SOL allocator presents at least 16-byte aligned bases.
                attributes[(index,)] = [['tt.divisibility', 16]]
            elif isinstance(value, float):
                signature[name] = 'fp32'
            else:
                raise TypeError(f'Unsupported launch parameter {name}: {value!r}')

        key = tuple(constants.items()), tuple(options.items())
        if key not in self.results:
            source = ASTSource(self.kernel, signature, constants, attributes)
            binary = triton.compile(source, target=GPUTarget('cuda', 100, 32), options=options)
            if not binary.asm['cubin'].startswith(b'\x7fELF'):
                raise ValueError(f'{self.kernel.__name__} did not produce a CUDA ELF')
            self.results[key] = {
                'kernel': binary.metadata.name,
                'shared_bytes': binary.metadata.shared,
                'workloads': [],
            }
        self.results[key]['workloads'].append(self.workload)


def card_arguments(workload):
    axes = workload['axes']
    queries, keys = axes['total_q'], axes['total_kv']
    offsets = (axes['len_indptr'],)
    q_shape = (queries, 32, 128)
    kv_shape = (keys, 8, 128)
    inputs = [(q_shape, torch.bfloat16), (kv_shape, torch.bfloat16), (kv_shape, torch.bfloat16),
              (offsets, torch.int32), (offsets, torch.int32)]
    outputs = [(q_shape, torch.bfloat16), ((queries, 32), torch.float32)]
    scale = workload['inputs']['sm_scale']['value']
    return (
        *(torch.empty(shape, dtype=dtype, device='meta') for shape, dtype in inputs),
        scale,
        *(torch.empty(shape, dtype=dtype, device='meta') for shape, dtype in outputs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kernel', type=Path, help='archived operator 017 seed')
    parser.add_argument('problem', type=Path, help='generated leaderboard problem.json')
    args = parser.parse_args()

    problem = json.loads(args.problem.read_text())
    if problem['definition']['name'] != '017_gqa_ragged_prefill_causal_h32_kv8_d128':
        parser.error('expected the operator 017 card')
    source = importlib.util.spec_from_file_location('operator_017_seed', args.kernel)
    kernel = importlib.util.module_from_spec(source)
    source.loader.exec_module(kernel)
    launches = []
    for name in ('_single', '_simt_short', '_short', '_ragged'):
        launch = LaunchCapture(getattr(kernel, name))
        setattr(kernel, name, launch)
        launches.append(launch)
    for entry in problem['group']:
        for launch in launches:
            launch.workload = entry['name']
        kernel.run(*card_arguments(entry['workload']))

    specializations = [result for launch in launches for result in launch.results.values()]
    covered = sorted(name for result in specializations for name in result['workloads'])
    if covered != sorted(entry['name'] for entry in problem['group']):
        raise ValueError('Expected exactly one captured launch for each workload')
    specializations.sort(key=lambda result: int(result['workloads'][0][2:]))
    print(json.dumps({
        'source_sha256': hashlib.sha256(args.kernel.read_bytes()).hexdigest(),
        'triton': triton.__version__,
        'torch': torch.__version__,
        'arch': 'sm100',
        'specializations': specializations,
    }, indent=2))


if __name__ == '__main__':
    main()
