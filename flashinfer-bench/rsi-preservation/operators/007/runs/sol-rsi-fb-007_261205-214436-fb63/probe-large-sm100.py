"""Compile large-M GEMM variants, optionally taking a candidate path."""

import csv
import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import make_backend
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.jit import create_function_from_signature


operator = Path('flashinfer-bench/rsi-preservation/operators/007').resolve()
seed_hash = 'da0ac8c54d05b693fe86d37cf2f4ef2e09d1e08b76aadc5b81f5c4589fce8eda'
default_seed_file = operator / 'submissions' / seed_hash / 'submission.py'
seed_file = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else default_seed_file
spec = importlib.util.spec_from_file_location('kernel', seed_file)
seed = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = seed
spec.loader.exec_module(seed)

archived_probe = operator / 'runs/rsi-fb-007_261127-053600-cf1f/workspace/notes/m0_smoke.py'
spec = importlib.util.spec_from_file_location('archived_probe', archived_probe)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

target = GPUTarget('cuda', 100, 32)
backend = make_backend(target)
binder = create_function_from_signature(seed._matmul.signature, seed._matmul.params, backend)

out = csv.writer(sys.stdout, lineterminator='\n')
out.writerow(('M', 'case', 'tiles', 'workers', 'shared_total_B', 'tmem_columns',
              'threads', 'registers_per_thread', 'cta_per_sm_upper_bound',
              'stack_B', 'local_B', 'status'))

for m in (972, 2053, 2379, 8192):
    a, b, c = (probe.TensorSpec(rows, False) for rows in (m, 4096, m))
    tm, tn, tk = 128, 256, 64
    args_head = (seed._desc(a, tm, tk), seed._desc(b, tn, tk), seed._desc(c, tm, 32), c, m)
    groups = 4 if m > 1024 else 1
    tiles = triton.cdiv(m, tm) * (4096 // tn)
    cases = [('seed', 4, 2, 148, 4, None), ('2x1-grid148', 2, 1, 148, 4, None),
             ('2x1-grid296', 2, 1, 296, 4, None)]
    if tiles > 148:
        cases.extend([('2x1-maxnreg128-grid148', 2, 1, 148, 4, 128),
                      ('2x1-maxnreg128-grid296', 2, 1, 296, 4, 128)])
    if m == 8192:
        cases.append(('2x1-warps2', 2, 1, 296, 2, None))
    for label, stages, slots, sm_cap, num_warps, maxnreg in cases:
        workers = min(tiles, sm_cap)
        args = (*args_head, tm, tn, tk, stages, workers, False, slots, groups, 32)
        kwargs = {'num_warps': num_warps}
        if maxnreg is not None:
            kwargs['maxnreg'] = maxnreg
        bound, specialized, options = binder(*args, **kwargs)
        options, signature, constants, attrs = seed._matmul._pack_args(
            backend, kwargs, bound, specialized, options)
        source = GluonASTSource(seed._matmul, signature, constants, attrs)
        try:
            compiled = triton.compile(source, target=target, options=vars(options))
        except triton.CompilationError as error:
            print(error, file=sys.stderr)
            out.writerow((m, label, tiles, workers, '', '', '', '', '', '', '',
                          'compiler rejected specialization'))
            continue
        if triton.__version__ != '3.5.0':
            probe.check_handoffs(compiled, args)
        shared, tmem, threads, regs, residency = probe.resources(compiled)
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'output.cubin'
            binary.write_bytes(compiled.kernel)
            report = subprocess.check_output(['cuobjdump', '--dump-resource-usage', str(binary)],
                                             text=True)
        stack, local = re.search(r'\bSTACK:(\d+)\b.*\bLOCAL:(\d+)\b', report).groups()
        out.writerow((m, label, tiles, workers, shared, tmem, threads, regs, residency,
                      stack, local, 'compiled'))
        sys.stdout.flush()
