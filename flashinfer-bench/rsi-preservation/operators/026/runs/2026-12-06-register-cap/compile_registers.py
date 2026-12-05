"""Report offline SM100a register and spill counts for Triton RMSNorm."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
from io import StringIO
import json
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def compile_kernel(module, digest, maxnreg, span=None):
    signature = dict.fromkeys(('X', 'W', 'Y'), '*bf16')
    constants = {}
    if span is None:
        kernel = module._large
        warps = 4
    else:
        kernel = module._small
        warps = 16
        signature['SPAN'] = 'constexpr'
        constants['SPAN'] = span
    code = ASTSource(kernel, signature, constants,
                     attrs={(i,): [['tt.divisibility', 16]] for i in range(3)})
    options = {'num_warps': warps, 'maxnreg': maxnreg}
    output = StringIO()
    with redirect_stdout(output):
        kernel = triton.compile(code, target=GPUTarget('cuda', 100, 32), options=options)
    log = output.getvalue()
    registers = re.search(r'Used (\d+) registers', log)
    scratch = re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads', log)
    if not registers or not scratch:
        raise RuntimeError('Set TRITON_DUMP_PTXAS_LOG=1 and use a fresh TRITON_CACHE_DIR')
    frame, stores, loads = map(int, scratch.groups())
    ptx = kernel.asm['ptx']
    assert '.target sm_100a' in ptx and kernel.asm['cubin']
    if maxnreg is not None:
        assert re.search(rf'\.maxnreg\s+{maxnreg}\b', ptx)
    result = {
        'triton': triton.__version__,
        'sha256': digest,
        'target': 'sm_100a',
        'maxnreg': maxnreg,
        'used_registers_per_thread': int(registers.group(1)),
        'stack_frame_bytes': frame,
        'spill_store_bytes': stores,
        'spill_load_bytes': loads,
        'shared_bytes': kernel.metadata.shared,
    }
    if span is not None:
        result.update(span=span, barriers=len(re.findall(r'\bbar\.sync\b', ptx)),
                      global_load_instructions=ptx.count('ld.global'),
                      global_store_instructions=ptx.count('st.global'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--maxnreg', type=int)
    parser.add_argument('--small-span', action='append', type=int, default=[])
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('rmsnorm_026', args.source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    digest = sha256(args.source.read_bytes()).hexdigest()
    if args.small_span:
        result = [compile_kernel(module, digest, args.maxnreg, span) for span in args.small_span]
    else:
        result = compile_kernel(module, digest, args.maxnreg)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
