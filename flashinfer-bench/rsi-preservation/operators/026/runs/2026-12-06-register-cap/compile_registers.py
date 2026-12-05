"""Report offline SM100a register and spill counts for a Triton RMSNorm large path."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--maxnreg', type=int)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('rmsnorm_026', args.source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    code = ASTSource(module._large, dict.fromkeys(('X', 'W', 'Y'), '*bf16'),
                     attrs={(i,): [['tt.divisibility', 16]] for i in range(3)})
    options = {'num_warps': 4, 'maxnreg': args.maxnreg}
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
    if args.maxnreg is not None:
        assert re.search(rf'\.maxnreg\s+{args.maxnreg}\b', ptx)
    print(json.dumps({
        'triton': triton.__version__,
        'sha256': sha256(args.source.read_bytes()).hexdigest(),
        'target': 'sm_100a',
        'maxnreg': args.maxnreg,
        'used_registers_per_thread': int(registers.group(1)),
        'stack_frame_bytes': frame,
        'spill_store_bytes': stores,
        'spill_load_bytes': loads,
        'shared_bytes': kernel.metadata.shared,
    }, indent=2))


if __name__ == '__main__':
    main()
