import importlib.util
from pathlib import Path
import sys

import triton


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


operator = Path('flashinfer-bench/rsi-preservation/operators/007')
candidate = import_file('kernel', Path(sys.argv[1]).resolve())
probe = import_file('m0_smoke', operator / 'runs/rsi-fb-007_261127-053600-cf1f/workspace/notes/m0_smoke.py')
probe.ROOT = Path('tasks/sol-rsi-fb-007/leaderboard/card').resolve()
probe.kernel = candidate
if triton.__version__ == '3.5.0':
    # The archived handoff parser is specific to the stock 3.6 TTGIR syntax.
    probe.check_handoffs = lambda compiled, args: None
workloads = probe.cases()
print(f'Triton {triton.__version__}', flush=True)
compiled = probe.compile_b200(workloads, 148)
print(f'{len(compiled)} SM100 specializations for {len(workloads)} dispatch checks', flush=True)
