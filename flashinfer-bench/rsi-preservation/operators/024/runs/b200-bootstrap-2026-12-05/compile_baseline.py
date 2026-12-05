"""Cross-compile the archived RMSNorm baseline without initializing a GPU."""

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cuobjdump", metavar="PATH",
                    help="model dense JIT alignment and collect resource and SASS data")
args = parser.parse_args()


def inspect_cubin(cubin, cuobjdump):
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "rmsnorm.cubin"
        binary.write_bytes(cubin)
        resources = subprocess.check_output([cuobjdump, "--dump-resource-usage", binary], text=True)
        assembly = subprocess.check_output([cuobjdump, "--dump-sass", binary], text=True)

    registers = int(re.search(r"\bREG:(\d+)", resources).group(1))
    opcodes = re.findall(r"^\s*/\*[a-fA-F0-9]+\*/\s+(?:@!?\w+\s+)?([A-Z][.A-Z0-9]+)",
                         assembly, re.MULTILINE)
    counts = Counter(op for op in opcodes if op.startswith(("LDG", "STG", "SHFL", "BAR", "FFMA2")))
    return registers, dict(sorted(counts.items()))


source = Path(__file__).resolve().parents[2] / "current" / "kernel.py"
spec = importlib.util.spec_from_file_location("rmsnorm024", source)
kernel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernel)

pointers = dict.fromkeys(("X", "W", "Y"), "*bf16")
cases = []
for shards, warps in ((4, 8), (4, 4), (2, 4), (1, 4)):
    input_col, weight_col, output_col = (2, 3, 4) if shards == 1 else (1, 1, 1)
    constants = dict(X_COL=input_col, W_COL=weight_col, Y_COL=output_col,
                     SHARDS=shards, HIDDEN=2048)
    signature = dict(pointers, X_ROW="i32", Y_ROW="i32",
                     **dict.fromkeys(constants, "constexpr"))
    cases.append((f"rows-shards{shards}-warps{warps}", kernel._rms_rows,
                  signature, constants, warps))

for even_tile in (True, False):
    constants = dict(ROWS=2, HIDDEN=2048, EVEN_TILE=even_tile)
    signature = dict(pointers, batch="i32", **dict.fromkeys(constants, "constexpr"))
    cases.append((f"stream-even-{even_tile}", kernel._rms_stream,
                  signature, constants, 8))

results = []
for name, function, signature, constants, warps in cases:
    attrs = {}
    if args.cuobjdump and name != "rows-shards1-warps4":
        # The dense row stride is divisible by 16 elements. The allocator-aligned
        # pointer arguments also receive Triton's divisibility attribute at runtime.
        aligned_args = range(5) if function is kernel._rms_rows else range(3)
        attrs = {(i,): [["tt.divisibility", 16]] for i in aligned_args}
    binary = triton.compile(
        ASTSource(function, signature, constants, attrs),
        target=GPUTarget("cuda", 100, 32),
        options=dict(num_warps=warps, num_stages=1, enable_fp_fusion=False),
    )
    cubin = binary.asm["cubin"]
    record = dict(case=name, cubin_bytes=len(cubin))
    if args.cuobjdump:
        registers, op_counts = inspect_cubin(cubin, args.cuobjdump)
        record.update(warps=warps, registers=registers,
                      triton_smem_bytes=binary.metadata.shared, op_counts=op_counts)
    results.append(record)

print(json.dumps(dict(
    arch="sm100",
    triton=triton.__version__,
    sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    results=results,
), indent=2))
