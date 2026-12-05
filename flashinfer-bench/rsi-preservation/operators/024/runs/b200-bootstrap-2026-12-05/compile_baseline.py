"""Cross-compile the archived RMSNorm baseline without initializing a GPU."""

import hashlib
import importlib.util
import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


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
    binary = triton.compile(
        ASTSource(function, signature, constants),
        target=GPUTarget("cuda", 100, 32),
        options=dict(num_warps=warps, num_stages=1, enable_fp_fusion=False),
    )
    results.append(dict(case=name, cubin_bytes=len(binary.asm["cubin"])))

print(json.dumps(dict(
    arch="sm100",
    triton=triton.__version__,
    sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    results=results,
), indent=2))
