"""Cross-compile every dispatch configuration of the preserved Gluon seed."""

import importlib.util
import sys
from itertools import product
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource


def main(path: Path) -> None:
    spec = importlib.util.spec_from_file_location("rmsnorm_h128_seed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    dispatch = ((4, 2, 16), (8, 4, 16), (32, 2, 8), (16, 4, 8))
    signature = {"X": "*bf16", "W": "*bf16", "Y": "*bf16", "batch": "i32"}
    for (rows, warps, vector), full, aligned in product(dispatch, (False, True), (False, True)):
        values = {"ROWS": rows, "WARPS": warps, "VECTOR": vector, "FULL": full}
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)} if aligned else {}
        source = GluonASTSource(module._rmsnorm, signature, values, attrs)
        kernel = triton.compile(
            source, target=GPUTarget("cuda", 100, 32), options={"num_warps": warps}
        )
        print(rows, warps, vector, full, aligned, len(kernel.asm["cubin"]))
    print(f"Triton {triton.__version__}, SM100, 16 variants compiled")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
