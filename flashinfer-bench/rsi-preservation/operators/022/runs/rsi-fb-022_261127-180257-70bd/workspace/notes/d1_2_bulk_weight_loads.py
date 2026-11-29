"""Check whether bulk RMSNorm repeats a same-lane weight load in the cubin."""

import inspect
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["TRITON_DISABLE_LINE_INFO"] = "0"

import torch
import triton
from kernel import _FEATURES, _ROW_CONFIGS, _rmsnorm


def weight_loads(compiled, cubin):
    source_lines, first_line = inspect.getsourcelines(_rmsnorm.fn)
    weight_line = next(
        first_line + i
        for i, line in enumerate(source_lines)
        if "tl.load(weight_ptr" in line
    )
    ptx_loads = Counter()
    is_weight_line = False
    for line in compiled.asm["ptx"].splitlines():
        if line.lstrip().startswith(".loc"):
            is_weight_line = f"kernel.py:{weight_line}:" in line
        if is_weight_line and "ld.global.v4.b32" in line:
            ptx_loads[line.split("[", 1)[1].split("]", 1)[0].strip()] += 1

    cubin.write_bytes(compiled.asm["cubin"])
    sass = subprocess.check_output(["nvdisasm", "-g", str(cubin)], text=True)
    is_weight_line = False
    sass_loads = []
    for line in sass.splitlines():
        if line.lstrip().startswith("//## File"):
            is_weight_line = bool(re.search(rf'/kernel\.py", line {weight_line}$', line))
        if is_weight_line and re.search(r"\bLDG\.", line):
            sass_loads.append(line.split("*/", 1)[1].strip())
    return ptx_loads, sass_loads


def main():
    _, rows, warps, stages = _ROW_CONFIGS[-1]
    weight = torch.ones(_FEATURES, dtype=torch.bfloat16, device="cuda")
    passed = True
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        cubin = Path(scratch) / "bulk.cubin"
        for batch in (14520, 14521, 11949):
            inputs = torch.ones((batch, _FEATURES), dtype=torch.bfloat16, device="cuda")
            output = torch.empty_like(inputs)
            grid = triton.cdiv(batch, rows)
            compiled = _rmsnorm[(grid,)](
                inputs, weight, output, batch,
                ROWS=rows, FEATURES=_FEATURES, HAS_TAIL=batch % rows != 0,
                num_warps=warps, num_stages=stages,
            )
            torch.cuda.synchronize()
            ptx_loads, sass_loads = weight_loads(compiled, cubin)
            layouts = [
                line for line in compiled.asm["ttgir"].splitlines()
                if line.startswith("#blocked = ")
            ]
            print(
                f"batch={batch} grid={grid} warps={warps} shared={compiled.metadata.shared} "
                f"registers={compiled.n_regs} spills={compiled.n_spills}\n"
                f"layout={layouts} ptx_weight_addresses={dict(ptx_loads)}\n"
                f"sass_weight_loads={sass_loads}",
                file=sys.stderr,
            )
            # The layout assigns two rows to each warp. For each 256-feature
            # part, one unpredicated 128-bit load covers eight BF16 weights per lane.
            passed &= (
                len(layouts) == 1
                and "sizePerThread = [1, 1, 8]" in layouts[0]
                and "threadsPerWarp = [1, 1, 32]" in layouts[0]
                and "warpsPerCTA = [4, 1, 1]" in layouts[0]
                and sorted(ptx_loads.values()) == [2, 2]
                and len(sass_loads) == 2
                and all(load.startswith("LDG.E.128 ") for load in sass_loads)
                and compiled.metadata.shared == 0
                and compiled.n_spills == 0
            )

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
