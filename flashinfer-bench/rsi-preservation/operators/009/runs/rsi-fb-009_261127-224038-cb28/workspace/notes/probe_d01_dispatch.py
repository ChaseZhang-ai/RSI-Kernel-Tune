"""Qualify the exact candidate's launch routing with one fresh process per shape."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
REPRODUCTION_ORDER = [6, 13, 9, 20, 11]
K = 2048
N = 5120


def check_workload(index, rows, uuid, case):
    from contextlib import ExitStack
    from unittest.mock import patch

    import torch
    import triton
    from triton.backends.compiler import GPUTarget

    sys.path.insert(0, str(ROOT))
    import kernel

    def shifted(r, c, shift, col_stride=1, row_padding=0):
        stride = c * col_stride + row_padding
        size = shift + (r - 1) * stride + (c - 1) * col_stride + 1
        storage = torch.empty(size, device="cuda", dtype=torch.float16)
        return storage.as_strided((r, c), (stride, col_stride), shift)

    def capture(fn, original):
        def run(*args, **kwargs):
            result = original(*args, **kwargs)
            if not kwargs["warmup"]:
                options = {k: kwargs[k] for k in ("num_warps", "num_stages") if k in kwargs}
                launches.append((fn.__name__, kwargs["grid"], options, result))
            return result
        return run

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    stream = torch.cuda.Stream()
    launches = []
    with torch.cuda.stream(stream), ExitStack() as stack:
        a = shifted(rows, K, (index + 1) * 128)
        b = shifted(N, K, (index + 2) * 128)
        c = shifted(rows, N, (index + 3) * 128)
        if case == "strided":
            a = shifted(rows, K, 128, 2, 1)
            b = shifted(N, K, 256, 2, 1)
            c = shifted(rows, N, 384, 2, 3)
        elif case == "misaligned":
            c = shifted(rows, N, 385)

        if case == "aligned":
            a.normal_()
            b.normal_()
        else:
            a.zero_()
            b.zero_()
            c.fill_(float("nan"))
            a_values = (torch.arange(rows, device="cuda") % 7 - 3).to(torch.float16)
            b_values = (torch.arange(N, device="cuda") % 9 - 4).to(torch.float16)
            a[:, -1] = a_values
            b[:, -1] = b_values

        for name in ("_gemv", "_pointer_gemm", "_raster_gemm", "_persistent_tcgen"):
            fn = getattr(kernel, name)
            if fn is not None:
                stack.enter_context(patch.object(fn, "run", new=capture(fn, fn.run)))

        stream.synchronize()
        kernel.run(a, b, c)
        stream.synchronize()

        if case != "aligned" or 2 < rows <= 8:
            expected = "_pointer_gemm"
        elif rows <= 2:
            expected = "_gemv"
        elif rows <= 192:
            expected = "_raster_gemm"
        else:
            expected = "_persistent_tcgen"

        assert len(launches) == 1, f"expected one launch, saw {launches}"
        route, grid, options, built = launches[0]
        assert route == expected, f"expected {expected}, got {route}"
        meta = built.metadata
        warps = meta.num_warps
        threads = warps * props.warp_size
        shared = meta.shared
        tmem = getattr(meta, "tmem_size", 0) or 0
        registers = built.n_regs
        rounded_registers = ((registers * props.warp_size + 255) // 256) * 256 * warps
        assert meta.num_ctas == 1 and threads <= 1024 and shared <= 227 * 1024
        assert registers <= 255 and rounded_registers <= 65536 and tmem <= 512

        residency = min(32, 64 // warps, 2048 // threads)
        if shared:
            residency = min(residency, (228 * 1024) // (((shared + 127) // 128) * 128))
        if rounded_registers:
            residency = min(residency, 65536 // rounded_registers)
        if tmem:
            residency = min(residency, 512 // tmem)
        assert residency >= 1

        if route == "_persistent_tcgen":
            columns = 128 if rows <= 384 or 768 < rows <= 1024 else 256
            sms = min(int(os.environ["FK_TARGET_SMS"]), props.multi_processor_count)
            assert grid == (min(sms, triton.cdiv(rows, 128) * (N // columns)),), grid

        graded = triton.compile(built.src, target=GPUTarget("cuda", 100, 32), options=options)
        graded_meta = graded.metadata
        graded_tmem = getattr(graded_meta, "tmem_size", 0) or 0
        assert graded_meta.num_ctas == 1 and graded_meta.num_warps * 32 <= 1024
        assert graded_meta.shared <= 227 * 1024 and graded_tmem <= 512
        instructions = set(re.findall(r"(?:tcgen05\.mma|mma\.sync)[^\s;]*", graded.asm["ptx"]))
        if route == "_gemv":
            assert "add.f32" in graded.asm["ptx"]
            lowering = "FP32-reduction"
        else:
            assert instructions and all(".f32.f16.f16.f32" in op or ".kind::f16" in op for op in instructions)
            lowering = ",".join(sorted(instructions))

        print(
            f"wl{index} uuid={uuid} M={rows} case={case} route={route} "
            f"compile=ok sync=ok grid={grid} threads={threads} shared_bytes={shared} "
            f"tmem_columns={tmem} registers={registers} residency_bound={residency} "
            f"graded_compile=ok graded_threads={graded_meta.num_warps * 32} "
            f"graded_shared_bytes={graded_meta.shared} graded_tmem_columns={graded_tmem} lowering={lowering}",
            flush=True,
        )
        if case != "aligned":
            diff = (c - a_values[:, None] * b_values[None, :]).abs().max().item()
            print(f"fallback_diff={diff}", flush=True)


def main():
    if len(sys.argv) > 1:
        index, rows, uuid, case = sys.argv[1:]
        check_workload(int(index), int(rows), uuid, case)
        return

    os.environ.setdefault("FK_TARGET_SMS", "148")
    groups = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())["group"]
    order = REPRODUCTION_ORDER + [i for i in range(len(groups)) if i not in REPRODUCTION_ORDER]
    print(f"candidate_sha256={hashlib.sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()}", flush=True)
    print("Incomplete official trial exports are unavailable in the allowed prior directory.", flush=True)

    def run_case(index, case):
        work = groups[index]["workload"]
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(index), str(work["axes"]["M"]), work["uuid"], case],
            stdout=subprocess.PIPE, text=True, timeout=90, cwd=ROOT,
        )
        print(result.stdout, end="", flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
        return result.stdout

    for index in order:
        run_case(index, "aligned")

    diffs = []
    for index, case in ((6, "strided"), (14, "misaligned")):
        output = run_case(index, case)
        diffs.append(float(output.strip().rsplit("fallback_diff=", 1)[1]))

    print("PROBE PASS max_diff=n/a")
    error = max(diffs) if all(d == d for d in diffs) else float("nan")
    print(f"PROBE {'PASS' if error == 0.0 else 'FAIL'} max_diff={error}")


if __name__ == "__main__":
    main()
