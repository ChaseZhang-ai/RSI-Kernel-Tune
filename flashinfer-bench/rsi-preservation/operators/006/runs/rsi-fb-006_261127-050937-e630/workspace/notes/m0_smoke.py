"""Launch every GEMM route on the card's shapes and capture its launch metadata."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from triton.compiler import CompiledKernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


def expected_launch(m, sms, strided=False):
    if m == 0:
        return None
    if strided:
        return "_strided_gemm", ((m + 31) // 32, 32)
    if m == 1:
        return "_gemv", (512,)
    if m == 2:
        return "_vector_gemm", (1024,)
    if m <= 32:
        return "_small_gemm", (1, 128)
    if m <= 192:
        return "_matmul", (((m + 63) // 64) * 32,)
    if m <= 512:
        columns = 32
    elif m <= 1024:
        columns = 16
    else:
        columns = 8
    return "_matmul", (min(((m + 127) // 128) * columns, sms),)


def main():
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    rows = [item["workload"]["axes"]["M"] for item in card["group"]]
    device = torch.device("cuda", torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(device)
    dtype = torch.float16
    stream = torch.cuda.Stream(device=device)
    launches = []
    seen = set()
    launch_metadata = CompiledKernel.launch_metadata

    def capture(compiled, grid, launch_stream, *args):
        launches.append((compiled, tuple(grid), launch_stream))
        return launch_metadata(compiled, grid, launch_stream, *args)

    def check(a, b, c, *, strided=False):
        m = a.shape[0]
        launches.clear()
        kernel.run(a, b, c)
        stream.synchronize()
        expected = expected_launch(m, properties.multi_processor_count, strided)
        if expected is None:
            assert not launches, (m, len(launches))
            return
        assert len(launches) == 1, (m, len(launches))
        compiled, grid, launch_stream = launches[0]
        name = compiled.src.fn.__name__
        assert (name, grid) == expected, (m, name, grid, expected)
        assert launch_stream == stream.cuda_stream, (m, launch_stream, stream.cuda_stream)
        if compiled.hash in seen:
            return
        seen.add(compiled.hash)
        metadata = compiled.metadata
        print(
            f"M={m} kernel={name} grid={grid} warps={metadata.num_warps} "
            f"shared_B={metadata.shared} tmem_cols={getattr(metadata, 'tmem_size', None)} "
            f"registers={compiled.n_regs} spills={compiled.n_spills}"
        )
        if name == "_matmul":
            ptx = compiled.asm["ptx"]
            required = (
                "cp.async.bulk.tensor.2d.shared::cluster.global",
                "tcgen05.mma",
                "tcgen05.ld",
                "tcgen05.commit",
                "mbarrier.try_wait",
                "cp.async.bulk.tensor.2d.global.shared::cta",
            )
            missing = [operation for operation in required if operation not in ptx]
            assert not missing, (m, missing)

    print(f"CUDA device={properties.name} capability={properties.major}.{properties.minor}")
    with torch.cuda.stream(stream), patch.object(CompiledKernel, "launch_metadata", capture):
        b = torch.zeros((2048, 4096), device=device, dtype=dtype)
        for m in [0, *rows, 3, 33, 192, 193, 512, 513, 1024, 1025]:
            a = torch.zeros((m, 4096), device=device, dtype=dtype)
            c = torch.empty((m, 2048), device=device, dtype=dtype)
            check(a, b, c)
        m = 35
        a = torch.zeros((4096, m), device=device, dtype=dtype).T
        b_strided = torch.zeros((4096, 2048), device=device, dtype=dtype).T
        c = torch.empty((2048, m), device=device, dtype=dtype).T
        check(a, b_strided, c, strided=True)
        a = torch.zeros(m * 4096 + 1, device=device, dtype=dtype)[1:].view(m, 4096)
        c = torch.empty((m, 2048), device=device, dtype=dtype)
        check(a, b, c, strided=True)
    print(f"Checked {len(rows)} card workloads, all dispatch boundaries, and two stride cases")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"Launch contract failed: {error}")
        print("PROBE FAIL max_diff=n/a")
        raise
