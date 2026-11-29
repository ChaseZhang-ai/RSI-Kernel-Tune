"""Check the full-row repair and paired-row tail from B200 trial 107827.

Offline B200 cross-compiles, Triton 3.6.0 and CUDA 13.1, matched donor 106708
instruction-for-instruction on both routes. The full row uses 28 registers and
32 bytes of dynamic scratch. The row pair uses 72 registers and 16 bytes.
Both use zero stack, local memory and tensor memory. The cubins each report
1024 bytes of static shared memory. The statistic exchange in both uses scalar
STS, BAR, LDS, STS, BAR and LDS before the corresponding MUFU.RSQ and BF16 pack.
The donor-matching live-register peaks by reduction and packing phase are
19 / 22 / 22 / 13 for the full row and 62 / 68 / 69 / 68 for the row pair.
"""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch

from m0_smoke import check_output, describe, graph_kernel
from eval import leaderboard as card
import kernel


def report(label, passed):
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a {label}", flush=True)


def check_route(name, view, tensors, jit, blocks, warps, tile, guard=None):
    x, w, y = tensors
    tolerance = card.sol_tolerance(view)
    print(f"{name} ordinary launch (shape, stride, dtype, address mod 16): {describe(tensors)}", flush=True)
    check_output(f"{name} ordinary launch", tensors, tolerance)

    original = jit.run
    launches = []

    def record(*args, **kwargs):
        compiled = original(*args, **kwargs)
        launches.append(compiled)
        return compiled

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    print(f"{name} graph capture", flush=True)
    with patch.object(jit, "run", record):
        with torch.cuda.graph(graph):
            kernel.run(*tensors)
    params = graph_kernel(graph)
    if len(launches) != 1 or params is None:
        report(f"{name} one captured Triton launch", False)
        return
    compiled = launches[0]
    meta = compiled.metadata
    grid = (params.gridDimX, params.gridDimY, params.gridDimZ)
    block = (params.blockDimX, params.blockDimY, params.blockDimZ)
    tile_key = "BLOCK" if jit is kernel._exact_rows else "COLS"
    tile_size = compiled.src.constants.get((jit.arg_names.index(tile_key),))
    print(f"{name} {compiled.name} grid={grid} block={block} tile={tile_size} "
          f"stages={meta.num_stages} cluster={meta.num_ctas} pdl={meta.launch_pdl} "
          f"registers={compiled.n_regs} spills={compiled.n_spills} dynamic_shared={params.sharedMemBytes}", flush=True)
    report(f"{name} graph launch topology and resources", (
        grid == (blocks, 1, 1) and block == (warps * 32, 1, 1)
        and tile_size == tile and int(params.func) == int(compiled.function)
        and meta.num_stages == 1 and meta.num_ctas == 1 and not meta.launch_pdl
        and params.sharedMemBytes == meta.shared and meta.shared <= 48 * 1024
        and compiled.n_regs <= 255 and compiled.n_spills == 0
        and not any(getattr(meta, field, 0) for field in ("tmem_size", "global_scratch_size", "profile_scratch_size"))
    ))

    print(f"{name} graph replay", flush=True)
    y.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    check_output(f"{name} graph replay", tensors, tolerance)

    x.neg_()
    w.add_(0.5)
    y.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    check_output(f"{name} graph replay with changed inputs", tensors, tolerance)
    if guard is not None:
        report(f"{name} paired-row destination canary", bool((guard == 37).all().item()))

    print(f"{name} shifted timing-buffer sequence", flush=True)
    total = card.SOL_WARMUP + card.SOL_ITERS
    y.fill_(float("nan"))
    pool = card._Shifted(tensors, total, card.SOL_SEED)
    shifted = pool.next()
    first_addresses = tuple(t.data_ptr() for t in shifted)
    kernel.run(*shifted)
    for _ in range(total - 1):
        shifted = pool.next()
        kernel.run(*shifted)
    torch.cuda.synchronize()
    report(f"{name} shifted address and alignment", all(
        t.data_ptr() != first and t.data_ptr() % 16 == 0 for t, first in zip(shifted, first_addresses)
    ))
    check_output(f"{name} final shifted buffer", shifted, tolerance)


def run_routes():
    problem = card.load_problem()
    device = torch.device("cuda")
    torch.manual_seed(card.SOL_SEED)
    cases = {
        "wl1": (kernel._standard_split_row, 2, 4, 1024),
        "wl2": (kernel._standard_full_row, 32, 8, 2048),
        "wl5": (kernel._exact_rows, 7261, 2, 512),
        "wl6": (kernel._exact_rows, 5975, 2, 512),
    }
    for view in card.workload_views(problem):
        name = view["_wl_name"]
        tensors = card.gen_inputs(view, device) + card.allocate_outputs(view, device)
        guard = None
        if name in ("wl5", "wl6"):
            y = tensors[-1]
            padded = torch.full((y.shape[0] + 1, y.shape[1]), 37, device=device, dtype=y.dtype)
            tensors[-1], guard = padded[:-1], padded[-1]
        tensors[-1].fill_(float("nan"))
        print(f"{name} synchronized ordinary launch", flush=True)
        kernel.run(*tensors)
        torch.cuda.synchronize()
        if name in cases:
            check_route(name, view, tensors, *cases[name], guard=guard)
    report("ordinary launches in frozen workload order", True)


def memcheck_repro():
    # Two CTAs exercise one full pair and one valid row in the tail CTA.
    x = torch.ones((3, 1536), device="cuda", dtype=torch.bfloat16)
    w = torch.ones_like(x[0])
    y = torch.empty_like(x)
    tile, warps, stages = kernel._PAIRED_ROW_KNOBS
    kernel._exact_rows[(2,)](x, w, y, 3, tile, num_warps=warps, num_stages=stages)
    torch.cuda.synchronize()


def run_memcheck():
    env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0", TRITON_ALWAYS_COMPILE="1")
    cmd = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
           sys.executable, __file__, "--memcheck-repro"]
    result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    summary = re.search(r"ERROR SUMMARY: (\d+) errors?", result.stdout)
    fault = re.search(r"========= Invalid __(?:global|shared)__.*?(?=\n=========\s*\n|\Z)", result.stdout, re.S)
    if fault:
        print(fault.group(0), flush=True)
    print(summary.group(0) if summary else result.stdout, flush=True)
    report("paired-row tail memcheck", result.returncode == 0 and summary is not None and summary.group(1) == "0")


if __name__ == "__main__":
    if "--memcheck-repro" in sys.argv:
        memcheck_repro()
    else:
        print(f"kernel SHA256 {hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()}", flush=True)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1], prefix=".m1-probe-") as cache:
            os.environ["TRITON_CACHE_DIR"] = cache
            run_routes()
            run_memcheck()
        print(__doc__.strip(), flush=True)
