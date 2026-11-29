"""Check the installed RMSNorm entry's launch and resource contract."""

import ctypes
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import kernel


# Frozen card rows in workload order.
BATCHES = (192, 24, 32, 4, 1088, 136, 2528, 316, 520128, 65016, 396256, 49532, 2048, 256)
REPLAYS = (10, 11, 13)
EXPECTED_GRIDS = (48, 6, 8, 1, 136, 34, 316, 79, 32508, 2032, 24766, 1548, 256, 64)
EXPECTED_BLOCKS = (64, 64, 64, 64, 128, 64, 128, 64, 128, 64, 128, 64, 128, 64)


def cuda_function_resources(compiled, block):
    cuda = ctypes.CDLL("libcuda.so.1")
    get_attribute = cuda.cuFuncGetAttribute
    get_attribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    function = ctypes.c_void_p(compiled.function)
    static_shared = ctypes.c_int()
    # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
    status = get_attribute(ctypes.byref(static_shared), 1, function)
    if status:
        raise RuntimeError(f"cuFuncGetAttribute failed with CUDA status {status}")

    occupancy = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor
    occupancy.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    ctas = ctypes.c_int()
    status = occupancy(ctypes.byref(ctas), function, block, compiled.metadata.shared)
    if status:
        raise RuntimeError(f"CUDA occupancy query failed with status {status}")
    return static_shared.value, ctas.value


def smoke(workload, phase):
    batch = BATCHES[workload]
    label = f"{phase} wl{workload} batch={batch}"
    print(f"{label} starting", flush=True)
    x = torch.ones((batch, 128), device="cuda", dtype=torch.bfloat16)
    weight = torch.ones((128,), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    torch.cuda.synchronize()

    launch = kernel._rmsnorm.run
    calls = []

    def capture(*args, grid, warmup, **kwargs):
        rows, warps, vector, full = args[4:8]
        print(f"{label} dispatch grid={grid} rows={rows} warps={warps} vector={vector} "
              f"full={full}", flush=True)
        compiled = launch(*args, grid=grid, warmup=warmup, **kwargs)
        calls.append((grid, warmup, rows, warps, vector, full, compiled))
        return compiled

    with patch.object(kernel._rmsnorm, "run", capture):
        kernel.run(x, weight, out)
    if len(calls) != 1:
        raise AssertionError(f"{label} expected one kernel launch, got {len(calls)}")
    grid, warmup, rows, warps, vector, full, compiled = calls[0]
    block = compiled.metadata.num_warps * 32
    static_shared, resident_ctas = cuda_function_resources(compiled, block)
    dynamic_shared = compiled.metadata.shared
    regs = compiled.n_regs
    tail = batch % rows
    print(f"{label} specialization={compiled.hash[:12]} rows={rows} vector={vector} "
          f"full={full} tail={tail} grid={grid[0]} block={block} regs/thread={regs} "
          f"shared_static={static_shared} shared_dynamic={dynamic_shared} "
          f"local_words/thread={compiled.n_spills} resident_ctas={resident_ctas}", flush=True)
    torch.cuda.synchronize()

    if warmup or grid != (EXPECTED_GRIDS[workload],) or block != EXPECTED_BLOCKS[workload]:
        raise AssertionError(f"{label} footprint differs from the seed contract")
    if compiled.metadata.num_warps != warps or full != (tail == 0):
        raise AssertionError(f"{label} specialization differs from the seed contract")
    if workload == 11 and tail != 28:
        raise AssertionError(f"{label} expected 28 valid rows in the final CTA")
    if static_shared or dynamic_shared or compiled.n_spills or getattr(compiled.metadata, "tmem_size", 0):
        raise AssertionError(f"{label} expected register-only storage")
    if compiled.metadata.num_ctas != 1 or not 0 < regs <= 255:
        raise AssertionError(f"{label} cluster size or register footprint exceeds the contract")
    # The CUDA occupancy query accounts for allocation granularity. Check the
    # reported residency against the B200 CTA, warp, thread and register ceilings.
    cta_ceiling = min(32, 64 // warps, 2048 // block, 65536 // (regs * block))
    if not 0 < resident_ctas <= cta_ceiling:
        raise AssertionError(f"{label} residency exceeds the B200 resource ceilings")
    return (f"{label} hash={compiled.hash[:8]} grid={grid[0]} block={block} "
            f"spec={rows}/{warps}/{vector}/{'full' if full else f'tail{tail}'} "
            f"regs={regs} shared={static_shared}/{dynamic_shared} "
            f"ctas/SM={resident_ctas} synchronized")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--replay":
        print(smoke(int(sys.argv[2]), "replay"), flush=True)
        return

    # Keep each replay in its own CUDA context so the first launch fault has a
    # workload-specific diagnostic. Publish verdicts after the whole smoke.
    replays = []
    for workload in REPLAYS:
        result = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--replay", str(workload)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        replays.append(result.stdout.strip().splitlines()[-1])

    group = [smoke(workload, "group") for workload in range(len(BATCHES))]
    for reading in group[1:] + group[:1] + replays:
        print(f"PROBE PASS max_diff=n/a {reading}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        if "--replay" not in sys.argv:
            print("PROBE FAIL max_diff=n/a", flush=True)
        sys.exit(1)
