"""Launch and lowering certificate for the destination-passing GEMM."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
import kernel


class ProbeMismatch(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ProbeMismatch(message)


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def trace_launch(jit_function, launches):
    launch = jit_function.run

    def traced(*args, grid, **kwargs):
        compiled = launch(*args, grid=grid, **kwargs)
        launches.append((compiled, grid))
        return compiled

    return traced


def expected_matmul(m, n, effective_sms):
    if m <= 64:
        tm, tn = max(16, 1 << (m - 1).bit_length()), 64
    elif m <= 128:
        tm, tn = 128, 64
    elif m <= 192:
        tm, tn = 64, 128
    elif 2048 < m <= 2560 or m >= 4096:
        tm, tn = 128, 256
    else:
        tm, tn = 128, 128
    tiles = ceil_div(m, tm) * ceil_div(n, tn)
    return (min(tiles, effective_sms),), tiles


def check_compiled(compiled, persistent):
    metadata = compiled.metadata
    warps = metadata.num_warps
    smem = metadata.shared
    tmem = getattr(metadata, "tmem_size", 0) or 0
    registers = compiled.n_regs
    rounded_registers = ceil_div(registers * 32, 256) * 256 * warps
    require(metadata.num_ctas == 1, f"{compiled.name} launched a CTA cluster")
    require(warps * 32 <= 1024 and registers <= 255 and rounded_registers <= 65536,
            f"{compiled.name} exceeds the CTA thread or register limit")
    require(smem <= 227 * 1024 and tmem <= 512,
            f"{compiled.name} exceeds the CTA shared or tensor memory limit")
    resident = min(32, 64 // warps, (228 * 1024) // max(smem, 1),
                   512 // max(tmem, 1), 65536 // max(rounded_registers, 1))
    require(resident >= 1, f"{compiled.name} resources forbid residency")
    if persistent:
        require(resident == 1, "persistent resources should permit one CTA per SM")
        ptx = compiled.asm["ptx"]
        for opcode in ("cp.async.bulk.tensor.2d.shared", "cp.async.bulk.tensor.2d.global",
                       "tcgen05.mma", "tcgen05.commit", "tcgen05.ld",
                       "mbarrier.try_wait.parity", "mbarrier.arrive.expect_tx"):
            require(opcode in ptx, f"{compiled.name} missing {opcode}")
    return f"smem={smem} tmem_cols={tmem} regs={registers} warps={warps} resident_max={resident}"


def main():
    problem = json.loads((WORKSPACE / "eval/leaderboard/problem.json").read_text())
    axes = problem["definition"]["axes"]
    n, k = axes["N"]["value"], axes["K"]["value"]

    # This driver runs on the development GPU. Apply the grader's scheduling cap.
    os.environ.setdefault("FK_TARGET_SMS", "148")
    device = torch.cuda.current_device()
    effective_sms = min(torch.cuda.get_device_properties(device).multi_processor_count,
                        int(os.environ["FK_TARGET_SMS"]))
    tensor_options = {"device": "cuda", "dtype": torch.float16}
    b = torch.empty((n, k), **tensor_options)
    torch.cuda.synchronize()
    cases = [(case["workload"]["axes"]["M"], False) for case in problem["group"]]
    cases += [(cases[0][0], True), (0, False)]
    launches = []
    branches = {"_matmul": [], "_gemv": [], "_strided_gemm": []}
    resources = {}
    multi_wave = None
    with ExitStack() as stack:
        for fn in (kernel._matmul, kernel._gemv, kernel._strided_gemm):
            stack.enter_context(patch.object(fn, "run", trace_launch(fn, launches)))
        with profile(activities=[ProfilerActivity.CUDA]) as gpu_trace:
            for m, strided in cases:
                if strided:
                    a = torch.empty((k, m), **tensor_options).T
                    c = torch.empty((n, m), **tensor_options).T
                    expected_name, expected_grid = "_strided_gemm", (ceil_div(m, 32), n // 64)
                else:
                    a = torch.empty((m, k), **tensor_options)
                    c = torch.empty((m, n), **tensor_options)
                    if m == 0:
                        expected_name = "empty"
                    elif m == 1:
                        expected_name, expected_grid = "_gemv", (n // 4,)
                    else:
                        expected_name = "_matmul"
                        expected_grid, tiles = expected_matmul(m, n, effective_sms)

                print(f"LAUNCH M={m} N={n} K={k} path={expected_name}", flush=True)
                start = len(launches)
                kernel.run(a, b, c)
                torch.cuda.synchronize()
                require(len(launches) - start == int(m != 0),
                        f"M={m} dispatched {len(launches) - start} kernels")
                if m == 0:
                    continue

                compiled, grid = launches[-1]
                require(compiled.name == expected_name and grid == expected_grid,
                        f"M={m} observed {compiled.name}{grid}, expected {expected_name}{expected_grid}")
                branches[expected_name].append(m)
                if compiled.hash not in resources:
                    resources[compiled.hash] = f"M={m} {compiled.name} " + check_compiled(
                        compiled, expected_name == "_matmul")
                if expected_name == "_matmul" and tiles > 2 * grid[0]:
                    multi_wave = (m, tiles, grid[0])

    events = sorted(
        (event for event in gpu_trace.events()
         if event.device_type == torch.autograd.DeviceType.CUDA
         and not event.name.startswith(("Memcpy", "Memset"))),
        key=lambda event: event.time_range.start,
    )
    require(len(events) == len(launches),
            f"CUDA trace observed {len(events)} kernels for {len(launches)} dispatches")
    require(all(compiled.name in event.name for event, (compiled, _) in zip(events, launches)),
            "CUDA trace kernel names disagree with the dispatches")
    require(multi_wave is not None, "no synchronized launch wrapped the accumulator ring")
    for resource in resources.values():
        print(f"RESOURCE {resource}")
    for name, rows in branches.items():
        print(f"COVERAGE {name} M={','.join(map(str, rows))}")
    m, tiles, workers = multi_wave
    print(f"TRACE kernels={len(events)} effective_sms={effective_sms} "
          f"slot_reuse_M={m} tiles={tiles} workers={workers} empty_dispatches=0")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except ProbeMismatch as error:
        print(f"Contract mismatch: {error}")
        print("PROBE FAIL max_diff=n/a")
