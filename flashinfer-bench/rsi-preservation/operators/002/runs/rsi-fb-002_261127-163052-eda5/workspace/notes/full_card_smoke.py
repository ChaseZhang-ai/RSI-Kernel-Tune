"""Trace and synchronize the normal DPS entry at the card's actual launch sizes."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import kernel
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


# Independent expectations from the milestone's seed dispatch table.
EXPECTED = {
    "quartile_rows": (4, 256, {"wl0", "wl1", "wl7", "wl13"}),
    "half_rows": (2, 256, {"wl2", "wl3", "wl6", "wl10", "wl11"}),
    "streaming_rows": (1, 128, {"wl4", "wl5", "wl8", "wl9", "wl12"}),
}


def check_resources(args, threads):
    registers = args.get("registers per thread")
    shared = args.get("shared memory")
    assert registers is None or 0 < registers <= 255, registers
    assert shared is None or 0 <= shared <= 4 * (threads // 32), shared
    limits = [32, 2048 // threads, 64 // (threads // 32)]
    if registers is not None:
        registers_per_warp = ((registers * 32 + 255) // 256) * 256
        limits.append(65536 // (registers_per_warp * (threads // 32)))
    if shared:
        shared_per_cta = ((shared + 255) // 256) * 256
        limits.append((228 * 1024) // shared_per_cta)
    resident = min(limits)
    assert resident >= 1, (registers, shared, threads)
    return registers, shared, resident


def check_launch(name, tensors, stream, trace, path, ctas_per_row, threads):
    batch = tensors[0].shape[0]
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        kernel.run(*tensors)
        stream.synchronize()
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    launches = [event for event in events if event.get("cat") == "kernel"]
    if batch == 0:
        assert not launches, [event["name"] for event in launches]
        print(f"FACT {name} B=0 launches=0 completed", flush=True)
        return

    assert len(launches) == 1, [event["name"] for event in launches]
    launch = launches[0]
    args = launch["args"]
    grid, block = args["grid"], args["block"]
    assert path in launch["name"], launch["name"]
    assert grid == [batch * ctas_per_row, 1, 1], grid
    assert block == [threads, 1, 1], block
    regs, shared, resident = check_resources(args, threads)
    print(f"FACT {name} B={batch} {path} grid={grid} block={block} "
          f"regs={regs} smem={shared} ctas/SM<={resident} completed", flush=True)


def main():
    device = torch.device("cuda", torch.cuda.current_device())
    print(f"FACT capability={torch.cuda.get_device_capability(device)} "
          f"kernel_sha256={hashlib.sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()}")
    expected = {
        name: (path, parts, threads)
        for path, (parts, threads, names) in EXPECTED.items()
        for name in names
    }
    views = workload_views(load_problem())
    assert len(views) == 14 and {view["_wl_name"] for view in views} == expected.keys()
    torch.manual_seed(200)
    stream = torch.cuda.Stream(device=device)
    case = "setup"
    try:
        with tempfile.TemporaryDirectory(dir=ROOT / "notes") as directory, torch.cuda.stream(stream):
            trace = Path(directory) / "launch.json"
            for view in views:
                case = view["_wl_name"]
                tensors = gen_inputs(view, device) + allocate_outputs(view, device)
                stream.synchronize()
                check_launch(case, tensors, stream, trace, *expected[case])
                del tensors

            case = "strided"
            row = torch.zeros((3, 8192), dtype=torch.bfloat16, device=device)[:, ::2]
            weight = torch.ones(8192, dtype=torch.bfloat16, device=device)[::2]
            output = torch.empty((3, 8192), dtype=torch.bfloat16, device=device)[:, ::2]
            stream.synchronize()
            check_launch(case, (row, row, weight, output), stream, trace, "_strided_row", 1, 128)

            case = "misaligned"
            row = torch.zeros((1, 4096), dtype=torch.bfloat16, device=device)
            weight = torch.ones(4097, dtype=torch.bfloat16, device=device)[1:]
            output = torch.empty_like(row)
            assert weight.is_contiguous() and weight.data_ptr() % 32 != 0
            stream.synchronize()
            check_launch(case, (row, row, weight, output), stream, trace, "_strided_row", 1, 128)

            case = "empty"
            check_launch(case, (row[:0], row[:0], weight, output[:0]), stream, trace, "", 0, 0)
    except Exception as exc:
        print(f"FACT {case} error={type(exc).__name__}: {exc}", flush=True)
        print("PROBE FAIL max_diff=n/a")
        return
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
