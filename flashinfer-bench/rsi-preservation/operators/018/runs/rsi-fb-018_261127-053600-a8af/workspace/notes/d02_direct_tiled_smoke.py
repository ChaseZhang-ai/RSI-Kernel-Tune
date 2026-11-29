import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORKSPACE), str(WORKSPACE / "eval")]

import kernel
from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views


def weight_exchange(ttgir):
    value_dot = re.search(r"tt\.dot (%\w+), [^\n]+-> tensor<16x512xf32,", ttgir)
    if value_dot is None:
        return ()
    weight = re.escape(value_dot[1])
    reload = re.search(
        rf"{weight}\s*= ttg\.local_load (%\w+)[^\n]+"
        r"!ttg\.memdesc<16x32xbf16,[^\n]+#smem[^\n]+opIdx = 0",
        ttgir,
    )
    if reload is None:
        return ()
    slot = re.escape(reload[1])
    stage = re.search(
        rf"{slot}\s*= ttg\.local_alloc (%\w+)[^\n]+"
        r"!ttg\.memdesc<16x32xbf16,[^\n]+#smem",
        ttgir,
    )
    if stage is None:
        return ()
    packed = re.escape(stage[1])
    convert = re.search(
        rf"{packed}\s*= arith\.truncf [^\n]+tensor<16x32xf32,[^\n]+"
        r"to tensor<16x32xbf16,[^\n]+",
        ttgir,
    )
    return (convert[0], stage[0], reload[0], value_dot[0]) if convert else ()


class CaptureDecode:
    def __init__(self, decode):
        self.decode = decode
        self.compiled = []

    def __getitem__(self, grid):
        launch = self.decode[grid]

        def capture(*args, **kwargs):
            self.compiled.append(launch(*args, **kwargs))

        return capture


def main():
    case = next(case for case in workload_views(load_problem()) if case["_wl_name"] == "wl1")
    device = torch.device("cuda")
    torch.manual_seed(SOL_SEED)
    inputs = gen_inputs(case, device)
    outputs = allocate_outputs(case, device)
    assert inputs[0].shape == (1, 16, 512) and inputs[5].numel() == 108
    torch.cuda.synchronize(device)

    capture = CaptureDecode(kernel._decode)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with patch.object(kernel, "_decode", capture), torch.profiler.profile(activities=activities) as profile:
        kernel.run(*inputs, *outputs)
        torch.cuda.synchronize(device)

    with TemporaryDirectory(dir=WORKSPACE) as tmpdir:
        trace = Path(tmpdir) / "tiled_trace.json"
        profile.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]

    launches = [event for event in events if event.get("cat") == "kernel"]
    launch_ok = len(launches) == 1 and len(capture.compiled) == 1
    for event in launches:
        args = event["args"]
        grid, block = args.get("grid"), args.get("block")
        print(f"wl1 kernel={event['name']} grid={grid} block={block}")
        launch_ok &= "_decode" in event["name"] and grid == [1, 1, 1] and block == [128, 1, 1]

    resources_ok = exchange_ok = False
    if launch_ok:
        compiled = capture.compiled[0]
        metadata = compiled.metadata
        tmem = getattr(metadata, "tmem_size", 0) or 0
        print(
            f"wl1 warps={metadata.num_warps} stages={metadata.num_stages} "
            f"dynamic_shared_bytes={metadata.shared} tmem_columns={tmem} "
            f"regs_per_thread={compiled.n_regs} spills={compiled.n_spills}"
        )
        resources_ok = (
            metadata.num_warps == 4
            and 0 < metadata.shared <= 227 * 1024
            and tmem == 0
            and 0 < compiled.n_regs <= 255
            and compiled.n_spills == 0
        )
        exchange = weight_exchange(compiled.asm["ttgir"])
        for line in exchange:
            print(f"wl1 weight exchange {line}")
        ptx = compiled.asm["ptx"]
        instructions = ("stmatrix.sync", "ldmatrix.sync", "mma.sync")
        counts = {instruction: ptx.count(instruction) for instruction in instructions}
        print(f"wl1 PTX {counts}")
        exchange_ok = bool(exchange) and all(counts.values())

    print(f"wl1 launch_ok={launch_ok} resources_ok={resources_ok} exchange_ok={exchange_ok}")
    verdict = "PASS" if launch_ok and resources_ok and exchange_ok else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a")


if __name__ == "__main__":
    main()
