"""Check the delivered row kernel's CTA-local exchange and real-shape launches."""

import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
REGISTER = r"%r\d+"
REPRESENTATIVES = {"wl0": 4, "wl7": 2, "wl5": 1}


def match(pattern, code):
    result = re.search(pattern, code)
    if result is None:
        raise ValueError(f"missing instruction pattern {pattern}")
    return result


def verify_ptx(ptx):
    stores = list(re.finditer(rf"st\.shared\.b32\s+\[\s*({REGISTER})\s*(?:\+\s*0)?\s*\],\s*({REGISTER});", ptx))
    writes, broadcast = stores
    partials_load = match(rf"ld\.shared\.b32\s+({REGISTER}),\s*\[\s*({REGISTER})\s*(?:\+\s*0)?\s*\];", ptx[writes.end():broadcast.start()])
    store_addr, warp_partial = writes.groups()
    loaded_partial, load_addr = partials_load.groups()

    base = match(rf"mov\.b32\s+({REGISTER}),\s*global_smem;", ptx[:writes.start()])[1]
    # The publisher uses 4 * warp_id. The first eight consumer lanes use 4 * lane_id.
    _, warp_offset = match(rf"add\.s32\s+({store_addr}),\s*{base},\s*({REGISTER});", ptx[:writes.start()]).groups()
    match(rf"and\.b32\s+{warp_offset},\s*{REGISTER},\s*28;", ptx[:writes.start()])
    match(rf"add\.f32\s+{warp_partial},", ptx[:writes.start()])
    before_read = ptx[writes.end():writes.end() + partials_load.start()]
    match(r"bar\.sync\s+0;", before_read)
    lane_offset = match(rf"add\.s32\s+{load_addr},\s*{base},\s*({REGISTER});", before_read)[1]
    lane = match(rf"shl\.b32\s+{lane_offset},\s*({REGISTER}),\s*2;", before_read)[1]
    match(rf"setp\.lt\.u32\s+%p\d+,\s*{lane},\s*8;", before_read)

    reduce_code = ptx[writes.end() + partials_load.end():broadcast.start()]
    value = loaded_partial
    for delta in (4, 2, 1):
        shuffle = match(rf"shfl\.sync\.bfly\.b32\s+({REGISTER}),\s*{value},\s*{delta},", reduce_code)
        value = match(rf"add\.f32\s+({REGISTER}),\s*{value},\s*{shuffle[1]};", reduce_code)[1]
    if broadcast.groups() != (load_addr, value):
        raise ValueError("the shared broadcast does not store the CTA sum")

    after_broadcast = ptx[broadcast.end():]
    total = match(rf"bar\.sync\s+0;\s*ld\.shared\.b32\s+({REGISTER}),\s*\[global_smem\];", after_broadcast)[1]
    mean = match(rf"fma\.rn\.f32\s+({REGISTER}),\s*{total},", after_broadcast)[1]
    match(rf"rsqrt\.approx(?:\.ftz)?\.f32\s+{REGISTER},\s*{mean};", after_broadcast)


def verify_sass(cubin):
    sass = subprocess.check_output(["nvdisasm", "--print-code", cubin], text=True)
    instructions = re.findall(
        r"/\*[0-9a-f]+\*/\s*(?:@!?P\d+\s+)?(STS|LDS|BAR\.SYNC(?:\.\w+)?|MUFU\.RSQ)\s",
        sass,
    )
    families = [instruction.split(".")[0] for instruction in instructions]
    if families != ["STS", "BAR", "LDS", "STS", "BAR", "LDS", "MUFU"]:
        raise ValueError(f"unexpected SASS exchange sequence {instructions}")


def main(cache_dir):
    os.environ["TRITON_CACHE_DIR"] = str(cache_dir)
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"
    import torch
    import kernel

    problem = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    hidden_size = problem["definition"]["axes"]["hidden_size"]["value"]
    launched = []
    original_run = kernel._fused_row.run

    def record_launch(*args, **kwargs):
        compiled = original_run(*args, **kwargs)
        launched.append((kwargs["grid"], compiled))
        return compiled

    def allocate(shape):
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16)

    samples = {}
    with patch.object(kernel._fused_row, "run", record_launch):
        for entry in problem["group"]:
            name = entry["name"]
            batch = entry["workload"]["axes"]["batch_size"]
            launched.clear()
            kernel.run(allocate((batch, hidden_size)), allocate((batch, hidden_size)),
                       allocate((hidden_size,)), allocate((batch, hidden_size)))
            torch.cuda.synchronize()
            if len(launched) != 1:
                print(f"{name} launched {len(launched)} fused kernels", flush=True)
                print("PROBE FAIL max_diff=n/a", flush=True)
                return
            if name in REPRESENTATIVES:
                samples[name] = (batch, *launched[0])

    print(f"Smoke synchronized after all {len(problem['group'])} real-shape calls", flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)
    for name, stripes in REPRESENTATIVES.items():
        batch, grid, compiled = samples[name]
        try:
            if grid != (batch, stripes) or compiled.metadata.num_warps != 8:
                raise ValueError(f"unexpected grid or warp count for {stripes} stripes")
            path = cache_dir / f"{name}.cubin"
            path.write_bytes(compiled.asm["cubin"])
            verify_ptx(compiled.asm["ptx"])
            verify_sass(path)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"{name} {grid}: {exc}", flush=True)
            print("PROBE FAIL max_diff=n/a", flush=True)
            continue
        print(f"{name} grid={grid} warps={compiled.metadata.num_warps} "
              f"regs/thread={compiled.n_regs} shared={compiled.metadata.shared} B: "
              "STS -> BAR.SYNC -> LDS (eight FP32 partials), "
              "then STS -> BAR.SYNC -> LDS -> MUFU.RSQ", flush=True)
        print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT) as directory:
        main(Path(directory))
