"""Launch the delivery kernel at each card shape and audit its GPU activities."""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import kernel


class CaptureLaunch:
    def __init__(self, fn, launches):
        self.fn = fn
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.fn[grid](*args, **kwargs)
            self.launches.append((self.fn.__name__, grid, compiled))
            return compiled

        return launch


def audit(compiled, persistent):
    md = compiled.metadata
    warps, shared = md.num_warps, md.shared
    regs, local = compiled.n_regs, compiled.n_spills
    columns = md.tmem_size or 0
    assert md.num_ctas == 1 and 0 < warps <= 32 and regs <= 255
    assert shared <= 227 * 1024 and columns <= 512
    assert not md.global_scratch_size
    limits = [32, 64 // warps, 65536 // (warps * 32 * triton.cdiv(regs, 8) * 8)]
    if shared:
        limits.append(228 * 1024 // (triton.cdiv(shared, 256) * 256))
    if columns:
        limits.append(512 // max(32, triton.next_power_of_2(columns)))
    resident = min(limits)
    assert resident >= 1
    if persistent:
        assert local == 0 and resident == 1
        ptx = compiled.asm["ptx"]
        for mnemonic in (
            "cp.async.bulk.tensor.2d", "tcgen05.mma", "tcgen05.commit",
            "mbarrier.try_wait", "tcgen05.ld", "cp.async.bulk.wait_group",
        ):
            assert mnemonic in ptx, mnemonic
    return f"threads={warps * 32} dyn_shared={shared} regs={regs} local_words={local} tmem={columns} residency_bound={resident}"


def main():
    workloads = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())["group"]
    actual_sms = torch.cuda.get_device_properties(0).multi_processor_count
    sms = max(1, min(actual_sms, int(os.environ.setdefault("FK_TARGET_SMS", "148"))))
    b = torch.empty((28672, 4096), device="cuda", dtype=torch.float16)
    launches = []
    groups = defaultdict(list)
    resources = {}
    wl25_span = None
    names = ("_gemv", "_small_mma", "_weight_first", "_persistent")
    wrappers = {name: CaptureLaunch(getattr(kernel, name), launches) for name in names}
    with patch.multiple(kernel, **wrappers):
        for item in workloads:
            wl = item["name"]
            m = item["workload"]["axes"]["M"]
            a = torch.empty((m, 4096), device="cuda", dtype=torch.float16)
            c = torch.empty((m, 28672), device="cuda", dtype=torch.float16)
            print(f"launching {wl} M={m}", flush=True)
            kernel.run(a, b, c)
            torch.cuda.synchronize()
            launches.clear()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                kernel.run(a, b, c)
                torch.cuda.synchronize()
            activities = [event for event in prof.profiler.kineto_results.events()
                          if event.device_type() == torch.autograd.DeviceType.CUDA]
            assert len(launches) == len(activities) == 1, (wl, len(launches), len(activities))
            name, grid, compiled = launches.pop()
            assert compiled.name in activities[0].name(), (wl, compiled.name, activities[0].name())
            if m <= 64:
                expected = "_gemv" if m == 1 else "_small_mma" if m <= 16 else "_weight_first"
                assert name == expected and grid == ((7168 if m == 1 else 448),), (wl, name, grid)
            else:
                bn = 128 if 128 < m <= 256 else 256
                tiles = triton.cdiv(m, 128) * (28672 // bn)
                assert name == "_persistent" and grid == (min(sms, tiles),), (wl, name, grid)
                assert compiled.metadata.tmem_size == 2 * bn, wl
                if wl == "wl37":
                    assert tiles > 2 * grid[0], (wl, tiles, grid)
            groups[(name, grid)].append(wl)
            if compiled.hash not in resources:
                resources[compiled.hash] = f"{name} {audit(compiled, m > 64)}"
            if wl == "wl25":
                activity = activities[0]
                wl25_span = activity.duration_ns() if hasattr(activity, "duration_ns") else activity.duration_us() * 1000
                assert wl25_span > 0
    assert wl25_span is not None
    for description in resources.values():
        print(description)
    for (name, grid), ids in groups.items():
        print(f"{name} grid={grid[0]} synchronized activities=1 ids={','.join(ids)}")
    print(f"wl25 activity_span_ns={wl25_span}")
    print(f"workloads={len(workloads)} variants={len(resources)} effective_sms={sms} persistent_ir=verified ring_wrap_shape=wl37")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"Smoke contract failed: {error}")
        print("PROBE FAIL max_diff=n/a")
        raise SystemExit(1)
    print("PROBE PASS max_diff=n/a")
