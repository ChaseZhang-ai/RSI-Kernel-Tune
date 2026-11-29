"""Check decode launch geometry and compiled resource bounds on the card inputs."""

import hashlib
import os
import re
import subprocess
import sys
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / "notes" / ".d03-cache"))
os.environ.setdefault("TRITON_DISABLE_LINE_INFO", "0")

import torch
import triton
from cupti import cupti
from triton.backends.compiler import GPUTarget

import kernel
from eval import leaderboard as card


FIRST = "wl1 wl9 wl27 wl28 wl42 wl0 wl17 wl21 wl38 wl44".split()
PACKED = ("_chunked", "_chunked_merge")


def footprint(batch, count):
    if batch == 1:
        if count <= 4:
            return [("_small", (32, 1, 1), 32)], 0, 0
        if count <= 128:
            return [("_decode", (16, 1, 1), 128)], 0, 0
        groups, splits = (16, 8) if count <= 512 else (8, 12)
        return [("_decode", (groups, splits, 1), 128), ("_merge", (16, 1, 1), 64)], 0, splits
    if batch < 32 and count <= batch * 32:
        return [("_decode", (batch, 8, 1), 128)], 0, 0
    if batch >= 32 or count > batch * 1024:
        chunk, block = 256, 128
    elif count > batch * 281:
        chunk, block = 128, 64
    else:
        chunk, block = 64, 128
    slots = count // chunk + batch
    return [(PACKED[0], (1, slots, 8), block), (PACKED[1], (8, batch, 1), 64)], chunk, slots


def check_packed_offsets(indptr, indices, pages, chunk, slots):
    offsets = indptr.tolist()
    assert offsets[0] == 0 and offsets[-1] == indices.numel(), offsets
    low, high = torch.aminmax(indices)
    assert 0 <= low.item() <= high.item() < pages, (low, high, pages)
    boundaries = [offset // chunk + row for row, offset in enumerate(offsets)]
    assert boundaries[-1] == slots
    covered = offsets[:-1].copy()
    for slot in range(slots):
        row = bisect_right(boundaries, slot) - 1
        tile = (slot - row) * chunk
        begin = max(offsets[row], tile)
        end = min(offsets[row + 1], tile + chunk)
        assert begin == covered[row] and begin <= end, (row, slot, begin, end)
        covered[row] = end
    assert covered == offsets[1:]


def occupied_ctas(metadata, regs, static):
    threads = metadata.num_warps * 32
    shared = metadata.shared + static
    tmem = metadata.tmem_size or 0
    assert 0 < threads <= 1024 and metadata.num_ctas == 1, metadata
    assert 0 < regs <= 255 and 0 <= static <= 48 * 1024, (regs, static)
    assert shared <= 227 * 1024 and tmem <= 512, (shared, tmem)
    # Round up to whole register allocation units, allowing for four schedulers.
    register_words = triton.cdiv(regs, 8) * 256 * triton.cdiv(metadata.num_warps, 4) * 4
    shared_bytes = triton.cdiv(shared, 256) * 256
    return min(32, 2048 // threads, 64 // metadata.num_warps,
               65536 // register_words, 228 * 1024 // max(1, shared_bytes),
               512 // max(1, tmem))


def target_resources(compiled, options):
    target = triton.compile(compiled.src, target=GPUTarget("cuda", 100, 32), options=options)
    cubin = next(path for name, path in target.metadata_group.items() if name.endswith(".cubin"))
    info = subprocess.check_output(["cuobjdump", "--dump-resource-usage", cubin], text=True)
    match = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", info)
    assert match, info
    regs, stack, shared, local = map(int, match.groups())
    return target.metadata, regs, stack, shared, local


class Stage:
    def __init__(self, fn, state):
        self.fn = fn
        self.state = state

    def __getitem__(self, grid):
        def launch(*args, **options):
            state = self.state
            name = self.fn.__name__
            print(f"{state.workload} {name} compile grid={grid}", flush=True)
            compiled = self.fn.run(*args, grid=grid, warmup=True, **options)
            print(f"{state.workload} {name} launch", flush=True)
            self.fn[grid](*args, **options)
            torch.cuda.synchronize()
            print(f"{state.workload} {name} synchronized", flush=True)
            state.stages.append((compiled, options))
            if name == PACKED[0]:
                state.partial_bytes = sum(x.numel() * x.element_size() for x in args[5:7])
            if name == "_decode" and args[12] > 1:
                state.partial_bytes = sum(x.numel() * x.element_size() for x in args[7:9])
        return launch


def checkpoint():
    q = torch.zeros((2, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((25, 1, 8, 128), device="cuda", dtype=torch.bfloat16)
    ptr = torch.tensor([0, 7, 20], device="cuda", dtype=torch.int32)
    indices = torch.arange(19, -1, -1, device="cuda", dtype=torch.int32)
    return [q, k, k.clone(), ptr, indices, 0.0883883461356163], [
        torch.empty_like(q), torch.empty((2, 32), device="cuda", dtype=torch.float32),
    ]


def main():
    problem = card.load_problem()
    scope = card.apply_workload_scope(problem)
    views = card.workload_views(problem)
    by_name = {view.get("_wl_name") or card._view_name(view): view for view in views}
    assert len(by_name) == len(views)
    names = sorted(by_name, key=lambda key: FIRST.index(key) if key in FIRST else len(FIRST))
    if not scope:
        names.append("batched-direct")
    state = SimpleNamespace()
    for name in ("_small", "_decode", "_merge", *PACKED):
        setattr(kernel, name, Stage(getattr(kernel, name), state))

    kernel_sha = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    print(f"source={kernel_sha} triton={triton.__version__} clocks={os.environ.get('LB_CLOCK_STATE')}", flush=True)
    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    activities = []

    def completed(records):
        for act in records:
            if act.kind == kind:
                activities.append((act.start, act.name, (act.grid_x, act.grid_y, act.grid_z),
                                   (act.block_x, act.block_y, act.block_z), act.stream_id,
                                   act.static_shared_memory, act.dynamic_shared_memory))

    cupti.activity_enable(kind)
    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), completed)
    totals = {}
    maximum_scratch = 0
    try:
        for name in names:
            state.workload, state.stages, state.partial_bytes = name, [], 0
            if name == "batched-direct":
                inputs, outputs = checkpoint()
            else:
                view = by_name[name]
                inputs = card.gen_inputs(view, "cuda")
                outputs = card.allocate_outputs(view, "cuda")
            q, k, _, ptr, indices, _ = inputs
            batch, count = q.shape[0], indices.numel()
            expected, chunk, slots = footprint(batch, count)
            print(f"{name} B={batch} C={count} P={k.shape[0]} chunk={chunk} slots={slots}", flush=True)
            if chunk:
                check_packed_offsets(ptr, indices, k.shape[0], chunk, slots)
            torch.cuda.synchronize()
            start = cupti.get_timestamp()
            kernel.run(*inputs, *outputs)
            end = cupti.get_timestamp()
            cupti.activity_flush_all(0)
            events = sorted(event for event in activities if start <= event[0] <= end)
            activities.clear()
            observed = [(name, grid, block[0]) for _, name, grid, block, *_ in events]
            assert observed == expected, (name, observed, expected)
            assert len({event[4] for event in events}) == 1, events
            assert len(events) == len(state.stages)
            scratch = (1 if chunk else batch) * slots * 32 * 516
            assert state.partial_bytes == scratch < 180_000_000_000, (state.partial_bytes, scratch)
            maximum_scratch = max(maximum_scratch, scratch)
            for (compiled, options), event in zip(state.stages, events):
                _, kernel_name, grid, block, _, static, dynamic = event
                assert block[1:] == (1, 1) and dynamic == compiled.metadata.shared, event
                if compiled.hash not in totals:
                    assert compiled.n_spills == 0, (name, kernel_name, compiled.n_spills)
                    local_ctas = occupied_ctas(compiled.metadata, compiled.n_regs, static)
                    meta, regs, stack, smem, local = target_resources(compiled, options)
                    target_ctas = occupied_ctas(meta, regs, smem)
                    assert min(local_ctas, target_ctas) > 0 and stack == local == 0, (meta, stack, local)
                    totals[compiled.hash] = (
                        f"{name}/{kernel_name} {grid}x{block[0]} "
                        f"dev={compiled.n_regs}/{static}+{dynamic}/{compiled.metadata.tmem_size}/{local_ctas} "
                        f"target={regs}/{smem}+{meta.shared}/{meta.tmem_size}/{target_ctas}"
                    )
            print(f"{name} stages={len(events)} scratch={scratch} scope=launch", flush=True)
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()

    print(f"source={kernel_sha} CC={torch.cuda.get_device_capability()} "
          f"workloads={len(names)} specializations={len(totals)} max_scratch={maximum_scratch}")
    print("Resource columns are registers/static+dynamic shared/TMEM/resident CTAs (conservative)")
    print("\n".join(totals.values()))
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
