"""D0.1 synchronized launch smoke for the full-coverage B200 seed."""

from functools import partial
from pathlib import Path
import re
import sys
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
import leaderboard as card


def report(message):
    print(message, file=sys.stderr, flush=True)


def inspect_launch(launches, name, launch, *args, grid, warmup, **kwargs):
    launches.append((name, grid, kwargs, None))
    compiled = launch(*args, grid=grid, warmup=True, **kwargs)
    launches[-1] = (name, grid, kwargs, compiled)
    return compiled


def smoke(view, allocation, tensors):
    batch, hidden = tensors[0].shape
    label = f"{view['_wl_name']}/{allocation}"
    stage = "dispatch/compile"
    launches = []
    details = None
    try:
        with (
            patch.object(kernel._rms_rows, "run", partial(
                inspect_launch, launches, "_rms_rows", kernel._rms_rows.run,
            )),
            patch.object(kernel._rms_stream, "run", partial(
                inspect_launch, launches, "_rms_stream", kernel._rms_stream.run,
            )),
        ):
            kernel.run(*tensors)

        stage = "dispatch contract"
        if len(launches) != 1:
            raise RuntimeError(f"expected one dispatch, got {len(launches)}")
        name, grid, knobs, compiled = launches[0]
        if name == "_rms_rows":
            shards = knobs["SHARDS"]
            if grid != (batch, shards) or hidden % shards or knobs["HIDDEN"] != hidden:
                raise RuntimeError(f"row shard coverage mismatch for grid {grid}")
        else:
            rows = knobs["ROWS"]
            if (grid != ((batch + rows - 1) // rows,) or knobs["HIDDEN"] != hidden
                    or knobs["EVEN_TILE"] != (batch % rows == 0)
                    or any(not t.is_contiguous() or t.data_ptr() % 32 for t in tensors)):
                raise RuntimeError(f"stream coverage or alignment mismatch for grid {grid}")
        if batch == 1 and (name, grid, knobs["num_warps"], knobs["num_stages"]) != (
            "_rms_rows", (1, 4), 8, 1,
        ):
            raise RuntimeError("batch-one dispatch differs from the staged seed")

        stage = "binary load/resources"
        _ = compiled.run  # Initialize the driver handles and populate register metadata.
        metadata = compiled.metadata
        target = re.search(r"(?m)^\s*\.target\s+(\S+)", compiled.asm["ptx"])[1]
        block = metadata.num_warps * 32
        registers_per_warp = ((compiled.n_regs * 32 + 255) // 256) * 256
        registers_per_cta = registers_per_warp * metadata.num_warps
        tmem = getattr(metadata, "tmem_size", 0) or 0
        if (block > 1024 or compiled.n_regs > 255 or registers_per_cta > 65536
                or metadata.shared > 48 * 1024 or metadata.num_ctas != 1 or tmem):
            raise RuntimeError(f"resource contract mismatch: {metadata}, regs={compiled.n_regs}")
        resident = min(32, 2048 // block, 65536 // max(1, registers_per_cta))
        if metadata.shared:
            shared_per_cta = ((metadata.shared + 255) // 256) * 256
            resident = min(resident, (228 * 1024) // shared_per_cta)
        details = (f"{label} {name} grid={grid} block={block} target={target} "
                   f"regs={compiled.n_regs} spills={compiled.n_spills} shared={metadata.shared} "
                   f"tmem={tmem} resident_cta_bound={resident}")

        stage = "pre-launch synchronization"
        torch.cuda.synchronize()
        stage = "profiler start"
        with profile(activities=[ProfilerActivity.CUDA]) as trace:
            stage = "launch"
            kernel.run(*tensors)
            stage = "synchronization"
            torch.cuda.synchronize()
        stage = "activity count"
        activities = card._kernel_events(trace)
        if len(activities) != 1 or name not in activities[0][0]:
            raise RuntimeError(f"expected one completed {name} activity, got {activities}")

        report(f"{details} completed_kernels=1")
        return True
    except Exception as error:
        report(f"{label} failed at {stage}: {type(error).__name__}: {error}")
        if details:
            report(details)
        for name, grid, knobs, _ in launches:
            report(f"{label} selected {name} grid={grid} knobs={knobs}")
        return False


def describe(view, allocation, tensors):
    layouts = []
    for tensor in tensors:
        pointer = tensor.data_ptr()
        alignment = pointer & -pointer
        layouts.append((tuple(tensor.shape), str(tensor.dtype), tensor.stride(),
                        tensor.storage_offset(), alignment))
    report(f"{view['_wl_name']}/{allocation} X,W,Y "
           f"(shape,dtype,stride,offset_elements,alignment_bytes)={layouts}")


def main():
    report("B200 seed 106629: SOL 0.677491, 7/7; trial 106672: SOL 0.574485, "
           "wl1 b8b3dda7-8959-4a11-bd6a-59863bc6fffc RUNTIME_ERROR; "
           "exact reproduction blocked by unavailable trial source")
    torch.manual_seed(card.SOL_SEED)
    card._apply_b200_memory_cap()
    problem = card.load_problem()
    # Check the failed workload first against the unshifted and timed allocations.
    views = sorted(card.workload_views(problem), key=lambda view: view["_wl_name"] != "wl1")
    for view in views:
        tensors = card.gen_inputs(view, "cuda") + card.allocate_outputs(view, "cuda")
        describe(view, "correctness", tensors)
        if not smoke(view, "correctness", tensors):
            return False

        pool = card._Shifted(tensors, card.SOL_WARMUP + card.SOL_ITERS + 1, card.SOL_SEED)
        pool.i = card.SOL_WARMUP
        shifted = pool.next()
        describe(view, "shifted", shifted)
        if not smoke(view, "shifted", shifted):
            return False
        del shifted, pool, tensors
    return True


if __name__ == "__main__":
    print(f"PROBE {'PASS' if main() else 'FAIL'} max_diff=n/a", flush=True)
