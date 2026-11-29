"""Exercise the official seed's destination-passing launch contract on the card inputs."""

import hashlib
import math
import os
from pathlib import Path
import re
import sys
import traceback

from cupti import cupti
import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


SEED = "74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231"
ORDER = ("_clear", "_route", "_plan", "_gemm", "_swiglu", "_gemm", "_finish")


class RecordLaunch:
    def __init__(self, jit, launches):
        self.jit = jit
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.jit[grid](*args, **kwargs)
            self.launches.append((self.jit.__name__, grid, kwargs["num_warps"], compiled))
            return compiled

        return launch


def expected_launches(tokens, sms):
    capacity = tokens * 8
    tile_m = 16 if tokens <= 80 else 32
    tiles = math.ceil(capacity / tile_m) + 32
    output_grid = (math.ceil(tokens * 7168 / 2048),)
    gate_grid = (math.ceil(capacity / 4), 16) if tokens < 2048 else (8 * sms,)
    grids = (output_grid, (tokens,), (32,), (32 * tiles,), gate_grid, (56 * tiles,), output_grid)
    return list(zip(ORDER, grids, (4, 4, 1, 4, 4, 4, 4)))


def trace_warmed_call(args):
    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    events = []

    def complete(records):
        for record in records:
            if record.kind == kind:
                events.append((record.start, record.name,
                               (record.grid_x, record.grid_y, record.grid_z),
                               (record.block_x, record.block_y, record.block_z)))

    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
        kernel.run(*args)
        torch.cuda.synchronize()
        cupti.activity_flush_all(0)
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()
    return [(name, grid, block) for _, name, grid, block in sorted(events)]


def check_token_prologue(compiled):
    ir = compiled.asm["ttgir"]
    loop_start = ir.index("scf.for")
    reads = list(re.finditer(r"(?m)^\s*%token\w*\s*=\s*tt\.load\b", ir))
    assert reads and all(read.start() < loop_start for read in reads), compiled.hash
    return len(reads)


def resources(compiled):
    metadata = compiled.metadata
    warps = metadata.num_warps
    registers = compiled.n_regs
    shared = metadata.shared
    columns = metadata.tmem_size or 0
    assert 0 < warps * 32 <= 1024 and metadata.num_ctas == 1
    assert 0 <= registers <= 255 and 0 <= shared <= 227 * 1024 and 0 <= columns <= 512

    # Account for allocation granularity and the driver's reserved shared memory.
    allocated_regs = warps * (math.ceil(registers / 8) * 256)
    allocated_shared = math.ceil(shared / 256) * 256 + 1024
    allocated_tmem = max(32, triton.next_power_of_2(columns)) if columns else 0
    limits = [32, 64 // warps, 228 * 1024 // allocated_shared]
    if allocated_regs:
        limits.append(65536 // allocated_regs)
    if allocated_tmem:
        limits.append(512 // allocated_tmem)
    resident_bound = min(limits)
    assert resident_bound >= 1
    return registers, shared, columns, compiled.n_spills, resident_bound


def main():
    source_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert source_hash == SEED, source_hash
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 180_000_000_000 / props.total_memory), device)
    actual_sms = props.multi_processor_count
    os.environ.setdefault("FK_TARGET_SMS", "148")
    sms = max(1, min(actual_sms, int(os.environ.get("FK_TARGET_SMS") or actual_sms)))
    workloads = workload_views(load_problem())
    assert len(workloads) == 19
    launches = []
    binaries = {}
    first_projections = {}
    traced = {}
    for name in dict.fromkeys(ORDER):
        setattr(kernel, name, RecordLaunch(getattr(kernel, name), launches))

    with torch.no_grad():
        for view in workloads:
            name = view["_wl_name"]
            torch.manual_seed(200)
            inputs = gen_inputs(view, device)
            args = inputs + allocate_outputs(view, device)
            tokens = args[0].shape[0]
            expected = expected_launches(tokens, sms)
            launches.clear()
            kernel.run(*args)
            torch.cuda.synchronize()
            assert [entry[:3] for entry in launches] == expected, (name, expected, launches)
            for stage, (family, _, warps, compiled) in enumerate(launches):
                digest = hashlib.sha256(compiled.asm["cubin"]).hexdigest()[:8]
                if compiled.hash not in binaries:
                    assert compiled.metadata.num_warps == warps
                    binaries[compiled.hash] = (family, digest, *resources(compiled))
                if stage == 3 and compiled.hash not in first_projections:
                    first_projections[compiled.hash] = (digest, check_token_prologue(compiled))

            regime = "sparse" if tokens <= 80 else "direct" if tokens < 2048 else "persistent"
            if regime not in traced:
                expected_trace = [(family, grid + (1,) * (3 - len(grid)), (32 * warps, 1, 1))
                                  for family, grid, warps in expected]
                trace = trace_warmed_call(args)
                assert trace == expected_trace, (name, trace, expected_trace)
                traced[regime] = (name, [grid[:2] if grid[1] != 1 else grid[0] for _, grid, _ in trace])
            print(f"WORKLOAD {name} tokens={tokens} completed", flush=True)
            del inputs, args

    assert len(traced) == 3
    peak = torch.cuda.max_memory_allocated(device)
    assert peak < 180_000_000_000
    print(f"SEED {source_hash} target={triton.runtime.driver.active.get_current_target()} "
          f"triton={triton.__version__} sms={sms}/{actual_sms} peak_allocator={peak} "
          f"clocks={os.environ.get('LB_CLOCK_STATE', 'unknown')}")
    for family in dict.fromkeys(ORDER):
        rows = [row[1:] for row in binaries.values() if row[0] == family]
        print(f"RES {family} [cubin,regs,shared,tmem,spills,cta_bound] {rows}")
    print(f"TOKEN LOADS BEFORE LOOP {list(first_projections.values())}")
    print(f"TRACE warmed grids {traced}")
    print(f"COVERAGE workloads={len(workloads)} specializations={len(binaries)}")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except AssertionError:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a")
