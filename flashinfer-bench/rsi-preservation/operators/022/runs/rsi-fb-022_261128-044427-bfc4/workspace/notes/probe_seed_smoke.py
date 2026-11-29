"""Certify the frozen seed's launch footprint and grading-target compilation."""

import contextlib
import hashlib
import io
import math
from pathlib import Path
import random
import re
import sys
import tempfile

import torch
import triton
from cupti import cupti
from triton.backends.compiler import GPUTarget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))

import kernel
import leaderboard as card


SEED_SHA = "8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61"


def compile_b200(source, rows, warps, stages):
    log = io.StringIO()
    with triton.knobs.compilation.scope(), triton.knobs.nvidia.scope():
        triton.knobs.compilation.always_compile = True
        triton.knobs.nvidia.dump_ptxas_log = True
        with contextlib.redirect_stdout(log):
            compiled = triton.compile(
                source,
                target=GPUTarget("cuda", 100, 32),
                options={"num_warps": warps, "num_stages": stages},
            )

    ptxas = log.getvalue()
    register_count = re.search(r"Used (\d+) registers", ptxas)
    spill_counts = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", ptxas)
    if register_count is None or spill_counts is None:
        raise RuntimeError(f"Missing ptxas resource report: {ptxas}")
    registers = int(register_count[1])
    spills = tuple(map(int, spill_counts.groups()))
    metadata = compiled.metadata
    threads = 32 * warps
    registers_per_cta = math.ceil(registers / 8) * 8 * threads
    assert 0 < registers <= 255 and 0 < threads <= 1024
    assert metadata.shared == (16 if rows == 1 else 0)
    assert metadata.num_ctas == 1 and not getattr(metadata, "tmem_size", 0)
    assert metadata.num_warps == warps and metadata.num_stages == stages
    assert compiled.asm["cubin"].startswith(b"\x7fELF")
    resident_cta_bound = min(32, 2048 // threads, 65536 // registers_per_cta)
    assert resident_cta_bound > 0
    print(f"B200 rows_per_cta={rows} sig={source.signature} constexprs={source.constants} "
          f"warps={warps} stages={stages} regs_per_thread={registers} "
          f"dynamic_smem={metadata.shared} spill_bytes={spills} "
          f"resident_cta_upper_bound={resident_cta_bound}", flush=True)


def smoke():
    assert hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest() == SEED_SHA
    device = torch.device("cuda")
    capability = torch.cuda.get_device_capability(device)
    print(f"development_device={torch.cuda.get_device_name(device)} capability={capability} "
          f"triton={triton.__version__} seed_sha256={SEED_SHA}", flush=True)

    views = {view["_wl_name"]: view for view in card.workload_views(card.load_problem())}
    cases = []
    for name in ("wl3", "wl2", *views):
        view = views[name]
        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        torch.cuda.manual_seed_all(card.SOL_SEED)
        tensors = (*card.gen_inputs(view, device), *card.allocate_outputs(view, device))
        cases.append((name, view["workload"]["uuid"], tensors))
    torch.cuda.synchronize()

    activities = []
    kind = cupti.ActivityKind.CONCURRENT_KERNEL

    def complete(records):
        for record in records:
            if record.kind == kind:
                grid = (record.grid_x, record.grid_y, record.grid_z)
                block = (record.block_x, record.block_y, record.block_z)
                activities.append((record.start, record.name, grid, block,
                                   record.registers_per_thread, record.dynamic_shared_memory))

    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
        for name, uuid, tensors in cases:
            shapes = tuple(tuple(t.shape) for t in tensors)
            strides = tuple(t.stride() for t in tensors)
            dtypes = tuple(str(t.dtype).removeprefix("torch.") for t in tensors)
            alignment = tuple(t.data_ptr() % 16 for t in tensors)
            n = shapes[0][0]
            print(f"{name} {uuid} shapes={shapes} strides={strides} dtypes={dtypes} "
                  f"pointer_mod_16={alignment}", flush=True)
            assert shapes == ((n, 512), (512,), (n, 512))
            assert strides == ((512, 1), (1,), (512, 1))
            assert dtypes == ("bfloat16",) * 3 and alignment == (0, 0, 0)
            kernel.run(*tensors)
            torch.cuda.synchronize()
    finally:
        cupti.activity_flush_all(0)
        cupti.activity_disable(kind)
        cupti.finalize()

    assert len(activities) == len(cases), activities
    for (name, _, tensors), (_, symbol, grid, block, registers, shared) in zip(cases, sorted(activities)):
        n = tensors[0].shape[0]
        rows = 1 if n <= 64 else 4 if n <= 1024 else 8
        print(f"{name} synchronized kernel_count=1 grid={grid} block={block} "
              f"rows_per_cta={rows} warps=4 stages=1 regs_per_thread={registers} "
              f"dynamic_smem={shared}", flush=True)
        assert kernel._rmsnorm.__name__ in symbol
        assert grid == (math.ceil(n / rows), 1, 1) and block == (128, 1, 1)

    jit = kernel._rmsnorm
    rows_path = (jit.arg_names.index("ROWS"),)
    device_cache = jit.device_caches[torch.cuda.current_device()][0]
    assert {item.src.constants[rows_path] for item in device_cache.values()} == {1, 4, 8}
    for compiled in device_cache.values():
        source = compiled.src
        rows = source.constants[rows_path]
        assert all(source.signature[name] == "*bf16" for name in jit.arg_names[:3])
        compile_b200(source, rows, compiled.metadata.num_warps, compiled.metadata.num_stages)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".seed-smoke-", dir=ROOT) as scratch:
        tempfile.tempdir = scratch
        with triton.knobs.cache.scope():
            triton.knobs.cache.dir = str(Path(scratch) / "triton")
            smoke()
    print("PROBE PASS max_diff=n/a")
