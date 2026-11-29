"""D1.1 replay for B200 submission 107612 (0.934669 SOL, 29/30 timed)."""

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "prior" / "submission.py"
SEED_SHA = "be12ddde25ccabb249f8d2a118c24d0458d4201d071f16ba0e2029a97ec576f2"
UUID = "80999dca-1e0e-419d-bc3e-57f1ad13515a"


def replay(mode, stages):
    import torch
    import triton

    sys.path.insert(0, str(ROOT / "eval"))
    import leaderboard as card

    print("phase=setup", flush=True)
    assert hashlib.sha256(SEED.read_bytes()).hexdigest() == SEED_SHA
    spec = importlib.util.spec_from_file_location("grouped_seed", SEED)
    seed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seed)
    problem = next(view for view in card.workload_views(card.load_problem())
                   if view["workload"]["uuid"] == UUID)
    random.seed(card.SOL_SEED)
    torch.manual_seed(card.SOL_SEED)
    torch.cuda.manual_seed_all(card.SOL_SEED)
    device = torch.device("cuda")
    inputs = card.gen_inputs(problem, device)
    outputs = card.allocate_outputs(problem, device)
    args = inputs + outputs
    names = [*problem["definition"]["inputs"], *problem["definition"]["outputs"]]
    layout = {name: (str(t.dtype), list(t.shape), list(t.stride()), t.data_ptr() % 256)
              for name, t in zip(names, args) if isinstance(t, torch.Tensor)}
    page_table = [t.cpu().tolist() for t in inputs[3:6]]
    page_sha = hashlib.sha256(json.dumps(page_table).encode()).hexdigest()
    torch.cuda.synchronize()
    print(f"uuid={UUID} seed={SEED_SHA} device={torch.cuda.get_device_name()} "
          f"capability={torch.cuda.get_device_capability()} triton={triton.__version__} "
          f"page_table_sha256={page_sha} layout_mod256={layout}", flush=True)

    total = inputs[0].shape[0]
    keys = inputs[5].numel()
    batch = inputs[3].numel() - 1
    clear_rows, key_tile, warps = 8, 32, 4
    grid = (keys * 4 + triton.cdiv(total, clear_rows),)
    assert grid == (1416,)
    tail = (total, batch, keys, clear_rows, key_tile, triton.next_power_of_2(batch))
    options = {"num_warps": warps, "num_stages": stages}

    def kernel_args(q, k, v, qo, ko, idx, scale, out, lse):
        return (q, k, v, qo, ko, idx, out, lse, scale, *tail)

    def launch(*buffers):
        return seed._sparse[grid](*kernel_args(*buffers), **options)

    print("phase=compile", flush=True)
    compiled = seed._sparse.warmup(*kernel_args(*args), grid=grid, **options)
    meta = compiled.metadata
    assert (meta.num_stages, meta.num_warps) == (stages, warps)
    ir = compiled.asm["ttgir"]
    copies = ir.count("ttg.async_copy_global_to_local")
    assert (copies > 0) == (stages == 3)
    precision = re.findall(r"\bmma\.sync\.aligned\.[\w.]+", compiled.asm["ptx"])
    assert precision and all(".f32.bf16.bf16.f32" in op for op in precision)
    cubin_sha = hashlib.sha256(compiled.asm["cubin"]).hexdigest()
    print(f"cubin_sha256={cubin_sha} stages={meta.num_stages} grid={grid} "
          f"key_tile={key_tile} clear_rows={clear_rows} dynamic_shared={meta.shared} "
          f"tmem_columns={meta.tmem_size} async_copies={copies} "
          f"mma={sorted(set(precision))}", flush=True)

    print("phase=launch", flush=True)
    if mode == "timing":
        from cupti import cupti

        kind = cupti.ActivityKind.CONCURRENT_KERNEL
        activities = []

        def complete(records):
            activities.extend((r.name, (r.grid_x, r.grid_y, r.grid_z),
                               (r.block_x, r.block_y, r.block_z), r.registers_per_thread,
                               r.static_shared_memory, r.dynamic_shared_memory)
                              for r in records if r.kind == kind)

        cupti.activity_enable(kind)
        try:
            cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
            launched = launch(*args)
            print("phase=synchronize", flush=True)
            torch.cuda.synchronize()
            cupti.activity_flush_all(0)
        finally:
            cupti.activity_disable(kind)
            cupti.finalize()
        print(f"observed_launches={activities}", flush=True)
        assert len(activities) == 1
        name, actual_grid, block, regs, _, dynamic = activities[0]
        assert "_sparse" in name and actual_grid == (*grid, 1, 1)
        assert block == (128, 1, 1) and (regs, dynamic) == (launched.n_regs, meta.shared)
    else:
        launched = launch(*args)
        print("phase=synchronize", flush=True)
        torch.cuda.synchronize()

    assert hashlib.sha256(launched.asm["cubin"]).hexdigest() == cubin_sha
    print(f"phase=synchronized registers_per_thread={launched.n_regs} "
          f"rounded_registers_per_cta={triton.cdiv(launched.n_regs * 32, 256) * 256 * warps} "
          f"local_words_per_thread={launched.n_spills}", flush=True)
    if mode == "timing":
        print("phase=timing_activity", flush=True)
        timer, basis = card.choose_timer(problem["suite"])
        assert basis == card.BASIS_CUPTI
        ms = card._time_once(problem["suite"], timer, launch, inputs, outputs, device,
                             warmup=card.SOL_WARMUP, iters=card.SOL_ITERS, seed=card.SOL_SEED)
        assert math.isfinite(ms) and ms > 0
        print(f"phase=timing_complete timer={timer}", flush=True)


def check(mode, stages):
    env = os.environ.copy()
    env.update(TRITON_DISABLE_LINE_INFO="0", PYTHONDONTWRITEBYTECODE="1",
               TRITON_CACHE_DIR=str(ROOT / f".wl22-depth-{mode}-{stages}-cache"))
    command = [sys.executable, str(Path(__file__).resolve()), mode, str(stages)]
    if mode == "memcheck":
        command = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
                   "--kernel-name", "kns=_sparse", *command]
    print(f"=== {mode} stages={stages} ===", flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = result.stdout
    for line in log.splitlines():
        if not line.startswith("========="):
            print(line)
    fault = re.search(r"^========= Invalid .*?(?=^=========[ \t]*$|^========= ERROR SUMMARY|\Z)",
                      log, re.MULTILINE | re.DOTALL)
    summary = re.search(r"^========= ERROR SUMMARY: (\d+) errors?.*$", log, re.MULTILINE)
    if fault:
        print(fault.group().rstrip())
    if summary:
        print(summary.group())
    if mode == "memcheck" and not summary:
        print(f"memcheck produced no error summary, exit={result.returncode}", flush=True)
        return None
    phase = "synchronized" if mode == "memcheck" else "timing_complete"
    passed = result.returncode == 0 and f"phase={phase} " in log
    if summary:
        passed = passed and int(summary.group(1)) == 0
    print(f"replay={mode} stages={stages} {'passed' if passed else 'failed'}", flush=True)
    if not passed and "phase=launch\n" not in log:
        return None
    return passed


if __name__ == "__main__":
    if len(sys.argv) > 1:
        replay(sys.argv[1], int(sys.argv[2]))
    else:
        clean = {stages: check("memcheck", stages) for stages in (3, 1)}
        timed = {stages: clean[stages] and check("timing", stages) for stages in (3, 1)}
        if timed[1] is None:
            raise SystemExit(1)
        print(f"PROBE {'PASS' if timed[1] else 'FAIL'} max_diff=n/a")
