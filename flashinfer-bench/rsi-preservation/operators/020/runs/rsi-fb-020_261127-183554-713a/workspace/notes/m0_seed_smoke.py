"""Run the seed's real DPS entry and trace one warm call per dispatch regime."""

import hashlib
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

SEED_HASH = "74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231"
CASES = (("wl3", 80, 16, 4), ("wl4", 901, 32, 4), ("wl8", 14107, 32, 8))
FAMILIES = ("_clear", "_route", "_plan", "_gemm", "_swiglu", "_gemm", "_finish")


def trace_launches(cupti, call, synchronize):
    kinds = cupti.ActivityKind
    activities = (kinds.CONCURRENT_KERNEL, kinds.MEMCPY, kinds.MEMSET)
    rows = []

    def complete(records):
        for record in records:
            if record.kind == kinds.CONCURRENT_KERNEL:
                rows.append((record.start, record.name,
                             (record.grid_x, record.grid_y, record.grid_z),
                             (record.block_x, record.block_y, record.block_z),
                             record.registers_per_thread, record.static_shared_memory,
                             record.dynamic_shared_memory))
            elif record.kind in activities:
                name = "MEMCPY" if record.kind == kinds.MEMCPY else "MEMSET"
                rows.append((record.start, name, None, None, 0, 0, 0))

    enabled = []
    try:
        for activity in activities:
            cupti.activity_enable(activity)
            enabled.append(activity)
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
        call()
        synchronize()
    finally:
        if enabled:
            try:
                cupti.activity_flush_all(0)
            finally:
                for activity in enabled:
                    cupti.activity_disable(activity)
                cupti.finalize()
    return [record[1:] for record in sorted(rows, key=lambda row: row[0])]


def expected_launches(tokens, projection_rows, activation_rows, persistent_ctas):
    capacity = 8 * tokens
    tiles = math.ceil(capacity / projection_rows) + 32
    output = (math.ceil(tokens * 7168 / 2048), 1, 1)
    activation = ((persistent_ctas, 1, 1) if activation_rows == 8
                  else (math.ceil(capacity / activation_rows), 16, 1))
    grids = (output, (tokens, 1, 1), (32, 1, 1), (tiles * 32, 1, 1),
             activation, (tiles * 56, 1, 1), output)
    return [(family, grid, (32 if family == "_plan" else 128, 1, 1))
            for family, grid in zip(FAMILIES, grids)]


def check_resources(trace, cache):
    # The fresh cache contains the specializations compiled for these launches.
    compiled = []
    for path in sorted(cache.glob("*/*.json")):
        metadata = json.loads(path.read_text())
        if metadata.get("name") in FAMILIES:
            compiled.append((metadata["name"], metadata.get("tmem_size"),
                             metadata.get("num_ctas", 1)))
    fits = all(0 <= regs <= 255 and regs * math.prod(block) <= 65536
               and static <= 48 * 1024 and static + dynamic <= 227 * 1024
               for _, _, block, regs, static, dynamic in trace if block is not None)
    fits &= all((columns is None or 0 <= columns <= 512) and 1 <= ctas <= 8
                for _, columns, ctas in compiled)
    return fits, compiled


def main(cache):
    import torch
    from cupti import cupti
    from leaderboard import (
        SOL_SEED, allocate_outputs, gen_inputs, load_entry, load_problem, workload_views,
    )

    source = ROOT / "kernel.py"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != SEED_HASH:
        raise RuntimeError(f"unexpected seed SHA-256 {source_hash}")

    problem = load_problem()
    views = {view["_wl_name"]: view for view in workload_views(problem)}
    run = load_entry(source, problem["entry"])
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    limit = 180_000_000_000
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit / props.total_memory), device)
    effective_sms = max(1, min(props.multi_processor_count, int(os.environ["FK_TARGET_SMS"])))
    print(f"M0 seed={source_hash} device={props.name} effective_sms={effective_sms}", flush=True)

    verdicts = []
    trace = []
    for name, tokens, projection_rows, activation_rows in CASES:
        print(f"M0 workload={name} tokens={tokens}", flush=True)
        view = views[name]
        random.seed(SOL_SEED)
        torch.manual_seed(SOL_SEED)
        inputs = gen_inputs(view, device)
        outputs = allocate_outputs(view, device)
        if inputs[0].shape[0] != tokens:
            raise RuntimeError(f"{name} has unexpected sequence length {inputs[0].shape[0]}")

        def call():
            run(*inputs, *outputs)

        call()
        torch.cuda.synchronize(device)
        verdicts.append((f"{name} DPS smoke", True))
        launches = trace_launches(cupti, call, lambda: torch.cuda.synchronize(device))
        trace.extend(launches)
        observed = [row[:3] for row in launches]
        expected = expected_launches(tokens, projection_rows, activation_rows, 8 * effective_sms)
        geometry = [f"{family}:{grid}/{block}" for family, grid, block in observed]
        resources = [f"{regs}/{static}+{dynamic}" for _, _, _, regs, static, dynamic in launches]
        print(f"M0 {name} grid/block " + " ".join(geometry))
        print(f"M0 {name} regs/thread and static+dynamic bytes " + " ".join(resources))
        if observed != expected:
            print(f"M0 {name} expected {expected}")
        verdicts.append((f"{name} ordered launch footprint", observed == expected))
        del inputs, outputs

    fits, compiled = check_resources(trace, cache)
    tmem = sorted({(name, columns) for name, columns, _ in compiled if columns is not None})
    peak = torch.cuda.max_memory_reserved(device)
    print(f"M0 TMEM columns by compiled family={tmem or 'unavailable'} "
          f"peak_torch_reserved_bytes={peak}")
    verdicts.append(("B200 compiled resource ceilings", fits and peak <= limit))
    for contract, passed in verdicts:
        print(f"M0 contract={contract}")
        print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    os.environ.setdefault("FK_TARGET_SMS", "148")
    with tempfile.TemporaryDirectory(prefix=".m0-triton-", dir=ROOT) as directory:
        os.environ["TRITON_CACHE_DIR"] = directory
        main(Path(directory))
