"""Check the launched row kernel's reduction, resources, and launch footprint."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SASS_ROW = re.compile(r"/\*([0-9a-f]+)\*/\s*(.*?)\s*;\s*//\s*\|\s*(\d+) ([ :xv^]+)\|")
CAPS = (32, 33, 32, 32, 34, 23)
FRAGMENTS = (
    ("input through lane fold", "packed inputs, widening temporaries, FP32 adds, square sums, addresses, prefetched weights"),
    ("warp fold through first barrier", "FP32 adds, packed weights, warp sum and shuffle temporary, exchange and output addresses"),
    ("partial read through second barrier", "FP32 adds, packed weights, loaded partials and merged sum, exchange and output addresses"),
    ("total read through row scale", "FP32 adds, packed weights, broadcast sum, row scale, address and scale temporaries"),
    ("normalize and weight", "row scale, FP32 adds and normalized values, packed and widened weights, weighted values, output addresses"),
    ("pack and writeback", "remaining weighted values, packed BF16 output, output addresses"),
)


class ContractFailure(Exception):
    pass


def require(condition, detail):
    if not condition:
        raise ContractFailure(detail)


def inspect_sass(sass, ptx):
    rows = []
    for match in SASS_ROW.finditer(sass):
        pc, instruction, count, bitmap = match.groups()
        opcode = instruction.split()[int(instruction.startswith("@"))]
        live = {reg for reg, mark in enumerate(bitmap) if mark != " "}
        require(len(live) == int(count), f"inconsistent register bitmap at {pc}")
        rows.append((pc, instruction, opcode, bitmap, live))

    exchange = [(i, opcode) for i, (_, _, opcode, _, _) in enumerate(rows)
                if opcode.startswith(("STS", "LDS", "BAR"))]
    require([opcode.split(".")[0] if opcode.startswith("BAR.SYNC") else opcode
             for _, opcode in exchange] == ["STS", "BAR", "LDS", "STS", "BAR", "LDS"],
            "unexpected shared exchange order or access width")
    partial_store, barrier1, partial_load, total_store, barrier2, total_load = (i for i, _ in exchange)
    warp_fold = next(i for i, row in enumerate(rows) if row[2].startswith("SHFL"))
    scale = next(i for i, row in enumerate(rows) if row[2] == "MUFU.RSQ")
    pack = next(i for i, row in enumerate(rows) if row[2].startswith("F2FP.BF16"))
    store = next(i for i, row in enumerate(rows) if row[2].startswith("STG"))
    require(warp_fold < partial_store < barrier1 < partial_load < total_store < barrier2
            < total_load < scale < pack < store, "unexpected fold, scale, pack, or store order")
    require(rows[partial_store][1].startswith("@") and rows[partial_load][1].startswith("@")
            and rows[total_store][1].startswith("@") and not rows[total_load][1].startswith("@"),
            "unexpected exchange predication")
    require(sum(row[2].startswith("SHFL") for row in rows[warp_fold:partial_store]) == 5
            and sum(row[2].startswith("SHFL") for row in rows[partial_load:total_store]) == 2,
            "unexpected warp fold or cross-warp merge")
    ptx_exchange = [line.strip() for line in ptx.splitlines()
                    if re.search(r"(?:st|ld)\.shared|bar\.sync", line)]
    require(len(ptx_exchange) == 6 and "ld.shared.b32" in ptx_exchange[-1]
            and "[global_smem]" in ptx_exchange[-1], "unexpected PTX total broadcast address")
    merge_load_address = re.search(r"\[[^\]]+\]", rows[partial_load][1])
    merge_store_address = re.search(r"\[[^\]]+\]", rows[total_store][1])
    require(merge_load_address and merge_store_address
            and merge_load_address[0] == merge_store_address[0], "total did not reuse a partial slot")
    for label, (i, _), ptx_line in zip(("partial store", "first barrier", "partial load",
                                        "total store", "second barrier", "total load"),
                                       exchange, ptx_exchange):
        print(f"D0.2 {label}: {rows[i][0]} {rows[i][1]} | {ptx_line}")
    fold_start = next(i for i, row in enumerate(rows) if row[2] in ("FMUL2", "FFMA2"))
    for pc, instruction, opcode, _, _ in rows[fold_start:]:
        if opcode.startswith("LDG"):
            print(f"D0.2 global load during or after fold: {pc} {instruction}")
    print(f"D0.2 row scale: {rows[scale][0]} {rows[scale][1]}")

    # nvdisasm marks register definitions with ^ or x. Follow only the square
    # and sum producers, their shuffle results, and the pre-rsqrt statistic.
    # Packed add instructions use two-lane sources (.HI_LO) and stay in the
    # non-accumulator count, as does the MUFU.RSQ destination (the row scale).
    reduction = set()
    samples = []
    for i, (pc, instruction, opcode, bitmap, live) in enumerate(rows):
        # End each semantic lifetime at the handoff. SASS can keep a
        # predicated merge register live for a later conversion's dead bits.
        if i in (partial_load, total_load, scale + 1):
            reduction.clear()
        defs = {reg for reg, mark in enumerate(bitmap) if mark in "^x"}
        reduction.intersection_update(live - defs)
        lane_sum = (i < warp_fold and opcode in ("FMUL2", "FFMA2", "FADD2")
                    and ".HI_LO" not in instruction)
        warp_sum = (warp_fold <= i < total_store and
                    (opcode == "FADD" or opcode.startswith("SHFL") or i == partial_load))
        total_sum = total_load <= i < scale and (i == total_load or opcode == "FFMA")
        if lane_sum or warp_sum or total_sum:
            destination = re.search(r"\bR(\d+)\b", instruction.split(",")[0])
            if opcode.startswith("SHFL"):
                destination = re.search(r"\bR(\d+)\b", instruction.split(",")[1])
            require(destination is not None, f"missing reduction destination at {pc}")
            reg = int(destination[1])
            reduction.add(reg)
            if lane_sum:
                reduction.add(reg + 1)
        samples.append((len(live - reduction), len(live), pc, instruction, bitmap, sorted(reduction & live)))

    bounds = (0, warp_fold, barrier1 + 1, barrier2 + 1, scale + 1, pack, len(rows))
    peaks = []
    for k, (label, fragments) in enumerate(FRAGMENTS):
        segment = samples[bounds[k]:bounds[k + 1]]
        peak, total, pc, instruction, bitmap, accum = max(segment)
        raw_peak = max(sample[1] for sample in segment)
        print(f"D0.2 {label}: fragments={fragments}; peak_gpr={raw_peak}; "
              f"peak_non_accumulator_gpr={peak}/{CAPS[k]}; "
              f"peak_row={pc} {instruction}; live={total} [{bitmap.rstrip()}]; accumulator_regs={accum}")
        require(peak <= CAPS[k], f"{label} exceeded cap ({peak} > {CAPS[k]})")
        peaks.append((peak, raw_peak))
    schedule = " -> ".join(f"{rows[i][0]}:{opcode}" for i, opcode in exchange)
    return schedule, peaks


def trace_launch(cupti, call, synchronize):
    activities = []
    kind = cupti.ActivityKind.CONCURRENT_KERNEL

    def complete(records):
        for record in records:
            if record.kind == kind:
                activities.append({
                    "name": record.name,
                    "grid": (record.grid_x, record.grid_y, record.grid_z),
                    "block": (record.block_x, record.block_y, record.block_z),
                    "regs": record.registers_per_thread,
                    "static_shared": record.static_shared_memory,
                    "dynamic_shared": record.dynamic_shared_memory,
                    "local_per_thread": record.local_memory_per_thread,
                })

    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
        call()
        synchronize()
        cupti.activity_flush_all(0)
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()
    return activities


def main():
    from cupti import cupti
    import torch
    import triton
    from kernel import _fused_add_rmsnorm, run

    card = json.loads((ROOT / "eval" / "leaderboard" / "problem.json").read_text())
    width = card["definition"]["axes"]["hidden_size"]["value"]
    representative = card["group"][0]["workload"]["axes"]["batch_size"]
    options = {"device": "cuda", "dtype": torch.bfloat16}
    weight = torch.zeros((width,), **options)
    batches = []
    for workload in card["group"]:
        batch = workload["workload"]["axes"]["batch_size"]
        hidden = torch.zeros((batch, width), **options)
        residual = torch.zeros_like(hidden)
        output = torch.empty_like(hidden)
        run(hidden, residual, weight, output)
        torch.cuda.synchronize()
        batches.append(batch)
        print(f"smoke {workload['name']}: {batch}x{width} launch completed")
        if batch == representative:
            representative_args = (hidden, residual, weight, output)

    trace = trace_launch(cupti, lambda: run(*representative_args), torch.cuda.synchronize)
    print(f"warmed representative CUDA activity: {trace}")
    require(len(trace) == 1, f"expected one kernel, got {len(trace)}")
    activity = trace[0]
    require(activity["grid"] == (representative, 1, 1) and activity["block"] == (128, 1, 1),
            "unexpected representative launch footprint")
    cache = _fused_add_rmsnorm.device_caches[torch.cuda.current_device()][0]
    require(len(cache) == 1, f"expected one row specialization, got {len(cache)}")
    compiled = next(iter(cache.values()))
    if hasattr(compiled, "result"):
        compiled = compiled.result()
    metadata = compiled.metadata
    cubin = compiled.asm["cubin"]
    print(f"triton={triton.__version__} capability={torch.cuda.get_device_capability()} "
          f"cubin_sha256={hashlib.sha256(cubin).hexdigest()} "
          f"kernel_sha256={hashlib.sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()}")
    print(f"compiled registers={compiled.n_regs} spills={compiled.n_spills} "
          f"reduction_shared={metadata.shared} tensor_memory={metadata.tmem_size} "
          f"global_scratch={metadata.global_scratch_size}")
    require(metadata.num_warps == 4 and metadata.num_stages == 1
            and metadata.shared == activity["dynamic_shared"] == 16
            and metadata.tmem_size == 0 and metadata.global_scratch_size == 0,
            "unexpected launch resources")
    require(compiled.n_regs == activity["regs"] <= 255 and compiled.n_spills == 0
            and activity["local_per_thread"] == 0, "unexpected registers or local memory")
    with tempfile.TemporaryDirectory(dir=ROOT / "notes") as scratch:
        image = Path(scratch) / "row.cubin"
        image.write_bytes(cubin)
        sass = subprocess.check_output(["nvdisasm", "-c", "-lrm", "narrow", str(image)], text=True)
    schedule, peaks = inspect_sass(sass, compiled.asm["ptx"])
    adjusted, raw = zip(*peaks)
    print(f"M0 smoke completed {width}-column launches for batches {batches}. "
          f"One warmed representative launch: grid={activity['grid']} block={activity['block']}.")
    print(f"D0.2 registers/thread={compiled.n_regs}, spills={compiled.n_spills}, "
          f"static_shared={activity['static_shared']}, dynamic_shared={metadata.shared}. "
          f"Exchange order: {schedule}. "
          f"Live GPR by segment: raw={raw}, non_accumulator={adjusted}, caps={CAPS}.")


if __name__ == "__main__":
    try:
        main()
    except ContractFailure as exc:
        print(f"contract failure: {exc}")
        print("PROBE FAIL max_diff=n/a")
    else:
        print("PROBE PASS max_diff=n/a")
