"""Certify the staged entry point's launch sequence on the frozen workload group."""

import re
import sys
from collections import Counter
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import kernel
import leaderboard as card


ENTRY_POINTS = {
    fn.__name__: fn for fn in (kernel._one_query, kernel._sparse, kernel._gather, kernel._dense)
}
B200 = GPUTarget("cuda", 100, 32)
B200_HBM_LIMIT = 180_000_000_000


def expected_kernels(view):
    axes = view["workload"]["axes"]
    batch = axes["len_indptr"] - 1
    queries = axes["total_q"]
    keys = axes["num_kv_indices"]
    if batch == queries == 1 and 2 < keys <= 64:
        return ("_one_query",)
    if keys < 256:
        return ("_sparse",)
    return ("_gather", "_dense")


def gpu_activity(call, cupti):
    if cupti is None:
        return card._profile(call)
    with card._cupti_collect(cupti, [cupti.ActivityKind.CONCURRENT_KERNEL]) as records:
        call()
        torch.cuda.synchronize()
    return sorted(records, key=lambda record: (record[1], record[2]))


def launch_check(view, device, cupti):
    inputs = card.gen_inputs(view, device)
    outputs = card.allocate_outputs(view, device)
    args = (*inputs, *outputs)

    def call():
        kernel.run(*args)

    call()
    torch.cuda.synchronize()
    expected = expected_kernels(view)
    activity = gpu_activity(call, cupti)
    observed = tuple(
        next((entry for entry in ENTRY_POINTS if re.search(rf"(?<!\w){entry}(?!\w)", name)), name)
        for name, _, _ in activity
    )
    if observed != expected or any(end <= start for _, start, end in activity):
        raise ValueError(f"expected {expected}, observed {activity}")
    return observed


def resource_check(compiled):
    meta = compiled.metadata
    threads = meta.num_warps * meta.target.warp_size
    columns = meta.tmem_size or 0
    if not (1 <= threads <= 1024 and 1 <= meta.num_ctas <= 8
            and 0 <= meta.shared <= 227 * 1024 and 0 <= columns <= 512):
        raise ValueError(f"{compiled.name} exceeds B200 CTA limits: {meta}")
    # Warps, threads, shared memory and tensor memory independently bound residency.
    limits = [32, 64 // meta.num_warps, 2048 // threads]
    if meta.shared:
        limits.append((228 * 1024) // meta.shared)
    if columns:
        limits.append(512 // max(32, triton.next_power_of_2(columns)))
    registers = getattr(compiled, "n_regs", None)
    if registers is not None:
        if not 0 <= registers <= 255:
            raise ValueError(f"{compiled.name} uses {registers} registers per thread")
        regs_per_warp = triton.cdiv(registers * meta.target.warp_size, 256) * 256
        if regs_per_warp:
            limits.append(65536 // (regs_per_warp * meta.num_warps))
    residency = min(limits)
    if residency < 1:
        raise ValueError(f"{compiled.name} exceeds B200 per-SM limits")
    return (meta.num_warps, meta.num_stages, meta.shared, columns, registers,
            getattr(compiled, "n_spills", None), residency)


def check_builds(device_id):
    for name, entry in ENTRY_POINTS.items():
        builds = tuple(entry.device_caches[device_id][0].values())
        if not builds:
            raise ValueError(f"{name} had no compiled launch")
        local_resources = Counter()
        target_resources = Counter()
        for build in builds:
            local_resources[resource_check(build)] += 1
            # Preserve the launch configuration and let the target backend supply
            # its own defaults. Cached metadata serializes tuple options as lists.
            options = {
                field: getattr(build.metadata, field)
                for field in ("num_warps", "num_stages", "num_ctas")
            }
            exported = triton.compile(build.src, target=B200, options=options)
            target_resources[resource_check(exported)] += 1
            if name == "_dense":
                ttgir = build.asm["ttgir"]
                ptx = build.asm["ptx"]
                for opcode in ("ttg.local_alloc", "ttng.tmem_alloc"):
                    allocations = [line.strip().split(" loc(")[0] for line in ttgir.splitlines()
                                   if opcode in line]
                    print(f"{name} {opcode} {allocations}", flush=True)
                print(f"{name} TMA sites={ptx.count('cp.async.bulk.tensor')} "
                      f"tcgen05 MMA sites={ptx.count('tcgen05.mma')}", flush=True)
        print(f"{name} launches compiled={len(builds)} "
              f"local={dict(local_resources)} B200={dict(target_resources)}", flush=True)


def main():
    try:
        from cupti import cupti
    except ImportError:
        cupti = None

    card._apply_b200_memory_cap()
    device_id = torch.cuda.current_device()
    device = torch.device("cuda", device_id)
    views = card.workload_views(card.load_problem())
    print(f"smoke device={torch.cuda.get_device_name(device)} "
          f"cc={torch.cuda.get_device_capability(device)} "
          f"collector={'CUPTI' if cupti else 'torch.profiler'}", flush=True)
    sequences = Counter()
    highlights = {}
    for view in views:
        name = view["_wl_name"]
        print(f"launching {name} {view['workload']['axes']} "
              f"expected={expected_kernels(view)}", flush=True)
        try:
            sequence = launch_check(view, device, cupti)
        except ValueError as exc:
            print(f"{name} failed launch contract: {exc}", flush=True)
            print("PROBE FAIL max_diff=n/a", flush=True)
            return 1
        sequences[sequence] += 1
        if name in {"wl0", "wl8", "wl11", "wl25", "wl27"}:
            highlights[name] = sequence
        print(f"{name} activity={sequence}", flush=True)

    print(f"resource fields=(warps, stages, shared bytes, TMEM columns, "
          f"registers/thread, local words/thread, CTAs/SM upper bound)", flush=True)
    try:
        check_builds(device_id)
    except ValueError as exc:
        print(f"resource check failed: {exc}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        return 1
    peak_bytes = torch.cuda.max_memory_allocated(device)
    print(f"certified workload activity {sum(sequences.values())}/{len(views)} "
          f"sequences={dict(sequences)} highlights={highlights} "
          f"peak torch allocation={peak_bytes} bytes", flush=True)
    if peak_bytes > B200_HBM_LIMIT:
        print("PROBE FAIL max_diff=n/a", flush=True)
        return 1
    print("PROBE PASS max_diff=n/a", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
