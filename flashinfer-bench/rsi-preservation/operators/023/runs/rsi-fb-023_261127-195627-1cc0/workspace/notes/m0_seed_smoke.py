"""Certify the supplied seed's launch and resource topology through run()."""

from hashlib import sha256
from math import prod
from pathlib import Path

import torch
from cupti import cupti

import kernel


SEED_SHA256 = "4d294ae5cded66441711e9a517b2e9e897819d61af2933a264f691b725c55639"
# Name, rows, kernel name, grid CTAs, block threads, cluster CTAs, dynamic bytes.
CASES = (
    ("wl1", 1, "rmsnorm_split_pdl", 2, 96, 2, 0),
    ("wl0", 7, "rmsnorm_split", 14, 96, 7, 48 * 1024),
    ("wl2", 32, "rmsnorm_single_pdl", 32, 192, 8, 48 * 1024),
    ("wl3", 18, "rmsnorm_split", 36, 96, 9, 48 * 1024),
    ("wl4", 539, "rmsnorm_pair", 270, 384, 2, 48 * 1024),
    ("wl5", 14521, "_exact_rows", 7261, 64, 1, None),
    ("wl6", 11949, "_exact_rows", 5975, 64, 1, None),
    ("wl7", 64, "rmsnorm_split", 128, 96, 16, 100 * 1024),
    ("strided", 7, "_strided_row", 7, 128, 1, None),
)


def make_inputs(rows, strided):
    stride = 2 if strided else 1
    width = 1536 * stride
    options = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.ones((rows, width), **options)[:, ::stride]
    w = torch.ones(width, **options)[::stride]
    y = torch.empty((rows, width), **options)[:, ::stride]
    return x, w, y


def collect_launches():
    activities = []
    windows = []
    kind = cupti.ActivityKind.CONCURRENT_KERNEL

    def request_buffer():
        return 1024 * 1024, 0

    def record_activities(records):
        for record in records:
            if record.kind == kind:
                activities.append(
                    (
                        record.start,
                        record.end,
                        str(record.name),
                        (record.grid_x, record.grid_y, record.grid_z),
                        (record.block_x, record.block_y, record.block_z),
                        (record.cluster_x or 1, record.cluster_y or 1, record.cluster_z or 1),
                        record.static_shared_memory,
                        record.dynamic_shared_memory,
                        record.registers_per_thread,
                        record.max_active_clusters,
                    )
                )

    stream = torch.cuda.current_stream()
    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(request_buffer, record_activities)
        for label, rows, name, *_ in CASES:
            args = make_inputs(rows, label == "strided")
            stream.synchronize()
            if label == "wl1":
                print("wl1 native compilation/module-load starting", flush=True)
                ctx = int(kernel._checked(kernel.driver.cuCtxGetCurrent()))
                kernel._kernel(*torch.cuda.get_device_capability(), ctx, name)
                print("wl1 native compilation/module-load completed", flush=True)

            begin = cupti.get_timestamp()
            print(f"{label} launch starting", flush=True)
            kernel.run(*args)
            print(f"{label} launch returned, synchronizing stream", flush=True)
            stream.synchronize()
            windows.append((begin, cupti.get_timestamp()))
            print(f"{label} stream synchronization completed", flush=True)
        cupti.activity_flush_all(0)
    finally:
        cupti.activity_disable(kind)
    return windows, activities


def inspect_launch(case, launches):
    label, _, expected_name, ngrid, nthreads, ncluster, expected_dynamic = case
    if len(launches) != 1:
        print(f"{label} kernel_count={len(launches)} kernels={[launch[2] for launch in launches]}")
        return False

    _, _, name, grid, block, cluster, static, dynamic, regs, active_clusters = launches[0]
    footprint = (
        f"{label} kernel_count=1 kernel={name} grid_size={grid} block_size={block} "
        f"cluster={cluster[0]} smem={static}+{dynamic} regs/thread={regs}"
    )
    native = expected_dynamic is not None
    name_matches = name == expected_name if native else name.startswith(expected_name)
    if not (
        name_matches
        and grid == (ngrid, 1, 1)
        and block == (nthreads, 1, 1)
        and cluster == (ncluster, 1, 1)
        and (not native or (static == nthreads // 32 * 64 and dynamic == expected_dynamic))
        and 0 < regs <= 255
        and 0 <= static <= 48 * 1024
        and 0 <= dynamic
        and static + dynamic <= 227 * 1024
        and nthreads <= 1024
        and ncluster <= 16
    ):
        print(f"{footprint} actual_cluster_dims={cluster} footprint_mismatch")
        return False

    warps = prod(block) // 32
    regs_per_cta = warps * ((32 * regs + 255) // 256) * 256
    shared_per_cta = ((static + dynamic + 255) // 256) * 256
    ctas = min(32, 64 // warps, 2048 // nthreads, 65536 // regs_per_cta)
    if shared_per_cta:
        ctas = min(ctas, (228 * 1024) // shared_per_cta)
    print(f"{footprint} b200_ctas/sm<={ctas} max_active_clusters={active_clusters}")
    return ctas >= 1


def main():
    digest = sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    print(f"seed_sha256={digest}", flush=True)
    if digest != SEED_SHA256:
        print("PROBE FAIL max_diff=n/a")
        return

    print(f"device={torch.cuda.get_device_name()} capability={torch.cuda.get_device_capability()}", flush=True)
    windows, activities = collect_launches()
    print("wl1 native module loaded, launch returned, stream synchronized")
    results = []
    for case, (begin, end) in zip(CASES, windows, strict=True):
        launches = [entry for entry in activities if begin <= entry[0] and entry[1] <= end]
        results.append(inspect_launch(case, launches))
    print(f"PROBE {'PASS' if all(results) else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
