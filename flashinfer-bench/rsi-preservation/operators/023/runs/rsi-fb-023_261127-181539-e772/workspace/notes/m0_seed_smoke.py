"""Certify the shipped seed's launches without comparing output values."""

from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from cuda.bindings import driver
from cupti import cupti

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


SEED_SHA256 = "4d294ae5cded66441711e9a517b2e9e897819d61af2933a264f691b725c55639"
WIDTH = 1536
STRIDED_ROWS = 3
# Rows, device function, grid, threads, static and dynamic shared bytes, cluster, PDL.
CASES = (
    (7, "rmsnorm_split", 14, 96, 192, 49152, 7, False),
    (1, "rmsnorm_split_pdl", 2, 96, 192, 0, 2, True),
    (32, "rmsnorm_single_pdl", 32, 192, 384, 49152, 8, True),
    (18, "rmsnorm_split", 36, 96, 192, 49152, 9, False),
    (539, "rmsnorm_pair", 270, 384, 768, 49152, 2, False),
    (14521, "_exact_rows", 7261, 64, 0, 16, 1, False),
    (11949, "_exact_rows", 5975, 64, 0, 16, 1, False),
    (64, "rmsnorm_split", 128, 96, 192, 102400, 16, False),
    (STRIDED_ROWS, "_strided_row", STRIDED_ROWS, 128, 0, None, 1, False),
)


def tensors(rows, strided):
    stride = 2 if strided else 1
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.zeros((rows, WIDTH * stride), **kw)[:, ::stride]
    w = torch.zeros((WIDTH * stride,), **kw)[::stride]
    y = torch.empty((rows, WIDTH * stride), **kw)[:, ::stride]
    return x, w, y


def main():
    tree_hash = sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if tree_hash != SEED_SHA256:
        print(f"Expected seed {SEED_SHA256}, found {tree_hash}")
        return False

    inputs = [tensors(rows, name == "_strided_row") for rows, name, *_ in CASES]
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    print(f"seed={tree_hash} device={torch.cuda.get_device_name()} cc={torch.cuda.get_device_capability()}")

    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    activities = []
    launch_attributes = []
    launch_ex = driver.cuLaunchKernelEx
    ids = driver.CUlaunchAttributeID
    nonportable_attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED

    def complete(records):
        for rec in records:
            if rec.kind == kind:
                activities.append((
                    rec.start, rec.end, rec.name,
                    (rec.grid_x, rec.grid_y, rec.grid_z),
                    (rec.block_x, rec.block_y, rec.block_z),
                    rec.static_shared_memory, rec.dynamic_shared_memory,
                    (rec.cluster_x or 1, rec.cluster_y or 1, rec.cluster_z or 1),
                    rec.registers_per_thread, rec.local_memory_per_thread,
                ))

    def capture_attributes(config, function, args, extra):
        attrs = {attr.id: attr.value for attr in config.attrs}
        cluster = attrs.get(ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION)
        width = cluster.clusterDim.x if cluster is not None else 1
        pdl = attrs.get(ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION)
        enabled = pdl is not None and bool(pdl.programmaticStreamSerializationAllowed)
        nonportable = width > 8 and bool(
            kernel._checked(driver.cuFuncGetAttribute(nonportable_attr, function))
        )
        launch_attributes.append((width, enabled, nonportable))
        return launch_ex(config, function, args, extra)

    submitted_attrs = []
    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
        with patch.object(driver, "cuLaunchKernelEx", capture_attributes):
            for case, args in zip(CASES, inputs):
                launch_attributes.clear()
                with torch.cuda.stream(stream):
                    kernel.run(*args)
                stream.synchronize()
                submitted_attrs.append(tuple(launch_attributes))
        cupti.activity_flush_all(0)
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()

    if len(activities) != len(CASES):
        print(f"Expected {len(CASES)} completed launches, captured {len(activities)}")
        return False

    passed = True
    for case, attrs, activity in zip(CASES, submitted_attrs, sorted(activities)):
        rows, expected_name, blocks, threads, static, dynamic, cluster, pdl = case
        start, end, name, grid, block, actual_static, actual_dynamic, actual_cluster, regs, local = activity
        if isinstance(name, bytes):
            name = name.decode()
        expected_attrs = ((cluster, pdl, cluster > 8),) if cluster > 1 or pdl else ()
        matches = (
            end > start > 0
            and name == expected_name
            and grid == (blocks, 1, 1)
            and block == (threads, 1, 1)
            and actual_static == static
            and (dynamic is None or actual_dynamic == dynamic)
            and actual_cluster == (cluster, 1, 1)
            and attrs == expected_attrs
            and 0 < regs <= 255
            and regs * threads <= 65536
            and actual_static + actual_dynamic <= 227 * 1024
            and local == 0
        )
        print(
            f"B={rows} {name} grid={grid[0]} threads={block[0]} "
            f"shared={actual_static}+{actual_dynamic} cluster={actual_cluster[0]} "
            f"attrs={attrs} regs/thread={regs} local/thread={local} "
            f"{'ok' if matches else 'MISMATCH'}"
        )
        passed &= matches
    return passed


if __name__ == "__main__":
    print("PROBE PASS max_diff=n/a" if main() else "PROBE FAIL max_diff=n/a")
