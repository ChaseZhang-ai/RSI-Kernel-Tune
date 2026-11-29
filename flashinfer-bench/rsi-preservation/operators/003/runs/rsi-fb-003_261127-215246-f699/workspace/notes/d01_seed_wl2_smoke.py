"""Synchronize the official seed's batch-32 launch and record its footprint."""

import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

import torch


WORKSPACE = Path(__file__).resolve().parents[1]
SEED_SHA256 = "a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0"


def smoke():
    digest = hashlib.sha256((WORKSPACE / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        print(f"FACT seed_sha256={digest} expected={SEED_SHA256}", file=sys.stderr)
        return False

    sys.path.insert(0, str(WORKSPACE))
    import kernel as seed

    batch, hidden_size = 32, 7168
    options = {"device": "cuda", "dtype": torch.bfloat16}
    hidden = torch.zeros((batch, hidden_size), **options)
    residual = torch.zeros_like(hidden)
    weight = torch.ones(hidden_size, **options)
    output = torch.empty_like(hidden)
    torch.cuda.synchronize()

    driver = seed.driver
    launch = driver.cuLaunchKernelEx
    attributes = driver.CUfunction_attribute
    cluster_id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    fingerprints = []

    def capture(config, function, params, extra):
        name = seed._checked(driver.cuFuncGetName(function))
        if isinstance(name, bytes):
            name = name.decode()
        grid = (config.gridDimX, config.gridDimY, config.gridDimZ)
        block = (config.blockDimX, config.blockDimY, config.blockDimZ)
        cluster_dim, = (attr.value.clusterDim for attr in config.attrs if attr.id == cluster_id)
        cluster = (cluster_dim.x, cluster_dim.y, cluster_dim.z)
        dynamic_shared = config.sharedMemBytes
        static_shared = seed._checked(
            driver.cuFuncGetAttribute(attributes.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function)
        )
        registers = seed._checked(
            driver.cuFuncGetAttribute(attributes.CU_FUNC_ATTRIBUTE_NUM_REGS, function)
        )
        local = seed._checked(
            driver.cuFuncGetAttribute(attributes.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function)
        )
        fingerprints.append((name, grid, block, cluster, dynamic_shared))
        print(
            f"FACT batch={batch} seed_sha256={digest} entry={name} grid={grid} "
            f"block={block} cluster={cluster} static_shared_bytes={static_shared} "
            f"dynamic_shared_bytes={dynamic_shared} registers_per_thread={registers} "
            f"local_bytes_per_thread={local}",
            file=sys.stderr,
            flush=True,
        )
        return launch(config, function, params, extra)

    with patch.object(driver, "cuLaunchKernelEx", side_effect=capture):
        seed.run(hidden, residual, weight, output)
        torch.cuda.synchronize()

    return fingerprints == [("split_four", (32, 4, 1), (448, 1, 1), (1, 1, 1), 0)]


if __name__ == "__main__":
    print(f"PROBE {'PASS' if smoke() else 'FAIL'} max_diff=n/a")
