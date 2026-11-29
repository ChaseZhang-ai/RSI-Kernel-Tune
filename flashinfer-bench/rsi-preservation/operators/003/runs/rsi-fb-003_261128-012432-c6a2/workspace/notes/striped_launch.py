"""D0.1 launch-only comparison on the available GPU.

Official B200 #107665 failed at batches 32 and 18. Batch 32 also
failed in #106685. This probe uses the full-coverage #106583 seed.
"""

import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from cuda.bindings import driver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel as seed


SEED_SHA256 = "a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0"
CASES = (
    (32, "042aaf83-e452-482a-844f-0267918beaf2", 1),
    (18, "37a25eac-6754-4c33-b5ca-37775bd5acc9", 4),
)


def check(result):
    return seed._checked(result)


def compare_launches(batch, uuid, cluster_y):
    shapes = ((batch, 7168), (batch, 7168), (7168,), (batch, 7168))
    tensors = tuple(torch.zeros(shape, device="cuda", dtype=torch.bfloat16) for shape in shapes)
    pointers = tuple(tensor.data_ptr() for tensor in tensors)
    strides = tuple(tensor.stride() for tensor in tensors)
    alignment = tuple(pointer % 32 for pointer in pointers)
    assert strides == ((7168, 1), (7168, 1), (1,), (7168, 1))
    assert alignment == (0, 0, 0, 0)

    stream = torch.cuda.current_stream()
    stream.synchronize()
    context = int(check(driver.cuCtxGetCurrent()))
    device = int(check(driver.cuCtxGetDevice()))
    print(f"case={uuid} batch={batch} strides={strides} ptr_mod_32={alignment} "
          f"device={device} context={context} stream={stream.cuda_stream}", flush=True)

    launch_extended = driver.cuLaunchKernelEx
    launch_plain = driver.cuLaunchKernel
    captures = []
    ids = driver.CUlaunchAttributeID

    def intercept(config, function, parameters, extra):
        grid = (config.gridDimX, config.gridDimY, config.gridDimZ)
        block = (config.blockDimX, config.blockDimY, config.blockDimZ)
        shared = config.sharedMemBytes
        name = check(driver.cuFuncGetName(function))
        if isinstance(name, bytes):
            name = name.decode()
        attrs = config.attrs
        assert (name, grid, block, shared) == ("split_four", (batch, 4, 1), (448, 1, 1), 0)
        assert int(config.hStream) == stream.cuda_stream
        assert int(check(driver.cuCtxGetCurrent())) == context
        assert int(check(driver.cuCtxGetDevice())) == device
        assert parameters[0] == pointers and extra == 0
        assert config.numAttrs == 2
        assert attrs[0].id == ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        cluster = attrs[0].value.clusterDim
        assert (cluster.x, cluster.y, cluster.z) == (1, cluster_y, 1)
        assert attrs[1].id == ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
        policy = attrs[1].value.clusterSchedulingPolicyPreference
        assert policy == driver.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
        captures.append((int(function), grid, block, shared, int(config.hStream), parameters, extra))

        if plain:
            print(f"cuLaunchKernel {name} grid={grid} block={block} dynamic_smem={shared} attrs=0",
                  flush=True)
            return launch_plain(function, *grid, *block, shared, config.hStream, parameters, extra)
        print(f"cuLaunchKernelEx {name} grid={grid} block={block} dynamic_smem={shared} "
              f"cluster=(1,{cluster_y},1) policy=LOAD_BALANCING", flush=True)
        return launch_extended(config, function, parameters, extra)

    with patch.object(driver, "cuLaunchKernelEx", intercept):
        for launch_count, plain in enumerate((True, False), start=1):
            seed.run(*tensors)
            stream.synchronize()
            assert len(captures) == launch_count
            print("synchronized=ok launches=1", flush=True)
    assert captures[0] == captures[1]


def main():
    assert hashlib.sha256(Path(seed.__file__).read_bytes()).hexdigest() == SEED_SHA256
    for case in CASES:
        compare_launches(*case)


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, RuntimeError) as error:
        print(f"{type(error).__name__}: {error}")
        print("PROBE FAIL max_diff=n/a")
        raise
    print("PROBE PASS max_diff=n/a")
