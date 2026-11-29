"""Smoke the wide per-head dispatch on the two affected workloads and control."""

import ctypes
import sys
from pathlib import Path
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


class LaunchRecorder:
    def __init__(self, jit):
        self.jit = jit
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.jit[grid](*args, **kwargs)
            self.launches.append((self.jit.__name__, grid, compiled))
            return compiled

        return launch


def static_shared_bytes(compiled):
    get_attribute = ctypes.CDLL("libcuda.so.1").cuFuncGetAttribute
    get_attribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    get_attribute.restype = ctypes.c_int
    value = ctypes.c_int()
    shared_size_attribute = 1  # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
    status = get_attribute(ctypes.byref(value), shared_size_attribute, compiled.function)
    if status != 0:
        raise RuntimeError(f"cuFuncGetAttribute failed with CUDA status {status}")
    return value.value


def main():
    device = torch.device("cuda")
    names = {"wl9", "wl10", "wl13"}
    cases = {p["_wl_name"]: p for p in workload_views(load_problem()) if p["_wl_name"] in names}
    recorders = {name: LaunchRecorder(getattr(kernel, name))
                 for name in ("_short", "_single_row", "_split", "_merge")}
    passed = set(cases) == names
    for name, problem in cases.items():
        args = gen_inputs(problem, device)
        outputs = allocate_outputs(problem, device)
        for recorder in recorders.values():
            recorder.launches.clear()
        with patch.multiple(kernel, **recorders):
            kernel.run(*args, *outputs)
        torch.cuda.synchronize(device)

        launches = [launch for recorder in recorders.values() for launch in recorder.launches]
        dispatch = [(jit_name, grid) for jit_name, grid, _ in launches]
        if dispatch != [("_short", (args[0].shape[1],))]:
            print(f"{name} unexpected launches={dispatch}", file=sys.stderr)
            passed = False
            continue
        _, grid, compiled = launches[0]
        static = static_shared_bytes(compiled)
        dynamic = compiled.metadata.shared
        warps = compiled.metadata.num_warps
        passed &= static + dynamic <= 48 * 1024 and warps == 4
        print(f"{name} launch_count=1 grid={grid} warps={warps} "
              f"smem_static={static} smem_dynamic={dynamic} "
              f"registers={compiled.n_regs} spills={compiled.n_spills}", file=sys.stderr)
    verdict = "PASS" if passed else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
