"""Launch the checked-in control on wl1 and the delivery on the full card."""

import hashlib
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import leaderboard


CONTROL_SHA = "f21be2479b207d02f46262624afc51df8db7e4398949a189fb655c0ca0b31b53"
FAILED_UUID = "b8b3dda7-8959-4a11-bd6a-59863bc6fffc"
EXPECTED = {
    "wl0": ("_rms_rows", (6, 4), 8, None),
    "wl1": ("_rms_rows", (1, 4), 8, None),
    "wl2": ("_rms_rows", (34, 4), 4, None),
    "wl3": ("_rms_rows", (79, 2), 4, None),
    "wl4": ("_rms_stream", (8127,), 8, True),
    "wl5": ("_rms_stream", (6192,), 8, False),
    "wl6": ("_rms_rows", (64, 2), 4, None),
}


def load_module(path, label):
    spec = importlib.util.spec_from_file_location(label, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def observe(module, view, label, target):
    name = view["_wl_name"]
    device = torch.device("cuda")
    tensors = leaderboard.gen_inputs(view, device) + leaderboard.allocate_outputs(view, device)
    shapes = [tuple(t.shape) for t in tensors]
    strides = [t.stride() for t in tensors]
    alignment = [t.data_ptr() % 32 for t in tensors]
    assert all(t.dtype == torch.bfloat16 for t in tensors)
    torch.cuda.synchronize(device)
    launches = []

    class ObserveLaunch:
        def __init__(self, function):
            self.function = function

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                branch = self.function.__name__
                warps, stages = kwargs["num_warps"], kwargs["num_stages"]
                tile = kwargs.get("EVEN_TILE")
                print(
                    f"{label}/{name} {branch}{grid} w={warps} s={stages} even={tile} "
                    f"{target} bf16 shape={shapes} stride={strides} ptr%32={alignment}",
                    flush=True,
                )
                assert (branch, grid, warps, tile) == EXPECTED[name]
                assert stages == 1
                assert len(args) >= 3 and all(a is b for a, b in zip(args, tensors))
                compiled = self.function[grid](*args, **kwargs)
                launches.append(compiled)
                return compiled

            return launch

    with patch.object(module, "_rms_rows", ObserveLaunch(module._rms_rows)), patch.object(
        module, "_rms_stream", ObserveLaunch(module._rms_stream)
    ):
        module.run(*tensors)
    torch.cuda.synchronize(device)
    assert len(launches) == 1
    compiled = launches[0]
    metadata = compiled.metadata
    tmem = getattr(metadata, "tmem_size", 0) or 0
    assert metadata.num_warps == EXPECTED[name][2]
    assert metadata.num_ctas == 1 and metadata.shared <= 48 * 1024
    assert 0 < compiled.n_regs <= 255 and tmem == 0
    print(f"{label}/{name} sync=ok regs={compiled.n_regs} smem={metadata.shared} tmem={tmem}",
          flush=True)
    return compiled


def compile_b200(source, warps):
    compiled = triton.compile(
        source, target=GPUTarget("cuda", 100, 32),
        options={"num_warps": warps, "num_stages": 1, "enable_fp_fusion": False},
    )
    metadata = compiled.metadata
    assert metadata.num_ctas == 1 and metadata.shared <= 48 * 1024
    assert not getattr(metadata, "tmem_size", 0)
    registers = None
    if cuobjdump := shutil.which("cuobjdump"):
        cubin, = [path for path in compiled.metadata_group.values() if path.endswith(".cubin")]
        resources = subprocess.check_output([cuobjdump, "--dump-resource-usage", cubin], text=True)
        registers = int(re.search(r"\bREG:(\d+)", resources)[1])
        assert 0 < registers <= 255 and registers * warps * 32 <= 65536
    return registers, metadata.shared


def main():
    views = leaderboard.workload_views(leaderboard.load_problem(ROOT / "eval/leaderboard/problem.json"))
    focused = next(view for view in views if view["workload"]["uuid"] == FAILED_UUID)
    control_path = ROOT / "prior/submission.py"
    assert hashlib.sha256(control_path.read_bytes()).hexdigest() == CONTROL_SHA
    control = load_module(control_path, "control_106629")
    delivery = load_module(ROOT / "kernel.py", "delivery")
    major, minor = torch.cuda.get_device_capability()
    target = f"cc={major}.{minor}"
    observe(control, focused, "106629", target)
    coverage = {}
    operands = {}
    for view in views:
        compiled = observe(delivery, view, "delivery", target)
        warps = compiled.metadata.num_warps
        key = (compiled.src.hash(), warps)
        coverage.setdefault(key, []).append(view["_wl_name"])
        operands[key] = compiled.src
    for key, names in coverage.items():
        registers, shared = compile_b200(operands[key], key[1])
        print(f"B200 {','.join(names)} compile=ok regs={registers} smem={shared} tmem=0")
    print(f"106672 {FAILED_UUID}: delivery and control synchronized on wl1; delivery 7/7")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a", flush=True)
    else:
        print("PROBE PASS max_diff=n/a", flush=True)
