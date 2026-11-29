"""Launch the exact M0 seed and inspect its compiled projection resources."""

import hashlib
import itertools
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


class ObserveLaunch:
    def __init__(self, name, jit, launches):
        self.name = name
        self.jit = jit
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **knobs):
            compiled = self.jit[grid](*args, **knobs)
            plan = args[5] if self.name == "_gemm" else None
            self.launches.append((self.name, grid, compiled, plan))
            return compiled

        return launch


def projection_schedule(compiled):
    disassembler = shutil.which("nvdisasm")
    if disassembler is None:
        return "nvdisasm unavailable"
    # Inspect only the binary returned by the launch of this seed projection.
    with tempfile.NamedTemporaryFile(dir=ROOT / "notes", suffix=".cubin") as binary:
        binary.write(compiled.asm["cubin"])
        binary.flush()
        args = [disassembler, "-c"]
        result = subprocess.run([*args, "-plr", "-lrm", "count", binary.name],
                                capture_output=True, text=True, timeout=15)
        live_columns = re.findall(r"\|\s*(\d+)\s*\|", result.stdout)
        if result.returncode:
            result = subprocess.run([*args, binary.name], capture_output=True,
                                    text=True, timeout=15)
            if result.returncode:
                return "disassembly unavailable"
    issues = re.findall(r"\b(?:U?TCHMMA|HMMA|IMMA|DEPBAR)\b[^;\n]*", result.stdout)
    ops = (op.split(".", 1)[0].split()[0] if not op.startswith("DEPBAR")
           else op.split(",")[-1].strip() for op in issues)
    order = ",".join(f"{op}:{sum(1 for _ in repeats)}"
                     for op, repeats in itertools.groupby(ops))
    peak = max(map(int, live_columns), default=None)
    return f"order={order or 'unavailable'} peak_live_gpr={peak}"


def main():
    seed_sha = "74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231"
    assert hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest() == seed_sha
    expected = ("_clear", "_route", "_plan", "_gemm", "_swiglu", "_gemm", "_finish")
    launches = []
    for name in dict.fromkeys(expected):
        setattr(kernel, name, ObserveLaunch(name, getattr(kernel, name), launches))

    problem = load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    views = {view["_wl_name"]: view for view in workload_views(problem)}
    device = torch.device("cuda")
    device_sms = torch.cuda.get_device_properties(device).multi_processor_count
    effective_sms = max(1, min(device_sms, int(os.environ.get("FK_TARGET_SMS") or device_sms)))
    print(f"FACT triton={kernel.triton.__version__} cc={torch.cuda.get_device_capability(device)} "
          f"effective_sms={effective_sms}")
    schedules = set()
    for name in ("wl3", "wl4", "wl8", "wl9"):
        view = views[name]
        inputs = gen_inputs(view, device)
        outputs = allocate_outputs(view, device)
        torch.cuda.reset_peak_memory_stats(device)
        allocated = torch.cuda.memory_allocated(device)
        launches.clear()
        kernel.run(*inputs, *outputs)
        torch.cuda.synchronize(device)

        assert tuple(launch[0] for launch in launches) == expected
        assert torch.cuda.max_memory_reserved(device) <= 180_000_000_000
        scratch = torch.cuda.max_memory_allocated(device) - allocated
        resources = []
        live_tiles = None
        for stage, grid, compiled, plan in launches:
            meta = compiled.metadata
            assert 32 * meta.num_warps <= 1024 and meta.num_ctas == 1
            assert 0 < compiled.n_regs <= 255
            assert meta.shared <= 227 * 1024 and (meta.tmem_size or 0) <= 512
            if stage == "_gemm":
                if live_tiles is None:
                    live_tiles = int(plan[64].item())
                assert live_tiles > 0 and compiled.n_spills == 0
                resources.append(
                    f"{grid[0]}/{compiled.n_regs}/{meta.shared}/{meta.tmem_size or 0}"
                )
                if compiled.hash not in schedules:
                    schedules.add(compiled.hash)
                    print(f"FACT {name} gemm{len(resources)} {projection_schedule(compiled)}")
        print(f"FACT {name} launch_complete stages={len(launches)} "
              f"live_tiles={live_tiles} gemm_grid/regs/smem/tmem={','.join(resources)} "
              f"gemm_spills=0 scratch_bytes={scratch}")
        launches.clear()
        del inputs, outputs
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
