"""Run the two priority workloads through the seed's public entry point."""

import hashlib
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CASES = {"wl5": "_gluon_long", "wl7": "_one_key"}
ROUTES = ("_one_key", "_tiny", "_single_sequence", "_packed", "_gluon_long")


class RecordLaunch:
    def __init__(self, route, jit, launches):
        self.route = route
        self.jit = jit
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            print(f"launch route={self.route} grid={grid} options={kwargs}", flush=True)
            if self.route == "_gluon_long":
                for name, desc in zip("QKV", args):
                    print(f"{name} descriptor shape={desc.shape} stride={desc.strides} "
                          f"tile={desc.block_shape} base_mod_16={desc.base.data_ptr() % 16}",
                          flush=True)
            compiled = self.jit[grid](*args, **kwargs)
            self.launches.append((self.route, grid, compiled))

        return launch


def smoke(name):
    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    import torch
    import kernel
    from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views

    problem = next(p for p in workload_views(load_problem()) if p["_wl_name"] == name)
    workload = problem["workload"]
    source = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    print(f"{name} uuid={workload['uuid']} source_sha256={source} axes={workload['axes']}",
          flush=True)
    torch.manual_seed(SOL_SEED)
    args = gen_inputs(problem, "cuda")
    outputs = allocate_outputs(problem, "cuda")
    qo, ko = (p.tolist() for p in args[3:5])
    print(f"qo={qo} ko={ko}", flush=True)
    if CASES[name] == "_gluon_long":
        q_lengths = [b - a for a, b in zip(qo, qo[1:])]
        k_lengths = [b - a for a, b in zip(ko, ko[1:])]
        tiles = sum(math.ceil(n / 16) for n in q_lengths)
        max_causal_blocks = max(math.ceil(k / 128) for k in k_lengths)
        print(f"required_grid={tiles * 4} max_causal_blocks={max_causal_blocks}", flush=True)

    launches = []
    for route in ROUTES:
        setattr(kernel, route, RecordLaunch(route, getattr(kernel, route), launches))
    torch.cuda.synchronize()
    kernel.run(*args, *outputs)
    print("launch returned, synchronizing", flush=True)
    torch.cuda.synchronize()

    if len(launches) != 1 or launches[0][0] != CASES[name]:
        raise RuntimeError(f"expected one {CASES[name]} launch for {name}, got {launches}")
    route, grid, compiled = launches[0]
    if route == "_gluon_long" and grid[0] < tiles * 4:
        raise RuntimeError(f"grid {grid} cannot cover {tiles * 4} CTAs")
    metadata = compiled.metadata
    shared = metadata.shared
    tmem = getattr(metadata, "tmem_size", 0) or 0
    registers = compiled.n_regs
    threads = metadata.num_warps * 32
    resident = min(32, 2048 // threads, 64 // metadata.num_warps)
    if shared:
        resident = min(resident, (228 * 1024) // shared)
    if tmem:
        resident = min(resident, 512 // tmem)
    if registers:
        resident = min(resident, 65536 // (math.ceil(registers / 8) * 8 * threads))
    print(f"synchronized {name} route={route} grid={grid} shared={shared} "
          f"tmem_columns={tmem} regs={registers} threads={threads} "
          f"cluster={metadata.num_ctas} max_resident_ctas={resident}", flush=True)
    if (shared > 227 * 1024 or tmem > 512 or registers > 255 or threads > 1024
            or metadata.num_ctas > 8 or resident < 1):
        raise RuntimeError(f"{name} exceeds the target launch envelope")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        smoke(sys.argv[1])
    else:
        results = []
        for name in CASES:
            try:
                child = subprocess.run([sys.executable, "-B", __file__, name], timeout=60)
                results.append(child.returncode == 0)
            except subprocess.TimeoutExpired:
                print(f"{name} exceeded the 60-second launch probe limit", flush=True)
                results.append(False)
        print(f"PROBE {'PASS' if all(results) else 'FAIL'} max_diff=n/a", flush=True)
