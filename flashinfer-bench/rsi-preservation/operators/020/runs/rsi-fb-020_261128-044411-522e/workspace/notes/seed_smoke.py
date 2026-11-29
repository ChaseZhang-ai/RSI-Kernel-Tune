"""Launch the byte-matched seed on the frozen card's representative workloads."""

import hashlib
import os
from pathlib import Path
import random
import sys

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
import leaderboard


SEED_SHA256 = "74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231"
WORKLOADS = ("wl0", "wl4", "wl8", "wl9")
LAUNCHES = ("_clear", "_route", "_plan", "_gemm", "_swiglu", "_gemm", "_finish")
ROLES = ("clear", "route", "plan", "gate_up", "swiglu", "down", "finish")


def log(message):
    print(message, file=sys.stderr, flush=True)


class TracedLaunch:
    def __init__(self, name, jit, trace):
        self.name = name
        self.jit = jit
        self.trace = trace

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            index = len(self.trace)
            if self.name != LAUNCHES[index]:
                raise RuntimeError(f"launch {index}: expected {LAUNCHES[index]}, got {self.name}")
            role = ROLES[index]
            try:
                compiled = self.jit[grid](*args, **kwargs)
                torch.cuda.synchronize()
            except Exception as exc:
                raise RuntimeError(f"{role} grid={grid}: {exc}") from exc
            metadata = compiled.metadata
            detail = f"{role} grid={grid} warps={metadata.num_warps} shared={metadata.shared}"
            if self.name == "_gemm":
                detail += (f" row_tile={args[12]} stages={args[16]} swap={args[17]}"
                           f" regs={compiled.n_regs} spills={compiled.n_spills}"
                           f" tmem={getattr(metadata, 'tmem_size', 'unavailable')}")
            self.trace.append((grid, metadata.num_warps, detail))

        return launch


def main():
    source_hash = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    if source_hash != SEED_SHA256:
        raise RuntimeError(f"unexpected seed source hash {source_hash}")
    leaderboard._apply_b200_memory_cap()
    device = torch.device("cuda", torch.cuda.current_device())
    log(f"device={torch.cuda.get_device_name(device)} cc={torch.cuda.get_device_capability(device)}"
        f" torch={torch.__version__} triton={triton.__version__}"
        f" FK_TARGET_SMS={os.environ.get('FK_TARGET_SMS', 'unset')}")

    card = leaderboard.load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    views = {view["_wl_name"]: view for view in leaderboard.workload_views(card)}
    trace = []
    replay_trace = []
    for name in dict.fromkeys(LAUNCHES):
        setattr(kernel, name, TracedLaunch(name, getattr(kernel, name), trace))

    for name in WORKLOADS:
        view = views[name]
        random.seed(leaderboard.SOL_SEED)
        torch.manual_seed(leaderboard.SOL_SEED)
        torch.cuda.manual_seed_all(leaderboard.SOL_SEED)
        inputs = leaderboard.gen_inputs(view, device)
        outputs = leaderboard.allocate_outputs(view, device)
        torch.cuda.synchronize()
        log(f"{name} uuid={view['workload']['uuid']} T={inputs[0].shape[0]}")
        if name == "wl0":
            for key, value in zip((*view["definition"]["inputs"], "output"), (*inputs, *outputs)):
                if isinstance(value, torch.Tensor):
                    log(f"  {key}: shape={tuple(value.shape)} dtype={value.dtype}"
                        f" stride={value.stride()} addr_mod_256={value.data_ptr() % 256}")
                else:
                    log(f"  {key}={value}")
        for attempt in ("first", "warm"):
            trace.clear()
            try:
                kernel.run(*inputs, *outputs)
            except Exception as exc:
                raise RuntimeError(f"{name} {attempt}: {exc}") from exc
            if len(trace) != len(LAUNCHES):
                raise RuntimeError(f"{name} {attempt}: completed {len(trace)} of {len(LAUNCHES)} launches")
            if name == "wl0":
                expected_grids = ((25,), (7,), (32,), (1152,), (14, 16), (2016,), (25,))
                expected_warps = (4, 4, 1, 4, 4, 4, 4)
                if tuple((grid, warps) for grid, warps, _ in trace) != tuple(zip(expected_grids, expected_warps)):
                    raise RuntimeError(f"{name} {attempt}: launch footprint differs: {trace}")
                if attempt == "first":
                    replay_trace = [detail for _, _, detail in trace]
            log(f"{name} {attempt}: completed all seven launches")
            if attempt == "first":
                for _, _, detail in trace:
                    log(f"  {detail}")
        del inputs, outputs

    log(f"seed submission=106686 SOL=0.932883 workloads=19/19 sha256={source_hash}")
    log("official submission=107841 status=RUNTIME_ERROR sha256="
        "11731c72e47827c2c3d740d588be07fc9115f5804e4b8618a8f301c135c2e1d0"
        " failed-arm replay unavailable because the archive is outside the read set")
    log(f"First and warmed launches completed on {', '.join(WORKLOADS)}")
    log(f"wl0 uuid={views['wl0']['workload']['uuid']} synchronized launch trace")
    for detail in replay_trace:
        log(f"  {detail}")


if __name__ == "__main__":
    main()
    print("PROBE PASS max_diff=n/a")
