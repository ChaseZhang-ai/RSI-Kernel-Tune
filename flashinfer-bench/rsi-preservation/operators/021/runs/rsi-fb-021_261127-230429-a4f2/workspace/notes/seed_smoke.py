"""Check the official seed's synchronized card launches and launch geometry."""

import hashlib
import subprocess
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA = "97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3"
PRIORITY = {
    "wl10": "a11c12ed-feb2-4b09-a091-5964a86b6b17",
    "wl11": "d5201e02-7338-405c-9c4d-ff95a03a00cc",
    "wl13": "d48fe9d2-1e43-418c-835c-0948ee76535b",
}
# Batch, tile rows, warps, vector width, grid x, full tile.
EXPECTED = {
    "wl0": (192, 4, 2, 16, 48, True),
    "wl1": (24, 4, 2, 16, 6, True),
    "wl2": (32, 4, 2, 16, 8, True),
    "wl3": (4, 4, 2, 16, 1, True),
    "wl4": (1088, 8, 4, 16, 136, True),
    "wl5": (136, 4, 2, 16, 34, True),
    "wl6": (2528, 8, 4, 16, 316, True),
    "wl7": (316, 4, 2, 16, 79, True),
    "wl8": (520128, 16, 4, 8, 32508, True),
    "wl9": (65016, 32, 2, 8, 2032, False),
    "wl10": (396256, 16, 4, 8, 24766, True),
    "wl11": (49532, 32, 2, 8, 1548, False),
    "wl12": (2048, 8, 4, 16, 256, True),
    "wl13": (256, 4, 2, 16, 64, True),
}


def smoke(scope):
    stage = "source hash"
    workload = scope
    try:
        digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
        if digest != SEED_SHA:
            raise RuntimeError(f"unexpected seed SHA-256 {digest}")
        print(f"{scope} sha256={digest}", flush=True)

        stage = "import"
        sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
        import torch
        import triton
        from triton.backends.nvidia import compiler

        import kernel
        import leaderboard

        stage = "CUDA initialization"
        device = torch.device("cuda")
        major, minor = torch.cuda.get_device_capability(device)
        print(
            f"{scope} device={torch.cuda.get_device_name(device)} cc={major}.{minor} "
            f"torch={torch.__version__} CUDA={torch.version.cuda} triton={triton.__version__}",
            flush=True,
        )
        try:
            version = compiler.get_ptxas_version(major * 10 + minor).splitlines()[-1]
            print(f"{scope} ptxas={version}", flush=True)
        except (AttributeError, OSError, TypeError, IndexError, subprocess.SubprocessError) as exc:
            print(f"{scope} ptxas version unavailable ({exc})", flush=True)

        stage = "card workload selection"
        views = leaderboard.workload_views(leaderboard.load_problem())
        by_name = {view["_wl_name"]: view for view in views}
        if len(views) != len(EXPECTED) or by_name.keys() != EXPECTED.keys():
            raise RuntimeError("unexpected card group")
        for name, uuid in PRIORITY.items():
            if by_name[name]["workload"]["uuid"] != uuid:
                raise RuntimeError(f"unexpected UUID for {name}")

        launches = []
        original_run = kernel._rmsnorm.run

        def observe_launch(*args, grid, warmup, **kwargs):
            nonlocal stage
            stage = "lowering"
            # Use the real aligned pointers and the launch's selected specialization.
            original_run(*args, grid=grid, warmup=True, **kwargs)
            stage = "launch"
            compiled = original_run(*args, grid=grid, warmup=warmup, **kwargs)
            launches.append((args[3:], grid, kwargs["num_warps"], compiled))
            return compiled

        kernel._rmsnorm.run = observe_launch
        for view in views if scope == "group" else [by_name[scope]]:
            workload = view["_wl_name"]
            stage = "card tensor allocation"
            torch.manual_seed(leaderboard.SOL_SEED)
            torch.cuda.manual_seed_all(leaderboard.SOL_SEED)
            inputs = leaderboard.gen_inputs(view, device)
            outputs = leaderboard.allocate_outputs(view, device)
            torch.cuda.synchronize(device)

            launches.clear()
            stage = "entry point"
            kernel.run(*inputs, *outputs)
            stage = "synchronization"
            torch.cuda.synchronize(device)

            stage = "launch geometry"
            batch, rows, warps, vector, ctas, full = EXPECTED[workload]
            if len(launches) != 1:
                raise RuntimeError(f"expected one launch, observed {len(launches)}")
            args, grid, launch_warps, compiled = launches[0]
            if (args, grid, launch_warps) != ((batch, rows, warps, vector, full), (ctas,), warps):
                raise RuntimeError(f"unexpected launch args={args} grid={grid} warps={launch_warps}")
            meta = compiled.metadata
            if meta.num_warps != warps or meta.num_ctas != 1:
                raise RuntimeError(f"unexpected compiled warps={meta.num_warps} CTAs={meta.num_ctas}")
            tail = "full" if full else "masked"
            print(
                f"{workload} rows={batch} grid={ctas} tile={rows} w={warps} v={vector} {tail} "
                f"regs={compiled.n_regs} spills={compiled.n_spills} smem={meta.shared}",
                flush=True,
            )
    except Exception as exc:
        traceback.print_exc()
        print(f"{workload} stage={stage} error={type(exc).__name__}: {exc}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        return 1
    return 0


def main():
    if len(sys.argv) > 1:
        return smoke(sys.argv[1])
    for scope in (*PRIORITY, "group"):
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), scope], cwd=ROOT)
        if result.returncode:
            print(f"{scope} worker exited with status {result.returncode}", flush=True)
            return 1
    print("Synchronized priority workloads wl10, wl11, wl13 in fresh processes and all 14 card workloads.")
    print("PROBE PASS max_diff=n/a", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
