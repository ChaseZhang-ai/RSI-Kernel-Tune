"""Check synchronized launch coverage of the exact D0.5 seed."""

import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import traceback


ROOT = Path(__file__).resolve().parents[1]
SEED = "ee0dda1218fa6a81dac5e82fad0ef4339efc207ba389540edb9290b175662aa7"
COLD_CASES = ("wl10", "wl13", "wl9", "wl19", "wl18")
RECENT_FAILURES = ("wl2", "wl3", "wl9", "wl10", "wl17", "wl18", "wl26", "wl28", "wl33")


def worker(selection):
    import torch
    import triton

    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    import kernel
    import leaderboard as card

    device = torch.device("cuda")
    stage = "device_setup"
    workload = selection
    try:
        card._apply_b200_memory_cap()
        props = torch.cuda.get_device_properties(device)
        provenance = (
            f"{props.name} cc={props.major}.{props.minor} sms={props.multi_processor_count}"
            f" cap_env={os.environ.get('FK_TARGET_SMS')} torch={torch.__version__}"
            f" cuda={torch.version.cuda} triton={triton.__version__}"
        )
        print(f"RUNTIME {provenance}", flush=True)
        stage = "card_views"
        views = {v["_wl_name"]: v for v in card.workload_views(card.load_problem())}
        stages = []

        class TraceLaunch:
            def __init__(self, fn):
                self.fn = fn

            def __getitem__(self, grid):
                def invoke(*args, **kwargs):
                    nonlocal stage
                    name = self.fn.__name__
                    constants = {self.fn.arg_names[i]: args[i] for i in self.fn.constexprs}
                    tile = constants.get("M", constants["N"])
                    launch = f"{name}{grid}/tile={tile}/warps={kwargs['num_warps']}"
                    stage = f"lower:{launch}"
                    compiled = self.fn.warmup(*args, grid=grid, **kwargs)
                    if hasattr(compiled, "result"):
                        compiled = compiled.result()
                    md = compiled.metadata
                    stage = f"launch:{launch}"
                    result = self.fn[grid](*args, **kwargs)
                    stage = f"sync:{launch}"
                    torch.cuda.synchronize(device)
                    stages.append(
                        f"{launch}/smem={md.shared}/regs={result.n_regs}"
                        f"/tmem={getattr(md, 'tmem_size', None) or 0}"
                    )
                    return result

                return invoke

        for name in ("_short", "_single_row", "_split", "_merge"):
            setattr(kernel, name, TraceLaunch(getattr(kernel, name)))

        def check_call(inputs, outputs, expected):
            nonlocal stage
            torch.cuda.synchronize(device)
            stages.clear()
            stage = "run_dispatch"
            kernel.run(*inputs, *outputs)
            stage = "run_complete"
            torch.cuda.synchronize(device)
            observed = tuple(entry.split("(")[0] for entry in stages)
            if observed != expected:
                raise RuntimeError(f"expected {expected}, observed {observed}")
            return observed

        split = ("_split", "_merge")
        if selection == "tail":
            stage = "terminal_tail_inputs"
            cap = min(props.multi_processor_count, max(1, int(os.environ["FK_TARGET_SMS"])))
            tile = kernel._SPLIT_CONFIG["large_batch"][0]
            tokens = cap * tile + 1
            q = torch.zeros((64, 32, 128), device=device, dtype=torch.bfloat16)
            k = torch.zeros((2, 1, 4, 128), device=device, dtype=torch.bfloat16)
            v = torch.ones_like(k)
            indptr = torch.tensor([0] + [tokens] * 64, device=device, dtype=torch.int32)
            indices = torch.arange(tokens, device=device, dtype=torch.int32) % 2
            outputs = (torch.empty_like(q), torch.empty((64, 32), device=device))
            check_call((q, k, v, indptr, indices, 128 ** -0.5), outputs, split)
            print(f"SYNC tail tokens={tokens} cap={cap} {' -> '.join(stages)}", flush=True)
            return 0

        order = tuple(dict.fromkeys((*RECENT_FAILURES, *views))) if selection == "all" else (selection,)
        paths = set()
        for workload in order:
            stage = "card_inputs"
            view = views[workload]
            uuid = view["workload"]["uuid"]
            random.seed(card.SOL_SEED)
            torch.manual_seed(card.SOL_SEED)
            torch.cuda.manual_seed_all(card.SOL_SEED)
            inputs = card.gen_inputs(view, device)
            outputs = card.allocate_outputs(view, device)
            batch, tokens = inputs[0].shape[0], inputs[4].numel()
            expected = split
            if batch == 1 and tokens <= kernel._DIRECT_CUTOFF:
                expected = ("_short",) if tokens <= kernel._TINY_CUTOFF else ("_single_row",)
            paths.update(check_call(inputs, outputs, expected))
            print(f"SYNC {workload} {uuid} {' -> '.join(stages)}", flush=True)
            del inputs, outputs
        print(f"COVERAGE {len(order)}/{len(views)} stages={','.join(sorted(paths))}")
        return 0
    except Exception as exc:
        traceback.print_exc()
        print(f"ERROR {workload} stage={stage} {type(exc).__name__}: {exc}", flush=True)
        return 1


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        return worker(sys.argv[2])

    seed = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if seed != SEED:
        print(f"ERROR unexpected seed {seed}")
        print("PROBE FAIL max_diff=n/a")
        return 1
    print(f"SEED {seed}", flush=True)
    summary = []
    successful = True
    for name in (*COLD_CASES, "all", "tail"):
        if name in ("all", "tail") and not successful:
            break
        with tempfile.TemporaryDirectory(prefix="d0_5_", dir=ROOT / "notes") as cache:
            env = dict(os.environ, TRITON_CACHE_DIR=cache, TRITON_HOME=cache, TMPDIR=cache,
                       PYTHONDONTWRITEBYTECODE="1")
            env.setdefault("FK_TARGET_SMS", "148")
            result = subprocess.run(
                [sys.executable, "-B", __file__, "--worker", name],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True,
            )
        print(result.stdout, end="", flush=True)
        lines = result.stdout.splitlines()
        if not summary:
            summary.extend(line for line in lines if line.startswith("RUNTIME "))
        if result.returncode:
            fault = next((line for line in reversed(lines) if line.startswith("ERROR ")), "")
            summary.append(f"Failed {name} exit={result.returncode} {fault or lines[-1:]}")
            successful = False
        elif name == "all":
            summary.extend(line for line in lines if line.startswith("COVERAGE "))
        else:
            summary.extend(line for line in lines if line.startswith("SYNC "))
    print("\n".join(summary), flush=True)
    print(f"PROBE {'PASS' if successful else 'FAIL'} max_diff=n/a")
    return int(not successful)


if __name__ == "__main__":
    raise SystemExit(main())
