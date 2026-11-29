"""D0.1 replay of the two archived B200 exports and the confirmed seed."""

import functools
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SPOOL = Path("/home/dc/RSI/.fleet/rsi/spool/009")
SEED = "5114cf13bae2cb134b23b96ad7f9c86b54c218033fedf608f41d3917a71ebdbe"
ARCHIVES = {
    "107417": "ec3b9268e2affbdd9b09eb7d937ba636e2ed7a2af15849d2d1218c5af426b964",
    "107614": "170a65f1f596a815b008fe4f3ef46fe2c9fa3424918cafb19c878e3087ddeb9d",
}
CASES = (
    ("107417", "wl9", "1d7f3a89-3639-413c-b8e6-4007c90b320c"),
    ("107614", "wl6", "f1f0557b-06ca-4d5d-ad0d-c8bb33cd708b"),
    ("107614", "wl13", "a31da9a2-850c-4c98-a13a-a7fab92bc21b"),
)
BOARD_CC = 100
RESULT = "REPLAY_RESULT "


def load_verified(submission):
    digest = SEED if submission == "106595" else ARCHIVES[submission]
    source = ROOT / "kernel.py" if submission == "106595" else SPOOL / digest / "submission.py"
    with source.open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if observed != digest:
        raise ValueError(f"source hash mismatch for {submission}: {observed}")
    name = f"replay_{submission}"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tensor_info(tensor):
    address = tensor.data_ptr()
    return {
        "dtype": str(tensor.dtype), "shape": tuple(tensor.shape),
        "strides": tensor.stride(), "storage_offset": tensor.storage_offset(),
        "alignment_bytes": address & -address,
    }


def descriptor_info(args):
    return [
        {"arg": name, "type": type(arg).__module__, "shape": tuple(arg.shape),
         "tile": tuple(arg.block_shape), "strides": tuple(arg.strides),
         "base_aligned_16": arg.base.data_ptr() % 16 == 0,
         "outer_strides_aligned_16": all(
             stride * arg.base.element_size() % 16 == 0 for stride in arg.strides[:-1]
         ),
         "unit_inner_stride": arg.strides[-1] == 1,
         "layout": repr(getattr(arg, "layout", None))}
        for name, arg in args.items() if hasattr(arg, "block_shape")
    ]


def resources(kernel, *, offline=False):
    meta = kernel.metadata
    result = {
        "warps": meta.num_warps, "shared": meta.shared, "tmem": getattr(meta, "tmem_size", 0) or 0,
        "registers": getattr(kernel, "n_regs", None), "spills": getattr(kernel, "n_spills", None),
    }
    cuobjdump = shutil.which("cuobjdump") if offline else None
    if cuobjdump:
        cubin = next(path for path in kernel.metadata_group.values() if path.endswith(".cubin"))
        report = subprocess.run([cuobjdump, "--dump-resource-usage", cubin],
                                capture_output=True, text=True, check=False)
        regs = re.search(r"\bREG\s*:\s*(\d+)", report.stdout)
        if regs:
            result["registers"] = int(regs.group(1))
    return result


def error_text(exc):
    return f"{type(exc).__name__}: {str(exc).strip()}"


def worker(case_number, submission, shifted):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "eval"))
    import leaderboard as card
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import get_ptxas
    from triton.runtime import driver
    from triton.runtime.jit import JITFunction

    _, workload, uuid = CASES[case_number]
    reading = {"stage": "source_import", "launches": 0}
    try:
        module = load_verified(submission)
        reading["stage"] = "card_inputs"
        problem = card.load_problem(ROOT / "eval/leaderboard/problem.json")
        view = next(v for v in card.workload_views(problem) if v["workload"]["uuid"] == uuid)
        assert view["_wl_name"] == workload
        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        args = card.gen_inputs(view, "cuda") + card.allocate_outputs(view, "cuda")
        if shifted:
            pool = card._Shifted(args, 2, card.SOL_SEED)
            pool.next()
            args = pool.next()
        torch.cuda.synchronize()

        target = driver.active.get_current_target()
        print("REPLAY_INPUT", json.dumps({
            "submission": submission, "uuid": uuid, "shifted": shifted,
            "tensors": dict(zip(("A", "B", "C"), map(tensor_info, args))),
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "triton": triton.__version__, "device": torch.cuda.get_device_name(),
            "target": str(target), "board_target": BOARD_CC,
            "local_ptxas": get_ptxas(target.arch).version, "board_ptxas": get_ptxas(BOARD_CC).version,
        }), flush=True)

        def trace(kernel, original, *kernel_args, grid, warmup, **kwargs):
            reading["launches"] += 1
            reading["stage"] = "binding"
            reading["route"] = kernel.__name__.lstrip("_")
            device = driver.active.get_current_device()
            _, _, _, backend, binder = kernel.device_caches[device]
            bound, specialization, _ = binder(*kernel_args, **kwargs)
            options, signature, constants, attrs = kernel._pack_args(
                backend, kwargs, bound, specialization, None
            )
            reading["grid"] = tuple(grid(bound) if callable(grid) else grid)
            reading["options"] = [options.num_warps, options.num_stages, options.num_ctas]
            print("REPLAY_SPECIALIZATION", json.dumps({
                "signature": signature, "constants": str(constants), "attrs": str(attrs),
                "descriptors": descriptor_info(bound),
            }), flush=True)
            try:
                source = kernel.ASTSource(kernel, signature, constants, attrs)
                board = triton.compile(source, target=GPUTarget("cuda", BOARD_CC, target.warp_size),
                                       options=kwargs)
                reading["board"] = resources(board, offline=True)
            except Exception as exc:
                reading["board_error"] = error_text(exc)

            reading["stage"] = "local_compile"
            compiled = original(*kernel_args, grid=grid, warmup=True, **kwargs)
            reading["stage"] = "local_module_load"
            compiled._init_handles()
            reading["local"] = resources(compiled)
            reading["stage"] = "launch_submit"
            return original(*kernel_args, grid=grid, warmup=warmup, **kwargs)

        for obj in vars(module).values():
            if isinstance(obj, JITFunction):
                obj.run = functools.partial(trace, obj, obj.run)
        reading["stage"] = "host_dispatch_or_descriptor_init"
        module.run(*args)
        reading["stage"] = "launch_sync"
        torch.cuda.synchronize()
        if reading["launches"] != 1:
            raise RuntimeError(f"expected one kernel launch, recorded {reading['launches']}")
        reading["stage"] = "synchronized"
    except Exception as exc:
        reading["error"] = error_text(exc)
    print(RESULT + json.dumps(reading), flush=True)


def compact(reading):
    def columns(key):
        if key not in reading:
            return "-"
        info = reading[key]
        return "/".join(str(info[k]) for k in ("shared", "tmem", "registers", "warps"))

    grid = "x".join(map(str, reading.get("grid", ())))
    options = "/".join(map(str, reading.get("options", ())))
    value = (f"{reading.get('route', '-')} {grid} {options} "
             f"B200={columns('board')} B300={columns('local')} {reading['stage']}")
    for key in ("board_error", "error"):
        if key in reading:
            value += f" {key}={reading[key].splitlines()[0][:170]}"
    return value


def main():
    summaries = []
    passed = True
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".replay-cache-") as cache:
        env = dict(os.environ, TRITON_CACHE_DIR=cache, TMPDIR=cache, PYTHONDONTWRITEBYTECODE="1")
        env.setdefault("FK_TARGET_SMS", "148")
        for i, (archive, workload, _) in enumerate(CASES):
            for submission, shifted in itertools.product((archive, "106595"), (False, True)):
                mode = "shifted" if shifted else "original"
                label = f"{submission}/{workload}/{mode}"
                print(f"REPLAY_CASE {label}", flush=True)
                child = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                        str(i), submission, str(int(shifted))],
                                       cwd=ROOT, env=env, capture_output=True, text=True)
                print(child.stdout, end="")
                if child.stderr:
                    print(child.stderr, end="")
                line = next((x for x in child.stdout.splitlines() if x.startswith(RESULT)), None)
                if line is None or child.returncode:
                    passed = False
                    summaries.append(f"{label} worker_exit={child.returncode} {child.stderr[-220:].strip()}")
                    continue
                reading = json.loads(line[len(RESULT):])
                passed &= reading["stage"] == "synchronized" and "board" in reading
                summaries.append(f"{label} {compact(reading)}")
    print("REPLAY_SUMMARY options=warps/stages/ctas resources=shared/tmem/registers/warps")
    print("\n".join(summaries))
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(int(sys.argv[1]), sys.argv[2], bool(int(sys.argv[3])))
