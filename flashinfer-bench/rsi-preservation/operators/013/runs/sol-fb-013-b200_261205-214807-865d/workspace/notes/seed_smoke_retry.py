"""Launch the installed destination-passing seed on the card's own inputs."""

import random
import sys
import traceback
from pathlib import Path

import torch

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORKSPACE), str(WORKSPACE / "eval")]

import kernel
from leaderboard import (
    SOL_SEED,
    allocate_outputs,
    load_problem,
    read_safetensors,
    resolved_axes,
    tensor_shapes,
    torch_dtype,
    workload_views,
)


ROUTES = {
    ("_small",): "tiny direct",
    ("_decode",): "grouped direct",
    ("_decode", "_merge"): "row-split producer and merge",
    ("_chunked", "_chunked_merge"): "packed-chunk producer and merge",
}
EXAMPLES = {
    "wl3": ("_small",),
    "wl11": ("_decode",),
    "wl12": ("_decode",),
    "wl5": ("_decode", "_merge"),
    "wl21": ("_chunked", "_chunked_merge"),
    "wl46": ("_chunked", "_chunked_merge"),
}


class LaunchRecorder:
    def __init__(self, name, jit_kernel, launches):
        self.name = name
        self.jit_kernel = jit_kernel
        self.launches = launches

    def __getitem__(self, grid):
        launch = self.jit_kernel[grid]

        def record_launch(*args, **kwargs):
            print(f"launching {self.name}", flush=True)
            self.launches.append(self.name)
            return launch(*args, **kwargs)

        return record_launch


def card_inputs(view, device):
    # Use the evaluator's torch-only reader for the exact recorded page lists.
    definition, workload = view["definition"], view["workload"]
    specs = definition["inputs"]
    shapes = tensor_shapes(specs, resolved_axes(definition, workload["axes"]))
    blobs = {}
    inputs = []
    for name, spec in specs.items():
        source = workload["inputs"][name]
        kind = source["type"]
        dtype = torch_dtype(spec["dtype"])
        if kind == "safetensors":
            path = (Path(view["_dir"]) / source["path"]).resolve()
            if path not in blobs:
                blobs[path] = read_safetensors(path)
            tensor = blobs[path][source["tensor_key"]]
            if tuple(tensor.shape) != shapes[name] or tensor.dtype != dtype:
                raise ValueError(f"{path}: unexpected shape or dtype for {name}")
            inputs.append(tensor.to(device))
        elif kind == "random" and name in ("q", "k_cache", "v_cache"):
            inputs.append(torch.randn(shapes[name], dtype=dtype, device=device))
        elif kind == "scalar":
            inputs.append(source["value"])
        else:
            raise ValueError(f"unsupported card input {name}: {kind}")
    return inputs


def smoke(view, device, launches):
    name = view["_wl_name"]
    print(f"{name}: preparing card inputs", flush=True)
    random.seed(SOL_SEED)
    torch.manual_seed(SOL_SEED)
    inputs = card_inputs(view, device)
    outputs = allocate_outputs(view, device)
    torch.cuda.synchronize(device)
    print(f"{name}: calling run", flush=True)
    kernel.run(*inputs, *outputs)
    print(f"{name}: synchronizing {', '.join(launches)}", flush=True)
    torch.cuda.synchronize(device)

    sequence = tuple(launches)
    if sequence not in ROUTES or (name in EXAMPLES and sequence != EXAMPLES[name]):
        raise RuntimeError(f"unexpected launch sequence {sequence}")
    print(f"{name}: {ROUTES[sequence]}, {len(sequence)} completed launch(es)", flush=True)


def main():
    launches = []
    current = "setup"
    try:
        problem = load_problem()
        views = {view["_wl_name"]: view for view in workload_views(problem)}
        names = sys.argv[1:] or list(EXAMPLES) + [name for name in views if name not in EXAMPLES]
        for name in dict.fromkeys(stage for route in ROUTES for stage in route):
            setattr(kernel, name, LaunchRecorder(name, getattr(kernel, name), launches))
        for current in names:
            launches.clear()
            smoke(views[current], torch.device("cuda"), launches)
    except Exception as error:
        print(f"{current}: {type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a", flush=True)
        return 1
    print("PROBE PASS max_diff=n/a", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
