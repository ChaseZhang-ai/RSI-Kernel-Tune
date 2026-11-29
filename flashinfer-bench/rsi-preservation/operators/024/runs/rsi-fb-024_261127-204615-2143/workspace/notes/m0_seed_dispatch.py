"""Verify public RMSNorm dispatch and cross-compile the observed single-row launch."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton
from torch.profiler import ProfilerActivity, profile
from triton.backends.compiler import GPUTarget


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


SEED_SHA = "f21be2479b207d02f46262624afc51df8db7e4398949a189fb655c0ca0b31b53"
CARD_DISPATCH = (
    ("wl0", 6, "_rms_rows", (6, 4, 1), 256),
    ("wl1", 1, "_rms_rows", (1, 4, 1), 256),
    ("wl2", 34, "_rms_rows", (34, 4, 1), 128),
    ("wl3", 79, "_rms_rows", (79, 2, 1), 128),
    ("wl4", 16254, "_rms_stream", (8127, 1, 1), 256),
    ("wl5", 12383, "_rms_stream", (6192, 1, 1), 256),
    ("wl6", 64, "_rms_rows", (64, 2, 1), 128),
)


def report(message):
    print(message, file=sys.stderr, flush=True)


def tensors_for(batch, hidden, layout):
    def allocate(shape):
        if layout == "strided":
            return torch.empty(
                (*shape[:-1], 2 * shape[-1]), device="cuda", dtype=torch.bfloat16
            )[..., ::2]
        if layout == "unaligned":
            elements = shape[-1] if len(shape) == 1 else shape[0] * shape[1]
            return torch.empty(
                elements + 1, device="cuda", dtype=torch.bfloat16
            )[1:].view(shape)
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16)

    tensors = allocate((batch, hidden)), allocate((hidden,)), allocate((batch, hidden))
    if layout == "aligned":
        assert all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in tensors)
    if layout == "unaligned":
        assert all(t.is_contiguous() and t.data_ptr() % 32 != 0 for t in tensors)
    if layout == "strided":
        assert all(t.stride(-1) == 2 for t in tensors)
    return tensors


def trace_call(tensors, trace_path):
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        kernel.run(*tensors)
        torch.cuda.synchronize()
    trace.export_chrome_trace(str(trace_path))
    events = json.loads(trace_path.read_text())["traceEvents"]
    return [
        (event["name"], tuple(event["args"]["grid"]), tuple(event["args"]["block"]))
        for event in events
        if event.get("cat") == "kernel"
    ]


def compile_single_row(tensors, trace_path, scratch):
    row_kernel = kernel._rms_rows
    original_run = row_kernel.run
    launches = []

    def capture_launch(*args, **kwargs):
        observed = original_run(*args, **kwargs)
        launches.append((observed, args, kwargs))
        return observed

    with patch.object(row_kernel, "run", capture_launch):
        events = trace_call(tensors, trace_path)
    assert events == [("_rms_rows", (1, 4, 1), (256, 1, 1))], events
    ((observed, args, kwargs),) = launches
    assert args[3:] == (2048, 2048), args[3:]
    options = {"num_warps": 8, "num_stages": 1, "enable_fp_fusion": False}
    expected_constants = {"X_COL": 1, "W_COL": 1, "Y_COL": 1, "SHARDS": 4, "HIDDEN": 2048}
    assert all(kwargs[key] == value for key, value in options.items()), kwargs
    assert observed.name == events[0][0] and observed.metadata.num_warps == options["num_warps"]
    source = observed.src
    assert {key: source.signature[key] for key in ("X", "W", "Y")} == dict.fromkeys(
        ("X", "W", "Y"), "*bf16"
    ), source.signature
    constants = {source.fn.arg_names[path[0]]: value for path, value in source.constants.items()}
    assert constants == expected_constants, constants
    report(
        f"wl1 batch=1 synchronized launches=1 kernel={observed.name} "
        f"signature={source.signature} attrs={source.attrs} "
        f"constants={constants} options={options} "
        f"tensor_shapes={[tuple(t.shape) for t in tensors]} "
        f"strides={[t.stride() for t in tensors]} align_bytes_at_least=32 "
        f"grid={events[0][1]} block={events[0][2]}"
    )
    compile_target(source, options, scratch)


def compile_target(source, options, scratch):
    target = GPUTarget("cuda", 100, 32)
    compiled = triton.compile(source, target=target, options=options)
    assert ".target sm_100a" in compiled.asm["ptx"]
    metadata = compiled.metadata
    assert metadata.target == target and metadata.num_warps == 8
    assert 0 <= metadata.shared <= 48 * 1024
    assert metadata.num_ctas == 1 and not metadata.tmem_size and not metadata.global_scratch_size

    cubin = scratch / "wl1.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    resources = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(cubin)], text=True)
    registers = int(re.search(r"\bREG:(\d+)", resources)[1])
    local = int(re.search(r"\bLOCAL:(\d+)", resources)[1])
    stack = int(re.search(r"\bSTACK:(\d+)", resources)[1])
    static_shared = int(re.search(r"\bSHARED:(\d+)", resources)[1])
    assert 0 < registers <= 255 and 32 * 8 * registers <= 65536
    assert local == stack == 0, resources
    assert static_shared + metadata.shared <= 48 * 1024
    report(
        f"wl1 target=sm_100a compile=ok registers_per_thread={registers} "
        f"dynamic_shared_bytes={metadata.shared} static_shared_bytes={static_shared} "
        f"local_bytes={local} stack_bytes={stack} "
        f"num_ctas={metadata.num_ctas} tmem_columns={metadata.tmem_size or 0} "
        f"global_scratch_bytes={metadata.global_scratch_size or 0}"
    )


def main():
    source_sha = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert source_sha == SEED_SHA, source_sha
    report(f"source_sha256={source_sha}")
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    hidden = card["definition"]["axes"]["hidden_size"]["value"]
    assert [(item["name"], item["workload"]["axes"]["batch_size"]) for item in card["group"]] == [
        (name, batch) for name, batch, *_ in CARD_DISPATCH
    ]

    with TemporaryDirectory(dir=ROOT / "notes") as temporary:
        scratch = Path(temporary)
        os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
        trace_path = scratch / "launch.json"
        compile_single_row(tensors_for(1, hidden, "aligned"), trace_path, scratch)

        for name, batch, family, grid, threads in CARD_DISPATCH:
            if name == "wl1":
                continue
            events = trace_call(tensors_for(batch, hidden, "aligned"), trace_path)
            assert events == [(family, grid, (threads, 1, 1))], (name, events)
            report(f"{name} batch={batch} layout=aligned synchronized launches={events}")

        for layout in ("strided", "unaligned"):
            events = trace_call(tensors_for(80, hidden, layout), trace_path)
            assert events == [("_rms_rows", (80, 1, 1), (128, 1, 1))], (layout, events)
            report(f"batch=80 layout={layout} synchronized launches={events}")
        events = trace_call(tensors_for(0, hidden, "aligned"), trace_path)
        assert not events, events
        report("batch=0 synchronized launches=[]")

    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        report(f"Dispatch or resource check failed: {error}")
        print("PROBE FAIL max_diff=n/a", flush=True)
