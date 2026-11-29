"""Check the seed's 128-token direct specialization with the original page maps."""

import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = (
    ROOT / "eval/leaderboard/blob/data/flashinfer-trace/blob/workloads/gqa_paged"
    / "gqa_paged_decode_h32_kv4_d128_ps1"
)
CASES = (
    ("wl10", 9317, 72, "e02f74a796ae48b6877834373e301334"),
    ("wl13", 9332, 87, "74256c256df748e3ae578b759e163f4b"),
)


def launch_cases():
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(ROOT))
    from kernel import run

    def shifted(tensor):
        # Match the card's 256-byte alignment, with the tensor ending at the
        # allocation boundary so memcheck can detect accesses past its end.
        prefix = 256 // tensor.element_size()
        backing = torch.empty(
            prefix + tensor.numel(), dtype=tensor.dtype, device=tensor.device
        )
        view = backing[prefix:].view(tensor.shape)
        view.copy_(tensor)
        return view

    torch.manual_seed(200)
    for name, pages, tokens, blob_id in CASES:
        print(f"Checking {name} with {pages} pages and {tokens} indices", flush=True)
        kv = load_file(
            INPUT_DIR / f"gqa_paged_decode_h32_kv4_d128_ps1_{blob_id}.safetensors",
        )
        q = torch.randn((1, 32, 128), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((pages, 1, 4, 128), dtype=torch.bfloat16, device="cuda")
        v = torch.randn_like(k)
        inputs = (q, k, v, kv["kv_indptr"].cuda(), kv["kv_indices"].cuda())
        output = torch.empty_like(q)
        lse = torch.empty((1, 32), dtype=torch.float32, device="cuda")
        shifted_inputs = tuple(shifted(tensor) for tensor in inputs)
        for args in (inputs, shifted_inputs):
            run(*args, 0.08838834764831843, output, lse)
            torch.cuda.synchronize()
        print(f"Completed {name}", flush=True)


def memcheck():
    env = os.environ.copy()
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_ALWAYS_COMPILE"] = "1"
    env["TRITON_CACHE_DIR"] = str(ROOT / "notes/__pycache__/direct_decode_triton")
    env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    checked = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "97",
            "--kernel-name", "kns=_single_row", "--padding", "32",
            sys.executable, str(Path(__file__).resolve()), "--launch",
        ],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    lines = checked.stdout.splitlines()
    fault = next(
        (i for i, line in enumerate(lines) if re.search(r"Invalid __(global|shared)__", line)),
        None,
    )
    if fault is not None:
        last_case = [line for line in lines[:fault] if line.startswith("Checking ")]
        if last_case:
            print(last_case[-1])
        for line in lines[fault:fault + 20]:
            if line.strip() == "=========":
                break
            print(line)
    summaries = [line for line in lines if "ERROR SUMMARY:" in line]
    for line in summaries:
        print(line)
    all_completed = all(f"Completed {name}" in lines for name, *_ in CASES)
    if checked.returncode == 0 and all_completed and any(
        re.search(r"ERROR SUMMARY: 0 errors?\b", line) for line in summaries
    ):
        print("PROBE PASS max_diff=n/a")
    elif fault is not None or checked.returncode == 97:
        if fault is None:
            print("\n".join(lines[-25:]))
        print("PROBE FAIL max_diff=n/a")
    else:
        print("\n".join(lines[-25:]))
        raise SystemExit(checked.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch_cases()
    else:
        memcheck()
