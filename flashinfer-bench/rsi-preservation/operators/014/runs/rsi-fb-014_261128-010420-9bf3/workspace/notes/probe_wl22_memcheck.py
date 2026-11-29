"""Memcheck the sparse launch used by submission 107612 on its failed workload."""

import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
TRACE = "gqa_paged_prefill_causal_h32_kv4_d128_ps1_9414c2e1205d46c682476268372cabca.safetensors"


def launch():
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(ROOT))
    from kernel import _sparse

    trace = next((ROOT / "eval/leaderboard/blob").rglob(TRACE))
    offsets = load_file(str(trace))
    query_offsets = offsets["qo_indptr"]
    key_offsets = offsets["kv_indptr"]
    page_indices = offsets["kv_indices"]
    total = int(query_offsets[-1])
    batch = query_offsets.numel() - 1
    keys = page_indices.numel()

    q = torch.empty((total, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.empty((553157, 1, 4, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.empty_like(k)
    o = torch.empty_like(q)
    lse = torch.empty((total, 32), device="cuda", dtype=torch.float32)
    # Keep the original addressing and launch specialization. The active CTAs
    # cover every key ordinal, and one more CTA exercises the empty-row path.
    _sparse[(keys * 4 + 1,)](
        q, k, v, query_offsets.cuda(), key_offsets.cuda(), page_indices.cuda(),
        o, lse, 0.08838834764831843, total, batch, keys, 8, 32, batch, num_warps=4,
    )
    torch.cuda.synchronize()
    print("Sparse launch completed", flush=True)


def memcheck():
    os.putenv("TRITON_DISABLE_LINE_INFO", "0")
    os.putenv("TRITON_CACHE_DIR", str(ROOT / "notes/wl22-memcheck-cache"))
    command = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
               sys.executable, str(Path(__file__).resolve()), "--launch"]
    result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, check=False)
    lines = result.stdout.splitlines()
    fault = next((i for i, line in enumerate(lines) if "Invalid " in line), None)
    if fault is not None:
        for line in lines[fault:]:
            if line.strip() == "=========" or "ERROR SUMMARY" in line:
                break
            print(line)
    summaries = [line for line in lines if "ERROR SUMMARY" in line]
    if summaries:
        print(summaries[-1])
    if fault is None and (result.returncode or not summaries):
        print("\n".join(lines[-8:]))
    passed = (result.returncode == 0 and "Sparse launch completed" in lines and summaries
              and re.search(r"ERROR SUMMARY:\s+0 errors\b", summaries[-1]))
    print("PROBE PASS max_diff=n/a" if passed else "PROBE FAIL max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
