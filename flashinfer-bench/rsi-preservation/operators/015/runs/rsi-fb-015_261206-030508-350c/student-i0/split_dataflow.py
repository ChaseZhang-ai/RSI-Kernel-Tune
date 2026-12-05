"""Check the supplied split producer and merge with an isolated late-page V impulse."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import torch
from safetensors.numpy import load_file


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


def max_error(actual, expected):
    actual = actual.float()
    expected = expected.float()
    difference = torch.where(
        torch.isneginf(actual) & torch.isneginf(expected), 0, (actual - expected).abs()
    )
    return difference.nan_to_num(nan=float("inf")).amax().item()


def check(qo, kv, pages, page_count):
    total_q = int(qo[-1])
    visible = np.zeros(total_q, dtype=np.int32)
    page_hits = np.zeros(total_q, dtype=np.int32)
    eligible = np.flatnonzero(
        (np.minimum(np.diff(qo), np.diff(kv)) > 0)
        & (np.minimum(np.diff(qo), np.diff(kv)) <= 16)
        & (np.diff(kv) >= 512)
    )
    req = int(eligible[0])
    changed_page = int(pages[kv[req + 1] - 1])
    for qs, qe, ks, ke in zip(qo[:-1], qo[1:], kv[:-1], kv[1:]):
        counts = np.maximum(0, np.arange(qs, qe) + ke - qe + 1 - ks)
        visible[qs:qe] = counts
        hits = np.r_[0, np.cumsum(pages[ks:ke] == changed_page)]
        page_hits[qs:qe] = hits[counts]

    device = "cuda"
    q = torch.zeros((total_q, 32, 128), dtype=torch.bfloat16, device=device)
    k = torch.empty((page_count, 1, 8, 128), dtype=q.dtype, device=device)
    v = torch.empty_like(k)
    used_pages = torch.as_tensor(np.unique(pages), dtype=torch.int64, device=device)
    k.index_fill_(0, used_pages, 0)
    v.index_fill_(0, used_pages, 0)
    qo_gpu, kv_gpu, pages_gpu = (
        torch.as_tensor(array, dtype=torch.int32, device=device) for array in (qo, kv, pages)
    )
    out = torch.empty_like(q)
    lse = torch.empty((total_q, 32), dtype=torch.float32, device=device)
    scratch_allocations = 0

    def poisoned_empty(*args, **kwargs):
        nonlocal scratch_allocations
        scratch_allocations += 1
        return torch.empty(*args, **kwargs).fill_(float("nan"))

    proxy = SimpleNamespace(cuda=torch.cuda, float32=torch.float32, empty=poisoned_empty)

    def launch():
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        with patch.object(kernel, "torch", proxy):
            kernel.run(q, k, v, qo_gpu, kv_gpu, pages_gpu, 128 ** -0.5, out, lse)

    expected_lse = np.full(total_q, -np.inf, dtype=np.float32)
    np.log2(visible, out=expected_lse, where=visible > 0)
    expected_lse_gpu = torch.as_tensor(expected_lse, device=device)[:, None]
    expected_out = torch.zeros_like(out)

    launch()
    zero_error = max_error(out, expected_out)
    lse_error = max_error(lse, expected_lse_gpu)
    previous_lse = lse.clone()

    kv_head, channel, impulse = 3, 19, 128
    v[changed_page, 0, kv_head, channel] = impulse
    response = impulse * page_hits / np.maximum(1, visible)
    heads = slice(4 * kv_head, 4 * (kv_head + 1))
    expected_out[:, heads, channel] = torch.as_tensor(
        response.astype(np.float32), dtype=q.dtype, device=device
    )[:, None]

    launch()
    impulse_error = max_error(out, expected_out)
    consistency_error = max_error(lse, previous_lse)
    passed = (
        scratch_allocations == 2
        and zero_error == 0
        and impulse_error == 0
        and consistency_error == 0
        and lse_error <= 2e-6
    )
    return passed, max(zero_error, impulse_error, consistency_error, lse_error)


def main():
    fixture = next(
        (ROOT / "eval" / "leaderboard" / "blob").rglob("*f2b3ca65f1ea443dab4609f0828210b6.safetensors")
    )
    real = load_file(str(fixture))
    real_pass, real_error = check(
        real["qo_indptr"], real["kv_indptr"], real["kv_indices"], 716370
    )
    # At width 128 only the final row can see the final one-key partition.
    neutral_pass, neutral_error = check(
        np.array([0, 16]), np.array([0, 513]), np.arange(512, -1, -1), 513
    )
    passed = real_pass and neutral_pass
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={max(real_error, neutral_error)}")


if __name__ == "__main__":
    main()
