"""Check the direct route against an independent FP64 attention calculation."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


def check_case(query_lengths, kv_lengths, rng):
    qo = np.cumsum([0, *query_lengths], dtype=np.int32)
    ko = np.cumsum([0, *kv_lengths], dtype=np.int32)
    shape = (int(qo[-1]), 16, 512)
    scale = 0.25

    # Power-of-two fractions are exactly representable in the BF16 inputs.
    q = rng.integers(-8, 9, size=shape) / 16.0
    qp = rng.integers(-8, 9, size=(*shape[:2], 64)) / 16.0
    ckv = rng.integers(-8, 9, size=(23, 1, 512)) / 16.0
    kpe = rng.integers(-8, 9, size=(23, 1, 64)) / 16.0
    page_order = np.array([17, 2, 17, 5, 22, 6, 3, 14, 4, 1, 9, 5, 0, 20, 13, 8],
                          dtype=np.int32)
    page_ids = page_order[:ko[-1]]
    expected = np.zeros(shape, dtype=np.float64)
    expected_lse = np.full(shape[:2], -np.inf)
    for request, (q_len, kv_len) in enumerate(zip(query_lengths, kv_lengths)):
        for local_token in range(q_len):
            token = qo[request] + local_token
            visible = kv_len - q_len + local_token + 1
            if kv_len == 0:
                continue
            if visible <= 0:
                expected[token] = np.nan
                continue
            pages = page_ids[ko[request]:ko[request] + visible]
            values = ckv[pages, 0]
            scores = scale * (q[token] @ values.T + qp[token] @ kpe[pages, 0].T)
            peak = scores.max(axis=1, keepdims=True)
            weights = np.exp(scores - peak)
            mass = weights.sum(axis=1, keepdims=True)
            expected[token] = (weights / mass) @ values
            expected_lse[token] = ((peak + np.log(mass)) / np.log(2.0)).ravel()

    data = [torch.tensor(array, device="cuda", dtype=torch.bfloat16)
            for array in (q, qp, ckv, kpe)]
    offsets = [torch.tensor(array, device="cuda") for array in (qo, ko, page_ids)]
    out = torch.full(shape, 7.0, device="cuda", dtype=torch.bfloat16)
    lse = torch.full(shape[:2], 7.0, device="cuda", dtype=torch.float32)
    run(*data, *offsets, scale, out, lse)

    error = 0.0
    special_values_match = True
    for actual, target in ((out.float().cpu().numpy(), expected),
                           (lse.cpu().numpy(), expected_lse)):
        special_values_match &= np.array_equal(np.isnan(actual), np.isnan(target))
        special_values_match &= np.array_equal(np.isneginf(actual), np.isneginf(target))
        special_values_match &= np.array_equal(np.isposinf(actual), np.isposinf(target))
        comparable = np.isfinite(actual) & np.isfinite(target)
        if np.any(comparable):
            error = max(error, float(np.max(np.abs(actual[comparable] - target[comparable]))))
    return special_values_match, error


if __name__ == "__main__":
    rng = np.random.default_rng(19)
    cases = [
        ((2,), (0,)),
        ((2,), (3,)),
        ((3,), (5,)),
        ((5,), (7,)),
        ((10,), (12,)),
        ((13,), (14,)),
        ((8,), (12,)),
        ((1, 0, 4, 3), (0, 1, 2, 6)),
    ]
    results = [check_case(query_lengths, kv_lengths, rng)
               for query_lengths, kv_lengths in cases]
    max_diff = max(error for _, error in results)
    passed = all(matches for matches, _ in results) and max_diff <= 0.002
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={max_diff}")
