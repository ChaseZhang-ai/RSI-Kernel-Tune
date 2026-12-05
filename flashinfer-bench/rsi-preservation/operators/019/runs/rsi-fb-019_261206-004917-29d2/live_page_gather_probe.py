"""Check that masked CKV and KPE gathers follow the live page list."""

from pathlib import Path
import sys

import numpy as np
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _gather, _POSITION_DIM, _VALUE_DIM


@triton.jit
def _probe(CKV, KPE, Pages, OutCKV, OutKPE, base, first, stop,
           KEYS: tl.constexpr):
    lane = tl.arange(0, KEYS)
    key = first + lane
    values, positions = _gather(CKV, KPE, Pages, base, key, key < stop)
    feature = tl.arange(0, _VALUE_DIM)
    position = tl.arange(0, _POSITION_DIM)
    tl.store(OutCKV + lane[:, None] * _VALUE_DIM + feature[None, :], values)
    tl.store(OutKPE + lane[:, None] * _POSITION_DIM + position[None, :], positions)


def check():
    keys, base, first = 64, 3, 64
    value_dim, position_dim = _VALUE_DIM.value, _POSITION_DIM.value
    ckv = (np.arange(8 * value_dim).reshape(8, value_dim) % 83 - 41).astype(np.float32)
    kpe = (np.arange(8 * position_dim).reshape(8, position_dim) % 53 + 10).astype(np.float32)
    device_ckv = torch.tensor(ckv, device="cuda", dtype=torch.bfloat16)
    device_kpe = torch.tensor(kpe, device="cuda", dtype=torch.bfloat16)
    pages = torch.full((base + first + 5,), 6, device="cuda", dtype=torch.int32)
    out_ckv = torch.empty((keys, value_dim), device="cuda", dtype=torch.bfloat16)
    out_kpe = torch.empty((keys, position_dim), device="cuda", dtype=torch.bfloat16)

    error = 0.0
    for order, visible in (([5, 1, 5, 0, 3], 5), ([2, 7, 2, 4, 1], 4),
                           ([2, 7, 2, 4, 1], 0)):
        pages[base + first:].copy_(torch.tensor(order, dtype=torch.int32))
        _probe[(1,)](device_ckv, device_kpe, pages, out_ckv, out_kpe,
                     base, first, first + visible, keys, num_warps=8)
        for source, output in ((ckv, out_ckv), (kpe, out_kpe)):
            expected = np.zeros((keys, source.shape[1]), dtype=np.float32)
            expected[:visible] = source[order[:visible]]
            actual = output.float().cpu().numpy()
            error = float(np.maximum(error, np.max(np.abs(actual - expected))))
    return error


if __name__ == "__main__":
    error = check()
    verdict = "PASS" if error == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={error}")
