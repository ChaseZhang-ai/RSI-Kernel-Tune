"""Check pointer dispatch, coordinate mapping, and masked destination writes."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import K, N, run


POISON = -777


def check(m, layout):
    # One selected K position per row makes the expected output a gather.
    positions = np.array([0, 63, 64, 127, 128, K - 1])
    selected = np.arange(m) % positions.size
    scales = (np.arange(m) % 4 + 1).astype(np.float16)
    columns = np.arange(N)
    signals = np.stack([
        columns % 128 - 64,
        columns // 128 + 1,
        columns % 257 - 128,
        (columns * 3) % 181 - 90,
        (columns * 7) % 113 - 56,
        (columns * 11) % 251 - 125,
    ]).astype(np.float16)
    a_values = np.zeros((m, K), dtype=np.float16)
    a_values[np.arange(m), positions[selected]] = scales
    b_values = np.zeros((N, K), dtype=np.float16)
    b_values[:, positions] = signals.T
    expected = scales[:, None] * signals[selected]

    if layout == "strided":
        a = torch.empty((m + 2, 2 * K + 3), device="cuda", dtype=torch.float16)[1:m + 1, 1:2 * K:2]
        b = torch.empty((N + 2, 2 * K + 5), device="cuda", dtype=torch.float16)[1:N + 1, 1:2 * K:2]
        storage_shape = (m + 32, 2 * N + 3)
        output_slice = (slice(1, m + 1), slice(1, 2 * N, 2))
    else:
        offset = int(layout == "misaligned")
        a = torch.empty(m * K + offset, device="cuda", dtype=torch.float16)[offset:].view(m, K)
        b = torch.empty(N * K + offset, device="cuda", dtype=torch.float16)[offset:].view(N, K)
        storage_shape = ((m + 32) * N + offset,)
        output_slice = slice(offset, offset + m * N)

    a.copy_(torch.from_numpy(a_values))
    b.copy_(torch.from_numpy(b_values))
    storage = torch.full(storage_shape, POISON, device="cuda", dtype=torch.float16)
    c = storage[output_slice]
    if layout != "strided":
        c = c.view(m, N)
    run(a, b, c)

    expected_storage = np.full(storage_shape, POISON, dtype=np.float16)
    expected_storage[output_slice].reshape(m, N)[:] = expected
    diff = np.abs(storage.cpu().numpy().astype(np.float32) - expected_storage)
    return float(np.max(diff))


if __name__ == "__main__":
    max_diff = float(np.max([check(6, "aligned"), check(35, "strided"), check(9, "misaligned")]))
    verdict = "PASS" if max_diff == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")
