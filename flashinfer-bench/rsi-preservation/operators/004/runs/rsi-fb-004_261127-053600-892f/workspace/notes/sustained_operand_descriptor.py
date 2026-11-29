"""Check the operand descriptor's tile coordinates and row-tail zero fill."""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _copy_operand(descriptor, output, K: tl.constexpr, ROWS: tl.constexpr, BK: tl.constexpr):
    row_start = tl.program_id(0) * ROWS
    k_start = tl.program_id(1) * BK
    block = descriptor.load([row_start, k_start])
    rows = row_start + tl.arange(0, ROWS)
    cols = k_start + tl.arange(0, BK)
    tl.store(output + rows[:, None] * K + cols[None, :], block)


def _check_operand(row_count, tile_rows, tile_k, rng):
    k = 2048
    row_tiles = triton.cdiv(row_count, tile_rows)
    values = rng.integers(-31, 32, size=(row_count, k)).astype(np.float16)
    padded_rows = row_tiles * tile_rows
    expected = np.zeros((padded_rows, k), dtype=np.float16)
    expected[:row_count] = values

    source = torch.from_numpy(values).cuda()
    output = torch.full((padded_rows, k), 192, device=source.device, dtype=source.dtype)
    descriptor = TensorDescriptor.from_tensor(source, [tile_rows, tile_k])
    _copy_operand[(row_tiles, k // tile_k)](
        descriptor, output, k, tile_rows, tile_k, num_warps=4, num_stages=1
    )
    return float(np.max(np.abs(output.cpu().numpy().astype(np.float32) - expected)))


def main():
    rng = np.random.default_rng(19)
    errors = []
    for bm, bk in ((64, 128), (128, 64)):
        errors.append(_check_operand(bm + 3, bm, bk, rng))
        errors.append(_check_operand(128, 128, bk, rng))
    max_diff = float(np.max(errors))
    verdict = "PASS" if max_diff == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")


if __name__ == "__main__":
    main()
