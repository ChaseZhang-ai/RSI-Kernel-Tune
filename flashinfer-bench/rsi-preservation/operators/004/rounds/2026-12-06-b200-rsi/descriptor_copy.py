"""Check the paired host TMA descriptors and A's logical row extent."""

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _copy_pair(a_desc, b_desc, a_out, b_out, row_start, k_start,
               BM: tl.constexpr, N: tl.constexpr, BK: tl.constexpr):
    a = a_desc.load([row_start, k_start])
    b = b_desc.load([0, k_start])
    k = tl.arange(0, BK)
    a_rows = tl.arange(0, BM)
    b_rows = tl.arange(0, N)
    tl.store(a_out + a_rows[:, None] * BK + k[None, :], a)
    tl.store(b_out + b_rows[:, None] * BK + k[None, :], b)


def main():
    import torch

    n, k, bk = 128, 2048, 128
    k_start = k - bk
    features = torch.arange(bk)
    expected_b = ((torch.arange(n)[:, None] * 37 + features * 3) % 251).half()
    b = torch.full((n, k), float('nan'), device='cuda', dtype=torch.float16)
    b[:, k_start:].copy_(expected_b)
    b_desc = TensorDescriptor.from_tensor(b, [n, bk])

    max_diff = 0.0
    for m, bm in ((8828, 64), (8832, 64), (14915, 128), (14976, 128), (16294, 128)):
        row_start = ((m - 1) // bm) * bm
        a_storage = torch.full((m + 2 * bm, k), float('nan'), device='cuda',
                               dtype=torch.float16)
        a = a_storage[bm:bm + m]
        a_rows = torch.arange(row_start, m)[:, None]
        a_values = ((a_rows * 29 + features * 7) % 239 + 1).half()
        a[row_start:, k_start:].copy_(a_values)
        expected_a = torch.zeros((bm, bk), dtype=torch.float16)
        expected_a[:m - row_start] = a_values
        a_desc = TensorDescriptor.from_tensor(a, [bm, bk])
        a_out = torch.empty((bm, bk), device='cuda', dtype=torch.float16)
        b_out = torch.empty((n, bk), device='cuda', dtype=torch.float16)

        compiled = _copy_pair[(1,)](a_desc, b_desc, a_out, b_out, row_start, k_start,
                                     bm, n, bk, num_warps=4, num_stages=1)
        torch.cuda.synchronize()
        if compiled.asm['ptx'].count('cp.async.bulk.tensor.2d') < 2:
            raise RuntimeError(f'Paired TMA copies missing for BM={bm}')
        for actual, expected in ((a_out, expected_a), (b_out, expected_b)):
            error = (actual.cpu().float() - expected.float()).abs()
            max_diff = max(max_diff, error.nan_to_num(nan=float('inf')).max().item())

    print(f"PROBE {'PASS' if max_diff == 0 else 'FAIL'} max_diff={max_diff}")


if __name__ == '__main__':
    main()
