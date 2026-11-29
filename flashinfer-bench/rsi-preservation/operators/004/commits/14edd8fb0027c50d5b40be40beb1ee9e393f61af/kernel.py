"""Destination-passing FP16 GEMM with FP32 accumulation."""

import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


_N = tl.constexpr(128)
_K = tl.constexpr(2048)

# Each entry is keyed by the largest M that uses it.
_GEMV_CONFIGS = {2: (1, 8, 1), 8: (2, 8, 1)}
# Logical rows, columns, K splits, K tile, warps, stages.
_SPLIT_CONFIGS = {
    64: (8, 8, 8, 32, 8, 1),
    128: (16, 8, 8, 32, 8, 1),
    512: (16, 16, 8, 32, 8, 1),
    2047: (16, 32, 4, 64, 4, 2),
}
# M tile, K tile, tail M tile, warps, stages.
_STAGED_CONFIGS = {
    9216: (64, 128, 32, 4, 4),
    None: (128, 64, 32, 4, 6),
}


@triton.jit
def _gemv(a, b, c, m, ROWS: tl.constexpr):
    col = tl.program_id(0)
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, _K)
    weights = tl.load(b + col * _K + k).to(tl.float32)
    values = tl.load(a + row[:, None] * _K + k[None, :],
                     row[:, None] < m, other=0).to(tl.float32)
    out = tl.sum(values * weights[None, :], axis=1)
    tl.store(c + row * _N + col, out, row < m)


@triton.jit
def _split_gemm(a, b, c, m, ROWS: tl.constexpr, BN: tl.constexpr,
                SPLITS: tl.constexpr, BK: tl.constexpr):
    lane_row = tl.arange(0, 16)
    row = tl.program_id(1) * ROWS + lane_row
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    split_k = tl.arange(0, SPLITS) * (_K // SPLITS)
    k = split_k[:, None] + tl.arange(0, BK)[None, :]
    valid = (row < m) & (lane_row < ROWS)
    acc = tl.full((SPLITS, 16, BN), 0, tl.float32)
    for offset in range(0, _K // SPLITS, BK):
        lhs = tl.load(a + row[None, :, None] * _K + k[:, None, :] + offset,
                      valid[None, :, None], other=0)
        rhs = tl.load(b + col[None, None, :] * _K + k[:, :, None] + offset)
        acc = tl.dot(lhs, rhs, acc)
    out = tl.sum(acc, axis=0)
    tl.store(c + row[:, None] * _N + col[None, :], out, valid[:, None])


@triton.jit
def _masked_tail(a, b, c, m, first_row, BM: tl.constexpr, BK: tl.constexpr):
    row = first_row + tl.arange(0, BM)
    col = tl.arange(0, _N)
    k = tl.arange(0, BK)
    acc = tl.full((_N, BM), 0, tl.float32)
    for step in tl.range(_K // BK, num_stages=2):
        k_step = k + step * BK
        lhs = tl.load(a + row[:, None] * _K + k_step[None, :],
                      row[:, None] < m, other=0)
        rhs = tl.load(b + col[:, None] * _K + k_step[None, :])
        acc = tl.dot(rhs, lhs.T, acc)
    tl.store(c + row[None, :] * _N + col[:, None], acc, row[None, :] < m)


@triton.jit
def _staged_gemm(a_desc, b_desc, a, b, c, m, BM: tl.constexpr,
                 BK: tl.constexpr, TAIL_M: tl.constexpr, STAGES: tl.constexpr,
                 HAS_TAIL: tl.constexpr):
    pid = tl.program_id(0)
    full_tiles = m // BM
    grid_size = tl.num_programs(0)
    full_workers = grid_size
    if HAS_TAIL:
        remaining = m % BM
        tail_tiles = tl.cdiv(remaining, TAIL_M)
        full_workers = tl.maximum(grid_size - tail_tiles, 1)

    col = tl.arange(0, _N)
    lane_row = tl.arange(0, BM)
    if pid < full_workers:
        for tile in tl.range(pid, full_tiles, full_workers, flatten=True, warp_specialize=True):
            acc = tl.full((_N, BM), 0, tl.float32)
            for step in tl.range(_K // BK, num_stages=STAGES):
                # Stagger the first K sector across output tiles.
                k_offset = ((step + tile * 5) % (_K // BK)) * BK
                lhs = a_desc.load([tile * BM, k_offset])
                rhs = b_desc.load([0, k_offset])
                acc = tl.dot(rhs, lhs.T, acc)
            row = tile * BM + lane_row
            tl.store(c + row[None, :] * _N + col[:, None], acc)

    if HAS_TAIL:
        # Share the sole CTA between both paths under a one-CTA grid cap.
        tail_start = tl.minimum(full_workers, grid_size - 1)
        if pid >= tail_start:
            for tile in range(pid - tail_start, tail_tiles, grid_size - tail_start):
                first_row = full_tiles * BM + tile * TAIL_M
                _masked_tail(a, b, c, m, first_row, TAIL_M, BK)


def run(A, B, C):
    """Write A @ B.T to the caller's FP16 destination."""
    m = A.shape[0]
    if m == 0:
        return
    n, k = _N.value, _K.value
    for limit, (rows, warps, stages) in _GEMV_CONFIGS.items():
        if m <= limit:
            _gemv[(n, triton.cdiv(m, rows))](
                A, B, C, m, rows, num_warps=warps, num_stages=stages)
            return
    for limit, (rows, cols, splits, bk, warps, stages) in _SPLIT_CONFIGS.items():
        if m <= limit:
            _split_gemm[(n // cols, triton.cdiv(m, rows))](
                A, B, C, m, rows, cols, splits, bk, num_warps=warps, num_stages=stages)
            return

    sms = torch.cuda.get_device_properties(A.device).multi_processor_count
    target_sms = os.environ.get("FK_TARGET_SMS")
    if target_sms:
        sms = min(sms, max(1, int(target_sms)))
    config = 9216 if m <= 9216 else None
    bm, bk, tail_m, warps, stages = _STAGED_CONFIGS[config]
    full_rows = m // bm * bm
    has_tail = full_rows < m
    # The TMA descriptor covers only rows consumed by complete tiles.
    a_desc = TensorDescriptor(A, [full_rows, k], A.stride(), [bm, bk])
    b_desc = TensorDescriptor.from_tensor(B, [n, bk])
    grid = min(sms, full_rows // bm + triton.cdiv(m - full_rows, tail_m))
    _staged_gemm[(grid,)](a_desc, b_desc, A, B, C, m, bm, bk, tail_m, stages, has_tail,
                         num_warps=warps, num_stages=stages)
