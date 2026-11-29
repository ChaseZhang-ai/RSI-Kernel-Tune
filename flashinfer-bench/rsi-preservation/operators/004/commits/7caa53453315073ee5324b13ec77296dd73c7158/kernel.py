"""Destination-passing FP16 GEMM for N=128 and K=2048."""

import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


# The register path's logical row and column counts can be smaller than the
# physical MMA tile to give short matrices more independent output tiles.
# row limit, route, (rows, columns, step K, K groups, warps, stages)
_PRESETS = (
    (2, "gemv", (1, 1, 2048, 1, 8, 1)),
    (8, "gemv", (2, 1, 2048, 1, 8, 1)),
    (64, "split", (8, 8, 64, 8, 8, 1)),
    (128, "split", (16, 8, 64, 8, 8, 1)),
    (512, "split", (16, 16, 64, 8, 8, 1)),
    (2047, "split", (16, 32, 64, 4, 4, 1)),
    (9216, "staged", (64, 128, 128, 1, 4, 4)),
    (float("inf"), "staged", (128, 128, 64, 1, 4, 6)),
)
_MASKED_PRESET = (32, 64, 64, 4, 3)


@triton.jit
def _gemv(A, B, C, M, AM, AK, BN, BK, CM, CN, ROWS: tl.constexpr):
    n = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, 2048)
    a = tl.load(A + rows[:, None] * AM + k[None, :] * AK,
                rows[:, None] < M, other=0).to(tl.float32)
    b = tl.load(B + n * BN + k * BK).to(tl.float32)
    result = tl.sum(a * b[None, :], axis=1)
    tl.store(C + rows * CM + n * CN, result, rows < M)


@triton.jit
def _split_k(A, B, C, M, AM, AK, BN, BK, CM, CN,
             ROWS: tl.constexpr, COLS: tl.constexpr, K_TILE: tl.constexpr,
             GROUPS: tl.constexpr, BLOCK_N: tl.constexpr):
    mi = tl.arange(0, 16)
    ni = tl.arange(0, BLOCK_N)
    rows = tl.program_id(1) * ROWS + mi
    cols = tl.program_id(0) * COLS + ni
    k = tl.arange(0, GROUPS)[:, None] * (2048 // GROUPS) + tl.arange(0, K_TILE)[None, :]
    valid_rows = (mi < ROWS) & (rows < M)
    valid_cols = ni < COLS
    acc = tl.full((GROUPS, 16, BLOCK_N), 0, tl.float32)
    for step in range(2048 // (GROUPS * K_TILE)):
        ks = k + step * K_TILE
        a = tl.load(A + rows[None, :, None] * AM + ks[:, None, :] * AK,
                    valid_rows[None, :, None], other=0)
        b = tl.load(B + cols[None, None, :] * BN + ks[:, :, None] * BK,
                    valid_cols[None, None, :], other=0)
        acc = tl.dot(a, b, acc)
    result = tl.sum(acc, axis=0)
    tl.store(C + rows[:, None] * CM + cols[None, :] * CN,
             result, valid_rows[:, None] & valid_cols[None, :])


@triton.jit
def _staged(A, B, C, M, ROWS: tl.constexpr, K_TILE: tl.constexpr, STAGES: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(M, ROWS), tl.num_programs(0)):
        row = tile * ROWS
        acc = tl.full((128, ROWS), 0, tl.float32)
        for step in tl.range(2048 // K_TILE, num_stages=STAGES, warp_specialize=True):
            # Use the same cyclic K order for both operands.
            k = ((step + 5 * tile) % (2048 // K_TILE)) * K_TILE
            b = B.load([0, k])
            a = A.load([row, k])
            acc = tl.dot(b, a.T, acc)
        # The A descriptor pads the tail and the C descriptor clips its store.
        C.store([row, 0], acc.T.to(tl.float16))


@triton.jit
def _masked(A, B, C, M, AM, AK, BN, BK, CM, CN,
            ROWS: tl.constexpr, COLS: tl.constexpr, K_TILE: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    ki = tl.arange(0, K_TILE)
    acc = tl.full((ROWS, COLS), 0, tl.float32)
    for step in range(2048 // K_TILE):
        k = step * K_TILE + ki
        a = tl.load(A + rows[:, None] * AM + k[None, :] * AK,
                    rows[:, None] < M, other=0)
        b = tl.load(B + cols[None, :] * BN + k[:, None] * BK)
        acc = tl.dot(a, b, acc)
    tl.store(C + rows[:, None] * CM + cols[None, :] * CN, acc, rows[:, None] < M)


def _tma_compatible(tensor):
    return (tensor.stride(1) == 1 and tensor.stride(0) >= tensor.shape[1]
            and (tensor.stride(0) * tensor.element_size()) % 16 == 0
            and tensor.data_ptr() % 16 == 0)


def run(A, B, C):
    """Write A @ B.T to the caller's FP16 destination."""
    m = A.shape[0]
    if m == 0:
        return

    for limit, route, (rows, cols, k_tile, groups, warps, stages) in _PRESETS:
        if m <= limit:
            break

    if route == "staged" and all(_tma_compatible(tensor) for tensor in (A, B, C)):
        tiles = triton.cdiv(m, rows)
        properties = torch.cuda.get_device_properties(A.device)
        sm_count = getattr(properties, "multi_processor_count", tiles)
        sm_limit = os.environ.get("FK_TARGET_SMS")
        if sm_limit:
            sm_count = min(sm_count, max(1, int(sm_limit)))
        _staged[(min(tiles, sm_count),)](
            TensorDescriptor.from_tensor(A, [rows, k_tile]),
            TensorDescriptor.from_tensor(B, [128, k_tile]),
            TensorDescriptor.from_tensor(C, [rows, 128]),
            m, rows, k_tile, stages, num_warps=warps, num_stages=stages,
        )
        return

    strides = (*A.stride(), *B.stride(), *C.stride())
    if route == "gemv":
        _gemv[(128, triton.cdiv(m, rows))](
            A, B, C, m, *strides, rows, num_warps=warps, num_stages=stages,
        )
    elif route == "split":
        _split_k[(128 // cols, triton.cdiv(m, rows))](
            A, B, C, m, *strides, rows, cols, k_tile, groups, max(16, cols),
            num_warps=warps, num_stages=stages,
        )
    else:
        rows, cols, k_tile, warps, stages = _MASKED_PRESET
        _masked[(triton.cdiv(m, rows), 128 // cols)](
            A, B, C, m, *strides, rows, cols, k_tile,
            num_warps=warps, num_stages=stages,
        )
