import triton
import triton.language as tl


# Keyed by whether the input has at most 16 rows.
# Entries are (rows per tile, columns per tile, K slab, warps, stages).
_TILE_CONFIGS = {
    True: (16, 64, 64, 4, 2),
    False: (64, 128, 64, 4, 2),
}


@triton.jit(do_not_specialize=["rows"])
def _project(
    A, B, C, rows,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    lane_k = tl.arange(0, BK)

    row_valid = row < rows
    col_valid = col < N
    a_base = A + row[:, None] * K
    b_base = B + col[None, :] * K

    accum = tl.full((BM, BN), 0, tl.float32)
    for slab in range(tl.cdiv(K, BK)):
        k = slab * BK + lane_k
        if K % BK == 0:
            a_mask = row_valid[:, None]
            b_mask = col_valid[None, :]
        else:
            a_mask = row_valid[:, None] & (k[None, :] < K)
            b_mask = col_valid[None, :] & (k[:, None] < K)
        a_tile = tl.load(a_base + k[None, :], mask=a_mask, other=0)
        b_tile = tl.load(b_base + k[:, None], mask=b_mask, other=0)
        accum = tl.dot(a_tile, b_tile, accum)

    out = C + row[:, None] * N + col[None, :]
    tl.store(out, accum.to(tl.float16), mask=row_valid[:, None] & col_valid[None, :])


def run(A, B, C):
    rows, k = A.shape
    cols = B.shape[0]
    bm, bn, bk, warps, stages = _TILE_CONFIGS[rows <= 16]
    # Adjacent CTAs can reuse the weight tile when M spans multiple tiles.
    grid = (triton.cdiv(rows, bm), triton.cdiv(cols, bn))
    _project[grid](A, B, C, rows, cols, k, bm, bn, bk, num_warps=warps, num_stages=stages)
