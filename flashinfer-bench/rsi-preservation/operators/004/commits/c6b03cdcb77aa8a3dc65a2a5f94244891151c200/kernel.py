"""Destination-passing FP16 GEMM with FP32 accumulation."""

import triton
import triton.language as tl


# (rows per CTA, warps, stages) for the two short-row launch shapes.
_SHORT_ROW_CONFIG = {
    "single": (1, 8, 1),
    "paired": (2, 8, 1),
}


@triton.jit(do_not_specialize=["M"])
def _short_rows(
    A, B, C, M, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr, WARPS: tl.constexpr
):
    col = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, K)
    valid_rows = rows < M

    weights = tl.load(B + col * K + k).to(tl.float32)
    activations = tl.load(
        A + rows[:, None] * K + k[None, :], valid_rows[:, None], other=0
    ).to(tl.float32)
    products = tl.reshape(activations * weights[None, :], (ROWS, WARPS, K // WARPS))
    warp_partials = tl.sum(products, axis=2)
    # Gather the warp partials into a layout that can finish the sum within a warp.
    warp_ids = tl.broadcast_to(tl.arange(0, WARPS)[None, :], (ROWS, WARPS))
    result = tl.sum(tl.gather(warp_partials, warp_ids, axis=1), axis=1)
    tl.store(C + rows * N + col, result.to(tl.float16), valid_rows)


def run(A, B, C):
    """Write the result into the caller-provided output."""
    m, k = A.shape
    n = B.shape[0]
    if m == 0 or n == 0:
        return
    if m > 8:
        raise NotImplementedError("The short-row kernel supports up to eight rows")

    rows, warps, stages = _SHORT_ROW_CONFIG["single" if m == 2 else "paired"]
    grid = (n, triton.cdiv(m, rows))
    _short_rows[grid](
        A, B, C, m, N=n, K=k, ROWS=rows, WARPS=warps, num_warps=warps, num_stages=stages
    )
