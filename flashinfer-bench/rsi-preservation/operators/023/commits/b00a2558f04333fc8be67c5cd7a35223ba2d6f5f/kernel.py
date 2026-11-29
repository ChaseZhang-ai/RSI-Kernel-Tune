# SPDX-License-Identifier: Apache-2.0
"""Destination-passing BF16 RMSNorm for rows of width 1536."""

# The padded fallback follows RSI-Kernel-Tune's Triton RMSNorm example.
import triton
import triton.language as tl


# (row width, aligned contiguous layout) -> (rows per CTA, column tile, warps, stages)
_LAUNCH_CONFIGS = {
    (1536, True): (2, 512, 2, 3),
    (1536, False): (1, 2048, 4, 3),
}


@triton.jit
def _strided_row(x, w, y, xs0, xs1, ws, ys0, ys1, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < H
    val = tl.load(x + row * xs0 + col * xs1, valid, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(val * val, 0) * (1.0 / H) + 1.0e-6)
    weight = tl.load(w + col * ws, valid, 0).to(tl.float32)
    tl.store(y + row * ys0 + col * ys1, (val * scale) * weight, valid)


@triton.jit
def _exact_rows(x, w, y, rows, H: tl.constexpr, ROW_TILE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    c = tl.arange(0, BLOCK)
    addr = x + r[:, None] * H + c[None, :]
    valid = r[:, None] < rows
    a = tl.load(addr, valid, 0).to(tl.float32)
    b = tl.load(addr + BLOCK, valid, 0).to(tl.float32)
    d = tl.load(addr + 2 * BLOCK, valid, 0).to(tl.float32)
    weight0 = tl.load(w + c).to(tl.float32)
    weight1 = tl.load(w + c + BLOCK).to(tl.float32)
    weight2 = tl.load(w + c + 2 * BLOCK).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + b * b + d * d, 1) * (1.0 / H) + 1.0e-6)
    oa = y + r[:, None] * H + c[None, :]
    tl.store(oa, (a * inv[:, None]) * weight0[None, :], valid)
    tl.store(oa + BLOCK, (b * inv[:, None]) * weight1[None, :], valid)
    tl.store(oa + 2 * BLOCK, (d * inv[:, None]) * weight2[None, :], valid)


def run(hidden_states, weight, output):
    x, w, y = hidden_states, weight, output
    rows, width = x.shape
    if rows == 0:
        return

    dense = all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (x, w, y))
    row_tile, block, warps, stages = _LAUNCH_CONFIGS[width, dense]
    if dense:
        _exact_rows[(triton.cdiv(rows, row_tile),)](
            x, w, y, rows, H=width, ROW_TILE=row_tile, BLOCK=block,
            num_warps=warps, num_stages=stages,
        )
    else:
        _strided_row[(rows,)](
            x, w, y, *x.stride(), w.stride(0), *y.stride(), H=width, BLOCK=block,
            num_warps=warps, num_stages=stages,
        )
