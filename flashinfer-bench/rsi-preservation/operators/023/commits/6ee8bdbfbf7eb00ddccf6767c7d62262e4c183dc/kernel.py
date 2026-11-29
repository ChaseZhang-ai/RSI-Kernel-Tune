# SPDX-License-Identifier: Apache-2.0
"""Destination-passing BF16 RMSNorm for rows of width 1536."""

import triton
import triton.language as tl


_H = tl.constexpr(1536)
_EPS = tl.constexpr(1.0e-6)

# (warps, stages, rows per CTA, columns per vector)
_ROW_TILES = {
    "strided": (4, 1, 1, 2048),
    "split": (4, 1, 1, 1024),
    "single": (8, 1, 1, 2048),
    "pair": (16, 1, 2, 2048),
    "packed": (2, 1, 2, 512),
}


@triton.jit
def _strided_row(x, w, y, xs0, xs1, ws, ys0, ys1, COLS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, COLS).to(tl.int64)
    valid = col < _H
    val = tl.load(x + row * xs0 + col * xs1, valid, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(val * val, 0) * (1.0 / _H) + _EPS)
    weight = tl.load(w + col * ws, valid, 0).to(tl.float32)
    tl.store(y + row * ys0 + col * ys1, (val * scale) * weight, valid)


@triton.jit
def _split_row(x, w, y, rows, COLS: tl.constexpr):
    # Each CTA retains its own half and reads the other half for the statistic.
    pid = tl.program_id(0)
    second = pid >= rows
    row = tl.where(second, pid - rows, pid)
    col = tl.arange(0, COLS)
    valid = col < _H // 2
    own = col + tl.where(second, _H // 2, 0)
    peer = col + tl.where(second, 0, _H // 2)
    val = tl.load(x + row * _H + own, valid, 0).to(tl.float32)
    other = tl.load(x + row * _H + peer, valid, 0).to(tl.float32)
    weight = tl.load(w + own, valid, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(val * val + other * other, 0) * (1.0 / _H) + _EPS)
    tl.store(y + row * _H + own, (val * scale) * weight, valid)


@triton.jit
def _aligned_rows(x, w, y, rows, ROWS: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    offset = row[:, None] * _H + col[None, :]
    valid = col[None, :] < _H
    if ROWS > 1:
        valid = valid & (row[:, None] < rows)
    val = tl.load(x + offset, valid, 0).to(tl.float32)
    weight = tl.load(w + col[None, :], valid, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(val * val, 1) * (1.0 / _H) + _EPS)
    tl.store(y + offset, (val * scale[:, None]) * weight, valid)


@triton.jit
def _exact_rows(x, w, y, rows, ROWS: tl.constexpr, COLS: tl.constexpr):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, COLS)
    addr = x + r[:, None] * _H + c[None, :]
    valid = r[:, None] < rows
    a = tl.load(addr, valid, 0).to(tl.float32)
    b = tl.load(addr + COLS, valid, 0).to(tl.float32)
    d = tl.load(addr + 2 * COLS, valid, 0).to(tl.float32)
    weight0 = tl.load(w + c).to(tl.float32)
    weight1 = tl.load(w + c + COLS).to(tl.float32)
    weight2 = tl.load(w + c + 2 * COLS).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + b * b + d * d, 1) * (1.0 / _H) + _EPS)
    oa = y + r[:, None] * _H + c[None, :]
    tl.store(oa, (a * inv[:, None]) * weight0[None, :], valid)
    tl.store(oa + COLS, (b * inv[:, None]) * weight1[None, :], valid)
    tl.store(oa + 2 * COLS, (d * inv[:, None]) * weight2[None, :], valid)


def run(hidden_states, weight, output):
    x, w, y = hidden_states, weight, output
    rows = x.shape[0]
    if not rows:
        return

    if any(not t.is_contiguous() or t.data_ptr() % 16 for t in (x, w, y)):
        warps, stages, _, cols = _ROW_TILES["strided"]
        _strided_row[(rows,)](
            x, w, y, *x.stride(), w.stride(0), *y.stride(),
            COLS=cols, num_warps=warps, num_stages=stages,
        )
    elif rows <= 128 and rows != 32:
        warps, stages, _, cols = _ROW_TILES["split"]
        _split_row[(2 * rows,)](x, w, y, rows, COLS=cols, num_warps=warps, num_stages=stages)
    else:
        if rows == 32:
            kernel, tile = _aligned_rows, "single"
        elif rows <= 1024:
            kernel, tile = _aligned_rows, "pair"
        else:
            kernel, tile = _exact_rows, "packed"
        warps, stages, tile_rows, cols = _ROW_TILES[tile]
        kernel[(triton.cdiv(rows, tile_rows),)](
            x, w, y, rows, ROWS=tile_rows, COLS=cols, num_warps=warps, num_stages=stages,
        )
