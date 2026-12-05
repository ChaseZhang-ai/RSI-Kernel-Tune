"""Direct-launch BF16 RMSNorm for rows of 128 elements.

Based on RSI-Kernel-Tune's ako4x Triton tiered-rows kernel. The explicit
vector layout sweep was informed by the CompoundingKernel Explorer
FlashInfer/021_rmsnorm_h128 archive.
"""

import triton
import triton.language as tl


# Inclusive batch limit, rows per CTA, warps per CTA, fallback columns per lane.
_ROW_TIERS = (
    (512, 4, 2, 16),
    (4096, 8, 4, 16),
    (131072, 32, 2, 8),
    (float("inf"), 16, 4, 8),
)
_STREAMING_COLUMNS_PER_LANE = 16


@triton.jit(do_not_specialize=["batch"])
def _rmsnorm_contiguous(
    X, W, Y, batch, ROWS: tl.constexpr, VECTOR: tl.constexpr, FULL: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tile * ROWS + tl.arange(0, ROWS)
    if FULL:
        _rmsnorm_contiguous_tile(X, W, Y, row, batch, ROWS, VECTOR, True)
    elif tile < batch // ROWS:
        _rmsnorm_contiguous_tile(X, W, Y, row, batch, ROWS, VECTOR, True)
    else:
        _rmsnorm_contiguous_tile(X, W, Y, row, batch, ROWS, VECTOR, False)


@triton.jit
def _rmsnorm_contiguous_tile(
    X, W, Y, row, batch, ROWS: tl.constexpr, VECTOR: tl.constexpr, FULL: tl.constexpr,
):
    SPLIT: tl.constexpr = VECTOR // 8
    col = tl.arange(0, 128 // SPLIT)
    if SPLIT == 2:
        # Each lane handles two adjacent eight-element chunks of its row.
        col = col // 8 * 16 + col % 8
    offset = row[:, None] * 128 + col[None, :]
    valid = row[:, None] < batch

    inputs = ()
    squares = tl.full((ROWS, 128 // SPLIT), 0, tl.float32)
    for half in tl.static_range(SPLIT):
        if FULL:
            x = tl.load(X + offset + half * 8).to(tl.float32)
        else:
            x = tl.load(X + offset + half * 8, valid, 0).to(tl.float32)
        inputs += (x,)
        squares += x * x

    scale = tl.rsqrt(tl.sum(squares, 1) * (1.0 / 128) + 1e-6)
    weight_offsets = tl.broadcast_to(col[None, :], (ROWS, 128 // SPLIT))
    for half in tl.static_range(SPLIT):
        weight = tl.load(W + weight_offsets + half * 8).to(tl.float32)
        result = (inputs[half] * scale[:, None] * weight).to(tl.bfloat16)
        if FULL:
            tl.store(Y + offset + half * 8, result)
        else:
            tl.store(Y + offset + half * 8, result, valid)


@triton.jit(do_not_specialize=["batch"])
def _rmsnorm(
    X, W, Y, batch, ROWS: tl.constexpr, VECTOR: tl.constexpr, FULL: tl.constexpr,
    PACKED: tl.constexpr,
):
    GROUPS: tl.constexpr = 128 // VECTOR
    WORD_ELEMENTS: tl.constexpr = 4 if PACKED else 1
    WORDS: tl.constexpr = VECTOR // WORD_ELEMENTS

    # Consecutive logical lanes form one row subgroup. Each lane's column
    # fragment lives in registers, including when a tensor starts at an offset.
    group = tl.arange(0, ROWS * GROUPS)
    row = tl.program_id(0) * ROWS + group // GROUPS
    col = group % GROUPS * VECTOR
    offset = row * 128 + col
    if PACKED:
        X = X.to(tl.pointer_type(tl.uint64))
        W = W.to(tl.pointer_type(tl.uint64))
        Y = Y.to(tl.pointer_type(tl.uint64))
        offset = offset // WORD_ELEMENTS
        col = col // WORD_ELEMENTS

    inputs = ()
    total = tl.full((ROWS * GROUPS,), 0, tl.float32)
    for word in tl.static_range(WORDS):
        if FULL:
            raw = tl.load(X + offset + word)
        else:
            raw = tl.load(X + offset + word, row < batch, 0)
        for i in tl.static_range(WORD_ELEMENTS):
            value = _unpack(raw, i, PACKED)
            inputs += (value,)
            total += value * value

    sum_squares = tl.sum(tl.reshape(total, (ROWS, GROUPS)), 1)
    scale = tl.rsqrt(sum_squares * (1.0 / 128) + 1e-6)
    scale = tl.reshape(tl.broadcast_to(scale[:, None], (ROWS, GROUPS)), (ROWS * GROUPS,))

    for word in tl.static_range(WORDS):
        raw_weight = tl.load(W + col + word)
        packed_result = tl.full((ROWS * GROUPS,), 0, tl.uint64)
        for i in tl.static_range(WORD_ELEMENTS):
            weight = _unpack(raw_weight, i, PACKED)
            result = (inputs[word * WORD_ELEMENTS + i] * scale * weight).to(tl.bfloat16)
            if PACKED:
                packed_result |= result.to(tl.uint16, bitcast=True).to(tl.uint64) << (16 * i)
        if PACKED:
            result = packed_result
        if FULL:
            tl.store(Y + offset + word, result)
        else:
            tl.store(Y + offset + word, result, row < batch)


@triton.jit
def _unpack(raw, i: tl.constexpr, PACKED: tl.constexpr):
    if PACKED:
        raw = (raw >> (16 * i)).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    return raw.to(tl.float32)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    for upper_bound, rows, warps, vector in _ROW_TIERS:
        if batch <= upper_bound:
            break

    grid = (triton.cdiv(batch, rows),)
    full = batch % rows == 0
    # Every row starts 256 bytes after the previous row. The three base
    # addresses therefore determine whether the wider accesses are legal.
    alignment_bits = hidden_states.data_ptr() | weight.data_ptr() | output.data_ptr()
    if vector == 8 and alignment_bits % 16 == 0:
        _rmsnorm_contiguous[grid](
            hidden_states, weight, output, batch,
            ROWS=rows, VECTOR=_STREAMING_COLUMNS_PER_LANE, FULL=full, num_warps=warps,
        )
    else:
        _rmsnorm[grid](
            hidden_states, weight, output, batch,
            ROWS=rows, VECTOR=vector, FULL=full,
            PACKED=alignment_bits % 8 == 0, num_warps=warps,
        )
