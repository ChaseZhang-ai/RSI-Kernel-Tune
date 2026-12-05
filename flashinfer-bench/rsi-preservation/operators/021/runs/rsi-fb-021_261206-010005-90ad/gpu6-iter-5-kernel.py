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


@triton.jit
def _load_bf16x8(pointer, valid, MASKED: tl.constexpr):
    if MASKED:
        return tl.inline_asm_elementwise(
            """
            {
                .reg .pred active;
                setp.ne.u32 active, $5, 0;
                mov.b32 $0, 0;
                mov.b32 $1, 0;
                mov.b32 $2, 0;
                mov.b32 $3, 0;
                @active ld.global.v4.b32 {$0, $1, $2, $3}, [$4];
            }
            """,
            "=&r,=&r,=&r,=&r,l,r", [pointer, valid.to(tl.int32)],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=True, pack=1,
        )
    else:
        return tl.inline_asm_elementwise(
            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l", [pointer],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=True, pack=1,
        )


@triton.jit
def _store_bf16x8(pointer, words, valid, ACTIVE_LANES: tl.constexpr, FULL: tl.constexpr):
    if FULL:
        in_bounds = 1
    else:
        in_bounds = valid.to(tl.int32)
    # Triton replicates short lane vectors in the extra warps. Only the
    # first copy owns the destination rows.
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32 thread;
            .reg .pred active, in_bounds;
            mov.u32 thread, %tid.x;
            setp.lt.u32 active, thread, $7;
            setp.ne.u32 in_bounds, $6, 0;
            and.pred active, active, in_bounds;
            @active st.global.v4.b32 [$1], {$2, $3, $4, $5};
            mov.u32 $0, 0;
        }
        """,
        "=r,l,r,r,r,r,r,n",
        [pointer, words[0], words[1], words[2], words[3], in_bounds, ACTIVE_LANES],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit(do_not_specialize=["batch"])
def _rmsnorm_aligned_small(X, W, Y, batch, ROWS: tl.constexpr, FULL: tl.constexpr):
    GROUPS: tl.constexpr = 8
    group = tl.arange(0, ROWS * GROUPS)
    row = tl.program_id(0) * ROWS + group // GROUPS
    col = group % GROUPS * 16
    offset = row * 128 + col
    valid = row < batch

    weights = (
        _load_bf16x8(W + col, True, False),
        _load_bf16x8(W + col + 8, True, False),
    )
    inputs = ()
    total = tl.full((ROWS * GROUPS,), 0, tl.float32)
    for chunk in tl.static_range(2):
        input_words = _load_bf16x8(X + offset + chunk * 8, valid, not FULL)
        for word in tl.static_range(4):
            lo = _unpack(input_words[word], 0, True)
            hi = _unpack(input_words[word], 1, True)
            inputs += (lo, hi)
            total += lo * lo + hi * hi

    row_total = tl.sum(tl.reshape(total, (ROWS, GROUPS)), 1)
    scale = tl.rsqrt(row_total * (1.0 / 128) + 1e-6)
    scale = tl.reshape(tl.broadcast_to(scale[:, None], (ROWS, GROUPS)), (ROWS * GROUPS,))

    for chunk in tl.static_range(2):
        result_words = ()
        for word in tl.static_range(4):
            lo = inputs[chunk * 8 + word * 2] * scale
            hi = inputs[chunk * 8 + word * 2 + 1] * scale
            lo *= _unpack(weights[chunk][word], 0, True)
            hi *= _unpack(weights[chunk][word], 1, True)
            packed = tl.inline_asm_elementwise(
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f", [lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
            )
            result_words += (packed,)
        _store_bf16x8(Y + offset + chunk * 8, result_words, valid, ROWS * GROUPS, FULL)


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
    if alignment_bits % 16 == 0:
        if vector == 16:
            _rmsnorm_aligned_small[grid](
                hidden_states, weight, output, batch,
                ROWS=rows, FULL=full, num_warps=warps,
            )
        else:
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
