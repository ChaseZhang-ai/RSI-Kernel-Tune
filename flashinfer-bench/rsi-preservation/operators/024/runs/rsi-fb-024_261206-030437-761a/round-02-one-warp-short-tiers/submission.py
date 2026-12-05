"""Destination-passing BF16 RMSNorm for 2048-element rows."""

import torch
import triton
import triton.language as tl


_HIDDEN = 2048
# Maximum batch for each regime, with its number of output shards and warps.
_ROW_CONFIGS = (
    (6, 4, 1),
    (34, 4, 1),
    (79, 2, 1),
)
_STREAM_CONFIG = (2, 8, 1)  # Rows, warps, and stages for the large-batch path.
_STRIDED_CONFIG = (1, 4)


@triton.jit
def _rms_rows(
    X, W, Y, X_ROW, Y_ROW, X_COL: tl.constexpr, W_COL: tl.constexpr,
    Y_COL: tl.constexpr, SHARDS: tl.constexpr, HIDDEN: tl.constexpr,
    CONTIGUOUS: tl.constexpr,
):
    row = tl.program_id(0)
    shard_id = tl.program_id(1)
    width: tl.constexpr = HIDDEN // SHARDS
    lane_col = tl.arange(0, width)
    if CONTIGUOUS:
        x_row = X + row * HIDDEN
        y_row = Y + row * HIDDEN
    else:
        # Strided views can span more than 2**31 elements.
        row = row.to(tl.int64)
        lane_col = lane_col.to(tl.int64)
        x_row = X + row * X_ROW
        y_row = Y + row * Y_ROW
    col = shard_id * width + lane_col
    weight = tl.load(W + col * W_COL).to(tl.float32)
    x = tl.load(x_row + col * X_COL).to(tl.float32)

    # Every shard computes the same statistic and writes its own columns.
    squared = x * x
    for shard in tl.static_range(1, SHARDS):
        other_col = (shard_id ^ shard) * width + lane_col
        other = tl.load(x_row + other_col * X_COL).to(tl.float32)
        squared += other * other
    inv = tl.rsqrt(tl.sum(squared, axis=0) * (1.0 / HIDDEN) + 1e-6)
    result = ((x * inv) * weight).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(y_row + col * Y_COL, result)


@triton.jit
def _load_16_bf16(ptr, CACHE: tl.constexpr):
    return tl.inline_asm_elementwise(
        "ld.global" + CACHE + ".v8.u32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        constraints="=r,=r,=r,=r,=r,=r,=r,=r,l",
        args=[ptr],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32,
               tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _accumulate_squares(word, acc):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 low, high;
        .reg .b64 pair;
        shl.b32 low, $1, 16;
        and.b32 high, $1, 0xffff0000;
        mov.b64 pair, {low, high};
        fma.rn.f32x2 $0, pair, pair, $2;
        }""",
        constraints="=l,r,l",
        args=[word, acc],
        dtype=tl.uint64,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _scale_bf16_pair(x, weight, scale_bits):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 low, high;
        .reg .b64 activation, affine, scale, result;
        .reg .f32 result_low, result_high;
        shl.b32 low, $1, 16;
        and.b32 high, $1, 0xffff0000;
        mov.b64 activation, {low, high};
        shl.b32 low, $2, 16;
        and.b32 high, $2, 0xffff0000;
        mov.b64 affine, {low, high};
        mov.b64 scale, {$3, $3};
        mul.rn.f32x2 result, activation, scale;
        mul.rn.f32x2 result, result, affine;
        mov.b64 {result_low, result_high}, result;
        cvt.rn.bf16x2.f32 $0, result_high, result_low;
        }""",
        constraints="=r,r,r,r",
        args=[x, weight, scale_bits],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _rms_stream(
    X, W, Y, batch, ROWS: tl.constexpr, HIDDEN: tl.constexpr,
    EVEN_TILE: tl.constexpr,
):
    # Each lane loads and stores one aligned 32-byte vector.
    vectors: tl.constexpr = HIDDEN // 16
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = 16 * tl.arange(0, vectors)
    if EVEN_TILE:
        load_row = row
    else:
        load_row = tl.minimum(row, batch - 1)
    x = _load_16_bf16(X + load_row[:, None] * HIDDEN + col[None, :], ".L1::no_allocate")
    weight = _load_16_bf16(W + col, ".nc.L1::evict_last")

    # Interleave the packed words across two independent FP32x2 chains.
    even_words = tl.full((ROWS, vectors), 0, tl.uint64)
    odd_words = tl.full((ROWS, vectors), 0, tl.uint64)
    for index in tl.static_range(0, 8, 2):
        even_words = _accumulate_squares(x[index], even_words)
        odd_words = _accumulate_squares(x[index + 1], odd_words)
    squares = tl.inline_asm_elementwise(
        """{
        .reg .b64 sum;
        .reg .f32 low, high;
        add.rn.f32x2 sum, $1, $2;
        mov.b64 {low, high}, sum;
        add.rn.f32 $0, low, high;
        }""",
        constraints="=f,l,l",
        args=[even_words, odd_words],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    inv = tl.rsqrt(tl.sum(squares, axis=1) * (1.0 / HIDDEN) + 1e-6)
    scale_bits = inv[:, None].to(tl.uint32, bitcast=True)

    result = ()
    for index in tl.static_range(8):
        result += (_scale_bf16_pair(x[index], weight[index][None, :], scale_bits),)
    out = Y + row[:, None] * HIDDEN + col[None, :]
    if EVEN_TILE:
        tl.inline_asm_elementwise(
            "st.global.L1::no_allocate.v8.u32 [$1], {$2,$3,$4,$5,$6,$7,$8,$9};",
            constraints="=r,l,r,r,r,r,r,r,r,r",
            args=(out,) + result,
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    else:
        tl.inline_asm_elementwise(
            """{
            .reg .pred valid;
            setp.ne.u32 valid, $10, 0;
            @valid st.global.L1::no_allocate.v8.u32 [$1], {$2,$3,$4,$5,$6,$7,$8,$9};
            }""",
            constraints="=r,l,r,r,r,r,r,r,r,r,r",
            args=(out,) + result + ((row < batch)[:, None].to(tl.int32),),
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    tensors = (hidden_states, weight, output)
    contiguous = all(tensor.is_contiguous() for tensor in tensors)
    if contiguous and batch > _ROW_CONFIGS[-1][0]:
        # Every row and vector offset preserves the bases' 32-byte alignment.
        addresses = hidden_states.data_ptr() | weight.data_ptr() | output.data_ptr()
        if addresses % 32 == 0 and torch.cuda.get_device_capability(hidden_states.device)[0] >= 10:
            rows, warps, stages = _STREAM_CONFIG
            _rms_stream[(triton.cdiv(batch, rows),)](
                *tensors, batch, ROWS=rows, HIDDEN=_HIDDEN, EVEN_TILE=batch % rows == 0,
                num_warps=warps, num_stages=stages, enable_fp_fusion=False,
            )
            return

    shards, warps = _STRIDED_CONFIG
    if contiguous:
        for batch_limit, row_shards, row_warps in _ROW_CONFIGS:
            if batch <= batch_limit:
                shards, warps = row_shards, row_warps
                break

    if contiguous:
        # Singleton dimensions may report arbitrary strides in contiguous tensors.
        x_row, y_row, x_col, w_col, y_col = 0, 0, 1, 1, 1
    else:
        x_row, x_col = hidden_states.stride()
        y_row, y_col = output.stride()
        w_col = weight.stride(0)

    _rms_rows[(batch, shards)](
        *tensors, x_row, y_row, X_COL=x_col, W_COL=w_col, Y_COL=y_col,
        SHARDS=shards, HIDDEN=_HIDDEN, CONTIGUOUS=contiguous, num_warps=warps,
        num_stages=1, enable_fp_fusion=False,
    )
