"""Fused, destination-passing RMSNorm for contiguous BF16 rows."""

import triton
import triton.language as tl


# (maximum rows in the batch, rows per CTA, warps per CTA, pipeline stages)
_ROW_CONFIGS = (
    (64, 1, 1, 1),
    (1024, 4, 4, 1),
    (float("inf"), 8, 4, 1),
)
_FEATURES = 512


@triton.jit
def _rmsnorm(
    x_ptr,
    weight_ptr,
    output_ptr,
    batch_size,
    ROWS: tl.constexpr,
    FEATURES: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    # The inner feature segment gives each bulk row a warp-local reduction.
    PARTS: tl.constexpr = 1 if ROWS == 1 else 2
    WIDTH: tl.constexpr = FEATURES // PARTS
    WEIGHT_ROWS: tl.constexpr = ROWS // 2 if ROWS == 8 else ROWS
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    part = tl.arange(0, PARTS)
    col = tl.arange(0, WIDTH)
    feature = part[None, :, None] * WIDTH + col[None, None, :]
    offset = row[:, None, None] * FEATURES + feature
    if HAS_TAIL:
        valid = row[:, None, None] < batch_size
    else:
        valid = None

    x = tl.load(x_ptr + offset, mask=valid, other=0 if HAS_TAIL else None).to(tl.float32)
    weight_offset = tl.broadcast_to(feature, (WEIGHT_ROWS, PARTS, WIDTH))
    weight = tl.load(weight_ptr + weight_offset).to(tl.float32)
    squares = tl.sum(x * x, axis=1)
    mean_square = tl.sum(squares, axis=1) * (1.0 / FEATURES)
    scale = tl.rsqrt(mean_square + 1.0e-6)
    if ROWS == 8:
        # Pair rows four apart so each warp reuses its lane-local weights.
        paired = tl.reshape(x * scale[:, None, None], (2, WEIGHT_ROWS, PARTS, WIDTH))
        normalized = tl.reshape(paired * weight[None, :, :, :], (ROWS, PARTS, WIDTH))
    else:
        normalized = x * scale[:, None, None] * weight
    tl.store(output_ptr + offset, normalized.to(tl.bfloat16), mask=valid)


def run(hidden_states, weight, output):
    batch_size = hidden_states.shape[0]
    if batch_size == 0:
        return

    for max_batch, rows, warps, stages in _ROW_CONFIGS:
        if batch_size <= max_batch:
            break

    _rmsnorm[(triton.cdiv(batch_size, rows),)](
        hidden_states,
        weight,
        output,
        batch_size,
        ROWS=rows,
        FEATURES=_FEATURES,
        HAS_TAIL=batch_size % rows != 0,
        num_warps=warps,
        num_stages=stages,
    )
