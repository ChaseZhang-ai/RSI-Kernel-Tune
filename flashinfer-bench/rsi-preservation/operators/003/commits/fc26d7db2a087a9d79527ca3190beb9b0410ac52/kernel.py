import triton
import triton.language as tl


_WIDTH = 7168
# Batch ceiling -> (tile width, warps, stages, output stripe count).
_ALIGNED_KNOBS = {
    40: (8192, 16, 1, 4),
    64: (8192, 16, 1, 2),
}
_WHOLE_ROW_KNOBS = (8192, 8, 1, 1)


@triton.jit
def _fused_row(
    hidden_ptr, residual_ptr, weight_ptr, output_ptr,
    WIDTH: tl.constexpr, TILE: tl.constexpr, STRIPES: tl.constexpr,
):
    position = tl.arange(0, TILE)
    valid = position < WIDTH

    if STRIPES > 1:
        stripe_width: tl.constexpr = WIDTH // STRIPES
        start = tl.program_id(1) * stripe_width
        rotated = position + start
        column = tl.where(rotated < WIDTH, rotated, rotated - WIDTH)
        # Both the stripe start and the wrap preserve each 16-element group.
        column = tl.max_contiguous(tl.multiple_of(column, 16), 16)
        owns_output = position < stripe_width
        weights = tl.load(weight_ptr + column, owns_output, other=0)
    else:
        column = position

    row_offset = tl.program_id(0) * WIDTH
    input_index = row_offset + column
    hidden = tl.load(hidden_ptr + input_index, valid, other=0).to(tl.float32)
    residual = tl.load(residual_ptr + input_index, valid, other=0).to(tl.float32)
    summed = hidden + residual
    sum_squares = tl.sum(summed * summed, axis=0)
    inv_rms = tl.rsqrt(sum_squares * (1.0 / WIDTH) + 1.0e-6)

    if STRIPES == 1:
        # Consume the two register fragments separately to limit live weights.
        half: tl.constexpr = TILE // 2
        lower, upper = tl.split(tl.reshape(summed, (2, half)).trans(1, 0))
        lower_column = tl.arange(0, half)
        lower_weight = tl.load(weight_ptr + lower_column).to(tl.float32)
        lower_result = (lower * inv_rms) * lower_weight
        tl.store(output_ptr + row_offset + lower_column, lower_result)

        upper_column = lower_column + half
        upper_valid = upper_column < WIDTH
        upper_weight = tl.load(weight_ptr + upper_column, upper_valid, other=0).to(tl.float32)
        upper_result = (upper * inv_rms) * upper_weight
        tl.store(output_ptr + row_offset + upper_column, upper_result, upper_valid)
    else:
        result = (summed * inv_rms) * weights.to(tl.float32)
        tl.store(output_ptr + input_index, result, owns_output)


@triton.jit
def _aligned_row(
    hidden_ptr, residual_ptr, weight_ptr, output_ptr,
    WIDTH: tl.constexpr, TILE: tl.constexpr, STRIPES: tl.constexpr,
):
    _fused_row(hidden_ptr, residual_ptr, weight_ptr, output_ptr, WIDTH, TILE, STRIPES)


# A single layout for mixed alignments avoids exchanging row data in shared memory.
@triton.jit(do_not_specialize_on_alignment=(0, 1, 2, 3))
def _shifted_row(
    hidden_ptr, residual_ptr, weight_ptr, output_ptr,
    WIDTH: tl.constexpr, TILE: tl.constexpr, STRIPES: tl.constexpr,
):
    _fused_row(hidden_ptr, residual_ptr, weight_ptr, output_ptr, WIDTH, TILE, STRIPES)


def run(hidden_states, residual, weight, output):
    rows = hidden_states.shape[0]
    if rows == 0:
        return

    address_bits = (
        hidden_states.data_ptr() | residual.data_ptr()
        | weight.data_ptr() | output.data_ptr()
    )
    aligned = address_bits % 32 == 0
    knobs = _WHOLE_ROW_KNOBS
    if aligned and rows <= 64:
        knobs = _ALIGNED_KNOBS[40 if rows <= 40 else 64]

    tile, warps, stages, stripes = knobs
    grid = (rows,) if stripes == 1 else (rows, stripes)
    kernel = _aligned_row if aligned else _shifted_row
    kernel[grid](
        hidden_states, residual, weight, output,
        WIDTH=_WIDTH, TILE=tile, STRIPES=stripes,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False,
    )
