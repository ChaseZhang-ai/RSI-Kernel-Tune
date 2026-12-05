from functools import lru_cache
from shutil import which

import triton
import triton.language as tl
from triton.backends.nvidia.compiler import get_ptxas, ptx_get_version
from triton.knobs import NvidiaTool


_WIDTH = 7168
# Batch ceiling -> (tile width, warps, stages, output stripe count).
_ALIGNED_KNOBS = {
    40: (8192, 16, 1, 4),
    64: (8192, 16, 1, 2),
}
_WHOLE_ROW_KNOBS = (8192, 8, 1, 1)
_WIDE_PTX_VERSION = 88


@lru_cache(maxsize=1)
def _wide_assembler():
    if ptx_get_version(get_ptxas().version) >= _WIDE_PTX_VERSION:
        return True, None
    # An older Triton package can ship with an assembler that lacks 256-bit vectors.
    path = which("ptxas")
    alternate = NvidiaTool.from_path(path) if path else None
    if alternate and ptx_get_version(alternate.version) >= _WIDE_PTX_VERSION:
        return True, path
    return False, None


@triton.jit
def _load_bf16x16(ptr, valid, WIDE: tl.constexpr = True):
    if WIDE:
        d0, d1, d2, d3 = tl.inline_asm_elementwise(
            """
            {
                .reg .pred active;
                setp.ne.u32 active, $5, 0;
                mov.b64 $0, 0;
                mov.b64 $1, 0;
                mov.b64 $2, 0;
                mov.b64 $3, 0;
                @active ld.global.L1::evict_last.v4.b64 {$0, $1, $2, $3}, [$4];
            }
            """,
            constraints="=l,=l,=l,=l,l,r",
            args=[ptr, valid.to(tl.int32)],
            dtype=(tl.uint64, tl.uint64, tl.uint64, tl.uint64),
            is_pure=True,
            pack=1,
        )
    else:
        d0, d1, d2, d3 = tl.inline_asm_elementwise(
            """
            {
                .reg .pred active;
                setp.ne.u32 active, $5, 0;
                mov.b64 $0, 0;
                mov.b64 $1, 0;
                mov.b64 $2, 0;
                mov.b64 $3, 0;
                @active ld.global.v2.b64 {$0, $1}, [$4];
                @active ld.global.v2.b64 {$2, $3}, [$4+16];
            }
            """,
            constraints="=l,=l,=l,=l,l,r",
            args=[ptr, valid.to(tl.int32)],
            dtype=(tl.uint64, tl.uint64, tl.uint64, tl.uint64),
            is_pure=True,
            pack=1,
        )
    lanes = ()
    for word in tl.static_range(4):
        chunk = (d0, d1, d2, d3)[word]
        for shift in tl.static_range(0, 64, 16):
            value = (chunk >> shift).to(tl.uint16).to(tl.bfloat16, bitcast=True)
            lanes += (value.to(tl.float32),)
    return lanes


@triton.jit
def _store_bf16x16(ptr, valid, values):
    words = ()
    for word in tl.static_range(4):
        packed = tl.inline_asm_elementwise(
            """
            {
                .reg .b32 lo, hi;
                cvt.rn.bf16x2.f32 lo, $2, $1;
                cvt.rn.bf16x2.f32 hi, $4, $3;
                mov.b64 $0, {lo, hi};
            }
            """,
            constraints="=l,f,f,f,f",
            args=[values[4 * word], values[4 * word + 1],
                  values[4 * word + 2], values[4 * word + 3]],
            dtype=tl.uint64,
            is_pure=True,
            pack=1,
        )
        words += (packed,)
    d0, d1, d2, d3 = words
    tl.inline_asm_elementwise(
        """
        {
            .reg .pred active;
            setp.ne.u32 active, $6, 0;
            @active st.global.v4.b64 [$1], {$2, $3, $4, $5};
            mov.u32 $0, 0;
        }
        """,
        constraints="=r,l,l,l,l,l,r",
        args=[ptr, d0, d1, d2, d3, valid.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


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
def _wide_row(
    hidden_ptr, residual_ptr, weight_ptr, output_ptr,
    WIDTH: tl.constexpr, TILE: tl.constexpr,
):
    # The dispatch guarantees 32-byte bases. Both halves and the tail end on group boundaries.
    tl.static_assert(WIDTH % 16 == 0 and TILE % 32 == 0)
    half: tl.constexpr = TILE // 2
    group = tl.arange(0, half // 16) * 16
    upper_group = group + half
    lower_valid = group < WIDTH
    upper_valid = upper_group < WIDTH
    row = tl.program_id(0) * WIDTH

    lower_hidden = _load_bf16x16(hidden_ptr + row + group, lower_valid)
    lower_residual = _load_bf16x16(residual_ptr + row + group, lower_valid)
    upper_hidden = _load_bf16x16(hidden_ptr + row + upper_group, upper_valid)
    upper_residual = _load_bf16x16(residual_ptr + row + upper_group, upper_valid)

    lower = ()
    upper = ()
    squares = ()
    # Keep each pack in the registers of its loading lane through the scalar fold.
    for lane in tl.static_range(16):
        lo = lower_hidden[lane] + lower_residual[lane]
        hi = upper_hidden[lane] + upper_residual[lane]
        lower += (lo,)
        upper += (hi,)
        squares += (lo * lo + hi * hi,)
    for level in tl.static_range(4):
        reduced = ()
        for pair in tl.static_range(8 >> level):
            reduced += (squares[2 * pair] + squares[2 * pair + 1],)
        squares = reduced
    sum_squares = tl.sum(squares[0], axis=0)
    inv_rms = tl.rsqrt(sum_squares * (1.0 / WIDTH) + 1.0e-6)

    lower_weight = _load_bf16x16(weight_ptr + group, lower_valid, WIDE=False)
    lower_result = ()
    for lane in tl.static_range(16):
        lower_result += ((lower[lane] * inv_rms) * lower_weight[lane],)
    _store_bf16x16(output_ptr + row + group, lower_valid, lower_result)

    upper_weight = _load_bf16x16(weight_ptr + upper_group, upper_valid, WIDE=False)
    upper_result = ()
    for lane in tl.static_range(16):
        upper_result += ((upper[lane] * inv_rms) * upper_weight[lane],)
    _store_bf16x16(output_ptr + row + upper_group, upper_valid, upper_result)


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
    launch_options = dict(
        WIDTH=_WIDTH, TILE=tile,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False,
    )
    if aligned and stripes == 1:
        wide_supported, path = _wide_assembler()
        if wide_supported:
            launch_options["ptx_version"] = _WIDE_PTX_VERSION
            if path is not None:
                with triton.knobs.nvidia.scope():
                    triton.knobs.nvidia.ptxas = path
                    _wide_row[grid](hidden_states, residual, weight, output, **launch_options)
            else:
                _wide_row[grid](hidden_states, residual, weight, output, **launch_options)
            return
    kernel[grid](hidden_states, residual, weight, output, STRIPES=stripes, **launch_options)
