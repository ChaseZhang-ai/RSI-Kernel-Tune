"""BF16 RMS normalization over 4096 channels, with FP32 arithmetic."""

import triton
import triton.language as tl


_WIDTH = 4096
# Output partitions, CTA warps, and pipeline stages by batch-size regime.
_PACKED_CONFIG = {
    "single": (8, 4, 1),
    "small": (2, 8, 1),
    "medium": (1, 8, 1),
    "large": (1, 4, 1),
}
_STRIDED_CONFIG = (4, 1)


@triton.jit
def _add_squares(acc, packed):
    return tl.inline_asm_elementwise(
        """{
            .reg .b16 x0, x1;
            .reg .f32 sum;
            mov.b32 {x0, x1}, $2;
            fma.rn.f32.bf16 sum, x0, x0, $1;
            fma.rn.f32.bf16 $0, x1, x1, sum;
        }""",
        constraints="=f,f,r",
        args=[acc, packed],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _scale_pair(x, weight, inv_rms):
    # Widen the two BF16 fields by moving their bits to the high halves of FP32.
    return tl.inline_asm_elementwise(
        """{
            .reg .b32 x0, x1, w0, w1;
            .reg .b64 x_pair, w_pair, rms_pair, result;
            .reg .f32 y0, y1;
            shl.b32 x0, $1, 16;
            and.b32 x1, $1, 0xffff0000;
            shl.b32 w0, $2, 16;
            and.b32 w1, $2, 0xffff0000;
            mov.b64 x_pair, {x0, x1};
            mov.b64 w_pair, {w0, w1};
            mov.b64 rms_pair, {$3, $3};
            mul.rn.f32x2 result, x_pair, rms_pair;
            mul.rn.f32x2 result, result, w_pair;
            mov.b64 {y0, y1}, result;
            cvt.rn.bf16x2.f32 $0, y1, y0;
        }""",
        constraints="=r,r,r,r",
        args=[x, weight, inv_rms.to(tl.uint32, bitcast=True)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _rmsnorm_packed(x_ptr, w_ptr, y_ptr, WIDTH: tl.constexpr,
                    PARTS: tl.constexpr, STREAMING: tl.constexpr):
    words_per_row: tl.constexpr = WIDTH // 2
    words_per_part: tl.constexpr = words_per_row // PARTS
    row = tl.program_id(0)
    part = tl.program_id(1)
    col = tl.arange(0, words_per_part)
    owned = part * words_per_part + col

    x_row = x_ptr.to(tl.pointer_type(tl.uint32)) + row * words_per_row
    w_row = w_ptr.to(tl.pointer_type(tl.uint32))
    y_row = y_ptr.to(tl.pointer_type(tl.uint32)) + row * words_per_row

    if STREAMING:
        x = tl.load(x_row + owned, cache_modifier=".cg")
    else:
        x = tl.load(x_row + owned)
    w = tl.load(w_row + owned, eviction_policy="evict_last")

    zero = tl.full((words_per_part,), 0, tl.float32)
    sums = _add_squares(zero, x)
    if PARTS > 1:
        # A CTA reduces the full row while keeping its own output slice live.
        peer = ((part + 1) % PARTS) * words_per_part + col
        odd_sums = _add_squares(zero, tl.load(x_row + peer))
        for step in tl.static_range(2, PARTS, 2):
            even_peer = ((part + step) % PARTS) * words_per_part + col
            odd_peer = ((part + step + 1) % PARTS) * words_per_part + col
            sums = _add_squares(sums, tl.load(x_row + even_peer))
            odd_sums = _add_squares(odd_sums, tl.load(x_row + odd_peer))
        sums += odd_sums

    inv = tl.rsqrt(tl.sum(sums, 0) * (1.0 / WIDTH) + 1.0e-5)
    tl.store(y_row + owned, _scale_pair(x, w, inv))


@triton.jit
def _rmsnorm_strided(x_ptr, w_ptr, y_ptr, WIDTH: tl.constexpr,
                     x_row_stride, x_col_stride, w_stride, y_row_stride, y_col_stride):
    row = tl.program_id(0)
    channels = tl.arange(0, WIDTH)
    x = tl.load(x_ptr + row * x_row_stride + channels * x_col_stride).to(tl.float32)
    w = tl.load(w_ptr + channels * w_stride).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / WIDTH) + 1.0e-5)
    tl.store(y_ptr + row * y_row_stride + channels * y_col_stride, x * inv * w)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    if (
        hidden_states.is_contiguous() and weight.is_contiguous() and output.is_contiguous()
        and (hidden_states.data_ptr() | weight.data_ptr() | output.data_ptr()) % 16 == 0
    ):
        if batch >= 4096:
            regime = "large"
        elif batch == 1:
            regime = "single"
        elif batch <= 79:
            regime = "small"
        else:
            regime = "medium"
        parts, warps, stages = _PACKED_CONFIG[regime]
        _rmsnorm_packed[(batch, parts)](
            hidden_states, weight, output, WIDTH=_WIDTH, PARTS=parts,
            STREAMING=regime == "large", num_warps=warps, num_stages=stages,
        )
    else:
        warps, stages = _STRIDED_CONFIG
        _rmsnorm_strided[(batch,)](
            hidden_states, weight, output, WIDTH=_WIDTH,
            x_row_stride=hidden_states.stride(0), x_col_stride=hidden_states.stride(1),
            w_stride=weight.stride(0), y_row_stride=output.stride(0),
            y_col_stride=output.stride(1),
            num_warps=warps, num_stages=stages,
        )
