"""BF16 RMSNorm over 4096 columns with FP32 normalization and a DPS entry point."""

import os

import torch
import triton
import triton.language as tl


_HIDDEN_SIZE = 4096
# Upper batch bound -> (output partitions per row, warps, stages, streaming).
_LAUNCH = {
    1: (8, 8, 1, False),
    16: (4, 8, 1, False),
    79: (2, 4, 1, False),
    256: (1, 4, 1, False),
    float("inf"): (1, 8, 1, True),
}
_STRIDED_LAUNCH = (4, 1)


@triton.jit
def _packed_rmsnorm(
    hidden_states,
    weight,
    output,
    PAIRS: tl.constexpr,
    PARTITIONS: tl.constexpr,
    STREAMING: tl.constexpr,
    LANE_CONTIGUOUS: tl.constexpr,
):
    row = tl.program_id(0)
    index = tl.arange(0, PAIRS)
    WIDTH: tl.constexpr = PAIRS // PARTITIONS
    if PARTITIONS > 1:
        # Each CTA reduces the entire row. Rotate its own output interval to
        # the start of the vector so the weight and store masks are static.
        origin = tl.program_id(1) * WIDTH
        column = tl.max_contiguous((index + origin) % PAIRS, WIDTH)
    else:
        column = index

    offset = row * PAIRS + column
    x_ptr = hidden_states.to(tl.pointer_type(tl.uint32))
    w_ptr = weight.to(tl.pointer_type(tl.uint32))
    y_ptr = output.to(tl.pointer_type(tl.uint32))
    if STREAMING:
        packed_x = tl.load(x_ptr + offset, cache_modifier=".cg")
    else:
        packed_x = tl.load(x_ptr + offset)
    packed_w = tl.load(w_ptr + column, index < WIDTH, other=0, eviction_policy="evict_last")

    # Widen each BF16 halfword exactly by putting it in the upper half of
    # an FP32 word. The two squares and the row reduction stay in FP32.
    x_low = (packed_x << 16).to(tl.float32, bitcast=True)
    x_high = (packed_x & 0xFFFF0000).to(tl.float32, bitcast=True)
    pair_square = tl.fma(x_high, x_high, x_low * x_low)
    if LANE_CONTIGUOUS:
        # Group the eight square contributions owned by each lane and form a
        # three-level tree before the warp and CTA scalar exchange.
        LANES: tl.constexpr = 256
        GROUPS: tl.constexpr = PAIRS // (LANES * LANE_CONTIGUOUS)
        squares = tl.reshape(pair_square, (GROUPS, LANES, LANE_CONTIGUOUS))
        squares = tl.reshape(tl.permute(squares, (1, 0, 2)), (LANES, 2, 2, 2))
        squares = tl.sum(squares, axis=3)
        squares = tl.sum(squares, axis=2)
        squares = tl.sum(squares, axis=1)
        sum_square = tl.sum(squares, axis=0)
    else:
        sum_square = tl.sum(pair_square, axis=0)
    inv_rms = tl.rsqrt(sum_square * (0.5 / PAIRS) + 1e-5)

    # Keep the two FP32 multiplies in reference order and round once to BF16.
    packed_y = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 wlo, whi;
            .reg .b64 x, w, inv, y;
            .reg .f32 ylo, yhi;
            shl.b32 wlo, $3, 16;
            and.b32 whi, $3, 0xffff0000;
            mov.b64 x, {$1, $2};
            mov.b64 w, {wlo, whi};
            mov.b64 inv, {$4, $4};
            mul.rn.f32x2 y, x, inv;
            mul.rn.f32x2 y, y, w;
            mov.b64 {ylo, yhi}, y;
            cvt.rn.bf16x2.f32 $0, yhi, ylo;
        }
        """,
        constraints="=r,f,f,r,f",
        args=[x_low, x_high, packed_w, inv_rms],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    if STREAMING:
        tl.store(y_ptr + offset, packed_y, index < WIDTH, cache_modifier=".cs")
    else:
        tl.store(y_ptr + offset, packed_y, index < WIDTH)


@triton.jit
def _strided_rmsnorm(
    hidden_states,
    weight,
    output,
    X_ROW: tl.constexpr,
    X_COL: tl.constexpr,
    W_COL: tl.constexpr,
    Y_ROW: tl.constexpr,
    Y_COL: tl.constexpr,
    HIDDEN: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.arange(0, HIDDEN)
    values = tl.load(hidden_states + row * X_ROW + column * X_COL).to(tl.float32)
    scales = tl.load(weight + column * W_COL).to(tl.float32)
    sum_square = tl.sum(values * values, axis=0)
    inv_rms = tl.rsqrt(sum_square * (1.0 / HIDDEN) + 1e-5)
    tl.store(output + row * Y_ROW + column * Y_COL, (values * inv_rms) * scales)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    if (
        hidden_states.is_contiguous()
        and weight.is_contiguous()
        and output.is_contiguous()
        and (hidden_states.data_ptr() | weight.data_ptr() | output.data_ptr()) % 4 == 0
    ):
        for limit, (partitions, warps, stages, streaming) in _LAUNCH.items():
            if batch <= limit:
                break
        if partitions > 1:
            properties = torch.cuda.get_device_properties(hidden_states.device)
            sms = getattr(properties, "multi_processor_count", batch)
            override = os.getenv("FK_TARGET_SMS")
            if override:
                sms = min(sms, int(override))
            while partitions > 1 and batch * partitions > sms:
                partitions //= 2
        lane_contiguous = 0
        if warps == 8:
            # Triton uses a four-word layout when any packed access can be
            # vectorized with the launcher's 16-byte alignment specialization.
            aligned = any(t.data_ptr() % 16 == 0 for t in (hidden_states, weight, output))
            lane_contiguous = 4 if aligned else 1
        _packed_rmsnorm[(batch, partitions)](
            hidden_states, weight, output, _HIDDEN_SIZE // 2, partitions,
            streaming, lane_contiguous, num_warps=warps, num_stages=stages,
        )
    else:
        warps, stages = _STRIDED_LAUNCH
        _strided_rmsnorm[(batch,)](
            hidden_states, weight, output, *hidden_states.stride(),
            weight.stride(0), *output.stride(), _HIDDEN_SIZE,
            num_warps=warps, num_stages=stages,
        )
