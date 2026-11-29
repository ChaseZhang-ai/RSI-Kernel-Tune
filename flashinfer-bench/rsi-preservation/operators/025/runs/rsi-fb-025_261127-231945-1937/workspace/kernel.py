"""BF16 RMS normalization with FP32 arithmetic and a DPS entry point."""

import os

import torch
import triton
import triton.language as tl


# Per batch-size regime: row tile, output partition limit, warps, stages.
_KNOBS = {
    "latency": (1, 16, 1, 1),
    "rows": (1, 1, 4, 1),
    "streaming": (2, 1, 8, 1),
}
_HIDDEN = 4096


@triton.jit
def _warp_rows(X, W, Y, XS0: tl.constexpr, XS1: tl.constexpr,
               WS: tl.constexpr, YS0: tl.constexpr, YS1: tl.constexpr,
               H: tl.constexpr, OUTPUT_TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, H)
    x = tl.load(X + row * XS0 + col * XS1)

    # Each CTA owns a disjoint output slice. Reloading the slice leaves
    # the full row out of the register live range after the reduction.
    out_col = tl.program_id(1) * OUTPUT_TILE + tl.arange(0, OUTPUT_TILE)
    values = tl.load(X + row * XS0 + out_col * XS1).to(tl.float32)
    weight = tl.load(W + out_col * WS).to(tl.float32)

    x = x.to(tl.float32)
    squares = (x * x).reshape((4, 4, H // 16))
    partial = tl.sum(tl.sum(squares, 0), 0)
    inv_rms = tl.rsqrt(tl.sum(partial, 0) * (1.0 / H) + 1e-5)
    tl.store(Y + row * YS0 + out_col * YS1, (values * inv_rms) * weight)


@triton.jit(do_not_specialize=["batch"])
def _row_tiles(X, W, Y, batch, XS0: tl.constexpr, XS1: tl.constexpr,
               WS: tl.constexpr, YS0: tl.constexpr, YS1: tl.constexpr,
               H: tl.constexpr, ROWS: tl.constexpr, HAS_TAIL: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, H)
    x_offset = row[:, None] * XS0 + col[None, :] * XS1
    if HAS_TAIL:
        x = tl.load(X + x_offset, row[:, None] < batch, 0).to(tl.float32)
    else:
        x = tl.load(X + x_offset).to(tl.float32)
    weight = tl.load(W + col * WS).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / H) + 1e-5)
    y = (x * inv_rms[:, None]) * weight[None, :]
    y_offset = row[:, None] * YS0 + col[None, :] * YS1
    if HAS_TAIL:
        tl.store(Y + y_offset, y, row[:, None] < batch)
    else:
        tl.store(Y + y_offset, y)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return
    strides = (*hidden_states.stride(), weight.stride(0), *output.stride())

    if batch <= 64:
        _, partition_limit, warps, stages = _KNOBS["latency"]
        physical_sms = torch.cuda.get_device_properties(output.device).multi_processor_count
        target_sms = max(1, min(physical_sms, int(os.environ.get("FK_TARGET_SMS", physical_sms))))
        partitions = 1 << (max(1, min(partition_limit, target_sms // batch)).bit_length() - 1)
        if partitions > 1:
            _warp_rows[(batch, partitions)](
                hidden_states, weight, output, *strides, _HIDDEN, _HIDDEN // partitions,
                num_warps=warps, num_stages=stages,
            )
            return

    regime = "streaming" if batch >= 1024 else "rows"
    rows, _, warps, stages = _KNOBS[regime]
    _row_tiles[(triton.cdiv(batch, rows),)](
        hidden_states, weight, output, batch, *strides, _HIDDEN, rows, batch % rows != 0,
        num_warps=warps, num_stages=stages,
    )
