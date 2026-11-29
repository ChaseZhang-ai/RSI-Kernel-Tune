"""BF16 RMS normalization with FP32 arithmetic and destination passing."""

import os

import torch
import triton
import triton.language as tl


# Each entry fixes (row width, output partitions, warps, pipeline stages).
_LAUNCH = (
    (16, (4096, 8, 4, 1)),
    (64, (4096, 2, 8, 1)),
    (256, (4096, 1, 16, 1)),
    (None, (4096, 1, 4, 1)),
)
_SMALL_WHOLE_ROW_WARPS = 16


@triton.jit
def _rmsnorm(
    X, W, Y,
    X_ROW: tl.constexpr, X_COL: tl.constexpr, W_COL: tl.constexpr,
    Y_ROW: tl.constexpr, Y_COL: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, WIDTH)
    x = tl.load(X + row * X_ROW + col * X_COL).to(tl.float32)
    mean_square = tl.sum(x * x, axis=0) * (1.0 / WIDTH)
    inv_rms = tl.rsqrt(mean_square + 1e-5)
    w = tl.load(W + col * W_COL).to(tl.float32)
    out = ((x * inv_rms) * w).to(tl.bfloat16)
    tl.store(Y + row * Y_ROW + col * Y_COL, out)


@triton.jit
def _rmsnorm_partition(
    X, W, Y,
    X_ROW: tl.constexpr, X_COL: tl.constexpr, W_COL: tl.constexpr,
    Y_ROW: tl.constexpr, Y_COL: tl.constexpr,
    WIDTH: tl.constexpr, PARTITIONS: tl.constexpr,
):
    partition = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    CHUNK: tl.constexpr = WIDTH // PARTITIONS
    lane_col = tl.arange(0, CHUNK)
    owned_col = partition * CHUNK + lane_col
    x_row = X + row * X_ROW
    x = tl.load(x_row + owned_col * X_COL).to(tl.float32)
    sum_squares = x * x

    # XOR visits every chunk once and keeps the owned chunk in registers.
    # All lanes contribute to both the reduction and the contiguous epilogue.
    for offset in tl.static_range(1, PARTITIONS):
        col = (partition ^ offset) * CHUNK + lane_col
        values = tl.load(x_row + col * X_COL).to(tl.float32)
        sum_squares = tl.fma(values, values, sum_squares)

    w = tl.load(W + owned_col * W_COL).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(sum_squares, axis=0) * (1.0 / WIDTH) + 1e-5)
    out = ((x * inv_rms) * w).to(tl.bfloat16)
    tl.store(Y + row * Y_ROW + owned_col * Y_COL, out)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    for limit, knobs in _LAUNCH:
        if limit is None or batch <= limit:
            width, partitions, warps, stages = knobs
            break

    x_row, x_col = hidden_states.stride()
    w_col = weight.stride(0)
    y_row, y_col = output.stride()
    strides = (x_row, x_col, w_col, y_row, y_col)

    if partitions > 1:
        # The vectorized partition path requires unit column strides and
        # 16-byte alignment at each base pointer and row start.
        aligned = (
            x_col == w_col == y_col == 1
            and x_row % 8 == y_row % 8 == 0
            and hidden_states.data_ptr() % 16 == 0
            and weight.data_ptr() % 16 == 0
            and output.data_ptr() % 16 == 0
        )
        if aligned and width % partitions == 0:
            if hidden_states.is_cuda:
                device_sms = torch.cuda.get_device_properties(hidden_states.device).multi_processor_count
                target_sms = min(device_sms, int(os.environ.get("FK_TARGET_SMS", device_sms)))
            else:
                target_sms = batch * partitions

            if batch * partitions <= target_sms:
                _rmsnorm_partition[(partitions, batch)](
                    hidden_states, weight, output, *strides,
                    WIDTH=width, PARTITIONS=partitions, num_warps=warps, num_stages=stages,
                )
                return
        warps = _SMALL_WHOLE_ROW_WARPS

    _rmsnorm[(batch,)](
        hidden_states, weight, output, *strides,
        WIDTH=width, num_warps=warps, num_stages=stages,
    )
