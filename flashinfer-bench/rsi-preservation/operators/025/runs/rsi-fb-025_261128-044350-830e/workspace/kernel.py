"""BF16 RMS normalization with FP32 arithmetic and destination passing."""

import os

import torch
import triton
import triton.language as tl


# Each entry fixes (width, output partitions, warps, stages, input cache modifier).
_LAUNCH = (
    (16, (4096, 8, 16, 1, "")),
    (64, (4096, 2, 16, 1, "")),
    (256, (4096, 1, 16, 1, "")),
    (None, (4096, 1, 4, 1, ".cg")),
)


@triton.jit
def _rmsnorm(
    X, W, Y,
    X_ROW: tl.constexpr, X_COL: tl.constexpr, W_COL: tl.constexpr,
    Y_ROW: tl.constexpr, Y_COL: tl.constexpr,
    WIDTH: tl.constexpr, PARTITIONS: tl.constexpr, X_CACHE: tl.constexpr,
):
    if PARTITIONS == 1:
        row = tl.program_id(0).to(tl.int64)
    else:
        row = tl.program_id(1).to(tl.int64)

    col = tl.arange(0, WIDTH)
    # For streaming batches, bypass L1 for activations while caching reused weights.
    x = tl.load(X + row * X_ROW + col * X_COL, cache_modifier=X_CACHE).to(tl.float32)
    if PARTITIONS != 1:
        # Replicate the complete RMS reduction so each CTA can write its
        # own contiguous slice without communicating with the other CTAs.
        partition = tl.program_id(0)
        owns_col = col // (WIDTH // PARTITIONS) == partition
        w = tl.load(W + col * W_COL, mask=owns_col, other=0).to(tl.float32)

    mean_square = tl.sum(x * x, axis=0) * (1.0 / WIDTH)
    inv_rms = tl.rsqrt(mean_square + 1e-5)
    if PARTITIONS == 1:
        w = tl.load(W + col * W_COL).to(tl.float32)
    out = ((x * inv_rms) * w).to(tl.bfloat16)
    dest = Y + row * Y_ROW + col * Y_COL
    if PARTITIONS == 1:
        tl.store(dest, out)
    else:
        tl.store(dest, out, mask=owns_col)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    for limit, knobs in _LAUNCH:
        if limit is None or batch <= limit:
            width, partitions, warps, stages, input_cache = knobs
            break

    if partitions > 1 and hidden_states.is_cuda:
        device_sms = torch.cuda.get_device_properties(hidden_states.device).multi_processor_count
        target_sms = min(device_sms, int(os.environ.get("FK_TARGET_SMS", device_sms)))
        if batch * partitions > target_sms:
            partitions = 1

    grid = (batch,) if partitions == 1 else (partitions, batch)
    _rmsnorm[grid](
        hidden_states, weight, output,
        *hidden_states.stride(), weight.stride(0), *output.stride(),
        WIDTH=width, PARTITIONS=partitions, X_CACHE=input_cache,
        num_warps=warps, num_stages=stages,
    )
