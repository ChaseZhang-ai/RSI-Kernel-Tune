"""Destination-passing BF16 RMSNorm over 4096 features."""

import triton
import triton.language as tl


_HIDDEN_SIZE = 4096
# Keyed by batch regime for the fixed hidden size.
# Each entry gives (output partitions, warps per CTA, pipeline stages).
_LAUNCH = {
    "single": (8, 8, 1),
    "small": (1, 8, 1),
    "streaming": (1, 4, 1),
}


@triton.jit
def _normalize_rows(
    input_ptr, weight_ptr, output_ptr,
    INPUT_ROW: tl.constexpr, INPUT_COL: tl.constexpr,
    WEIGHT_COL: tl.constexpr,
    OUTPUT_ROW: tl.constexpr, OUTPUT_COL: tl.constexpr,
    WIDTH: tl.constexpr, PARTITIONS: tl.constexpr, STREAMING: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    if PARTITIONS > 1:
        owns_column = col // (WIDTH // PARTITIONS) == tl.program_id(1)
    else:
        owns_column = tl.full((WIDTH,), True, tl.int1)

    if STREAMING:
        values = tl.load(input_ptr + row * INPUT_ROW + col * INPUT_COL)
    else:
        values = tl.load(input_ptr + row * INPUT_ROW + col * INPUT_COL, cache_modifier=".cg")
        weights = tl.load(
            weight_ptr + col * WEIGHT_COL,
            mask=owns_column, other=0, eviction_policy="evict_last",
        )

    fp32_values = values.to(tl.float32)
    mean_square = tl.sum(fp32_values * fp32_values, axis=0) * (1.0 / WIDTH)
    inv_rms = tl.rsqrt(mean_square + 1e-5)

    if STREAMING:
        weights = tl.load(weight_ptr + col * WEIGHT_COL)
    result = (fp32_values * inv_rms) * weights.to(tl.float32)
    tl.store(
        output_ptr + row * OUTPUT_ROW + col * OUTPUT_COL,
        result.to(tl.bfloat16), mask=owns_column,
    )


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    if batch == 1:
        regime = "single"
    elif batch <= 256:
        regime = "small"
    else:
        regime = "streaming"
    partitions, warps, stages = _LAUNCH[regime]

    _normalize_rows[(batch, partitions)](
        hidden_states, weight, output,
        *hidden_states.stride(), weight.stride(0), *output.stride(),
        WIDTH=_HIDDEN_SIZE, PARTITIONS=partitions, STREAMING=regime == "streaming",
        num_warps=warps, num_stages=stages,
    )
