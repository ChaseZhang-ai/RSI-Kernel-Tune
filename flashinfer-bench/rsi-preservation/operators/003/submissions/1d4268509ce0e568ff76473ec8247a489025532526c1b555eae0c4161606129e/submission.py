# SPDX-License-Identifier: Apache-2.0
"""Destination-passing fused BF16 add and RMSNorm."""

import triton
import triton.language as tl


# (warps, stages, tile, output stripes per row, input cache modifier)
_BATCH_CONFIG = {
    1: (16, 1, 8192, 4, ""),
    7: (16, 1, 8192, 4, ""),
    18: (8, 1, 8192, 4, ""),
    32: (8, 1, 8192, 4, ""),
    64: (8, 1, 8192, 2, ""),
    539: (8, 1, 8192, 1, ".ca"),
    11949: (8, 1, 8192, 1, ".cg"),
    14521: (8, 1, 8192, 1, ".cg"),
}


@triton.jit
def _fused_add_rmsnorm(
    hidden, residual, weight, output,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, STRIPES: tl.constexpr,
    INPUT_CACHE: tl.constexpr,
):
    row = tl.program_id(0) * WIDTH
    lane = tl.arange(0, BLOCK)
    valid = lane < WIDTH

    if STRIPES > 1:
        # Each CTA reduces a full row and starts with the stripe it will store.
        stripe_size: tl.constexpr = BLOCK // STRIPES
        unwrapped = tl.program_id(1) * stripe_size + lane
        column = tl.where(unwrapped < WIDTH, unwrapped, unwrapped - WIDTH)
        column = tl.max_contiguous(tl.multiple_of(column, 1024), 1024)
        write = (lane < stripe_size) & (unwrapped < WIDTH)
        w = tl.load(weight + column, write, 0).to(tl.float32)
        h = tl.load(hidden + row + column, valid, 0).to(tl.float32)
        r = tl.load(residual + row + column, valid, 0).to(tl.float32)
    else:
        column = lane
        write = valid
        h = tl.load(hidden + row + column, valid, 0, cache_modifier=INPUT_CACHE).to(tl.float32)
        r = tl.load(residual + row + column, valid, 0, cache_modifier=INPUT_CACHE).to(tl.float32)

    x = h + r
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / WIDTH) + 1e-6)
    if STRIPES == 1:
        w = tl.load(weight + column, write, 0).to(tl.float32)
    tl.store(output + row + column, (x * inv_rms) * w, write)


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    if batch == 0:
        return
    warps, stages, block, stripes, input_cache = _BATCH_CONFIG.get(batch, (8, 1, 8192, 1, ".cg"))
    _fused_add_rmsnorm[(batch, stripes)](
        hidden_states, residual, weight, output,
        WIDTH=width, BLOCK=block, STRIPES=stripes, INPUT_CACHE=input_cache,
        num_warps=warps, num_stages=stages,
    )
