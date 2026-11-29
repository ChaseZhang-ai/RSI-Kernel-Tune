"""Direct-launch BF16 RMSNorm for rows of 128 elements.

Based on RSI-Kernel-Tune's ako4x Triton tiered-rows kernel. The explicit
vector layout sweep was informed by the CompoundingKernel Explorer
FlashInfer/021_rmsnorm_h128 archive.
"""

import os

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout


# (row tile, warps, contiguous elements per lane) by batch regime.
_LAUNCH_CONFIGS = {
    "small": (4, 2, 16),
    "small_two_rows": (2, 1, 8),
    "small_one_row": (1, 1, 4),
    "medium": (8, 4, 16),
    "large": (32, 2, 8),
    "upper": (16, 4, 8),
}


@gluon.jit(do_not_specialize=["batch"])
def _rmsnorm(
    X, W, Y, batch, ROWS: gl.constexpr, WARPS: gl.constexpr,
    VECTOR: gl.constexpr, FULL: gl.constexpr,
):
    LANES: gl.constexpr = 128 // VECTOR
    LAYOUT: gl.constexpr = BlockedLayout(
        [1, VECTOR], [32 // LANES, LANES], [WARPS, 1], [1, 0]
    )
    rows = gl.program_id(0) * ROWS + gl.arange(
        0, ROWS, layout=gl.constexpr(SliceLayout(1, LAYOUT))
    )
    cols = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, LAYOUT)))
    offsets = rows[:, None] * 128 + cols[None, :]
    w = gl.load(W + cols)
    if FULL:
        x = gl.load(X + offsets)
    else:
        x = gl.load(X + offsets, rows[:, None] < batch, 0)

    # Keep the distributed type after global loads on fbtriton 3.7.1.
    x = gl.permute(x, (0, 1)).to(gl.float32)
    w = gl.permute(w, (0,)).to(gl.float32)
    inv_rms = gl.rsqrt(gl.sum(x * x, 1) * (1.0 / 128) + 1e-6)
    result = (x * inv_rms[:, None] * w[None, :]).to(gl.bfloat16)
    if FULL:
        gl.store(Y + offsets, result)
    else:
        gl.store(Y + offsets, result, rows[:, None] < batch)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    if batch <= 512:
        regime = "small"
        target_sms = torch.cuda.get_device_properties(hidden_states.device).multi_processor_count
        sm_limit = os.environ.get("FK_TARGET_SMS")
        if sm_limit:
            target_sms = min(target_sms, int(sm_limit))
        if triton.cdiv(batch, _LAUNCH_CONFIGS[regime][0]) < target_sms <= batch:
            regime = "small_two_rows"
            if triton.cdiv(batch, _LAUNCH_CONFIGS[regime][0]) < target_sms:
                regime = "small_one_row"
    elif batch <= 4096:
        regime = "medium"
    elif batch <= 131072:
        regime = "large"
    else:
        regime = "upper"

    rows, warps, vector = _LAUNCH_CONFIGS[regime]
    _rmsnorm[(triton.cdiv(batch, rows),)](
        hidden_states, weight, output, batch, rows, warps, vector,
        batch % rows == 0, num_warps=warps,
    )
