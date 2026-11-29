"""Direct-launch BF16 RMSNorm for rows of 128 elements.

Based on RSI-Kernel-Tune's ako4x Triton tiered-rows kernel. The explicit
vector layout sweep was informed by the CompoundingKernel Explorer
FlashInfer/021_rmsnorm_h128 archive.
"""

from bisect import bisect_left

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout


_BATCH_LIMITS = (512, 4096, 131072)
# Rows per CTA, warps per CTA, contiguous elements per lane, pipeline stages.
_LAUNCH_CONFIGS = (
    (4, 2, 16, 3),
    (8, 4, 16, 3),
    (32, 2, 8, 3),
    (16, 4, 8, 3),
)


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


# D0.2 bounds ordinary GPR liveness per thread, including live values carried
# across interleaved row fragments. Each fragment loads and converts its BF16
# inputs, finishes the FP32 reduction, scales in FP32, then packs and stores
# directly. Reduction partials end at the inverse RMS and the BF16 conversion
# consumes each FP32 output fragment at its last use.
# Rows  Variant       Load  Reduction  Scale  Pack/store
# 4/8   Full tile       31         30     31          29
# 4/8   Masked tail     29         30     29          28
# 32    Full tile       53         54     54          48
# 32    Masked tail     70         70     70          70
# 16    Full tile       26         28     26          25
# 16    Masked tail     27         27     27          27


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    rows, warps, vector, stages = _LAUNCH_CONFIGS[bisect_left(_BATCH_LIMITS, batch)]
    _rmsnorm[(triton.cdiv(batch, rows),)](
        hidden_states, weight, output, batch, rows, warps, vector,
        batch % rows == 0, num_warps=warps, num_stages=stages,
    )
