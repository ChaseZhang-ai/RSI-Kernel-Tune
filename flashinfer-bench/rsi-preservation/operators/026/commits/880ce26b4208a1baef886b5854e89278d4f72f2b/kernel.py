# SPDX-License-Identifier: Apache-2.0
# Based on RSI-Kernel-Tune's sol-example-triton-rmsnorm.
# CTA replication for small batches was inspired by QianQu's
# CompoundingKernel-Explorer, FlashInfer/026_rmsnorm_h7168.
import triton
import triton.language as tl


_LAUNCH = {
    1: (512, 16, 3),
    7: (1024, 16, 3),
    32: (2048, 16, 3),
    64: (4096, 16, 3),
    "medium": (None, 8, 3),
    "large": (None, 4, 3),
}


@triton.jit
def _small(X, W, Y, TILE: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 8192)
    group = (lane // TILE) ^ tl.program_id(1)
    col = group * TILE + lane % TILE
    valid = col < 7168

    # XOR permutes all groups and maps the leading group to this CTA's tile.
    x = tl.load(X + row * 7168 + col, valid, 0).to(tl.float32)
    owned = lane < TILE
    if 7168 % TILE != 0:
        owned &= valid
    w = tl.load(W + col, owned, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 7168) + 1e-6)
    tl.store(Y + row * 7168 + col, (x * scale) * w, owned)


@triton.jit
def _medium(X, W, Y):
    row = tl.program_id(0)
    col = tl.arange(0, 8192)
    valid = col < 7168
    x = tl.load(X + row * 7168 + col, valid, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 7168) + 1e-6)
    w = tl.load(W + col, valid, 0).to(tl.float32)
    tl.store(Y + row * 7168 + col, (x * scale) * w, valid)


@triton.jit
def _large(X, W, Y):
    row = tl.program_id(0)
    lane = tl.arange(0, 1024)
    base = X + row * 7168 + lane
    squares = tl.full((1024,), 0, tl.float32)
    values = ()
    for segment in tl.static_range(7):
        x = tl.load(base + segment * 1024, cache_modifier=".cg")
        values += (x,)
        xf = x.to(tl.float32)
        squares = tl.fma(xf, xf, squares)

    scale = tl.rsqrt(tl.sum(squares, 0) * (1.0 / 7168) + 1e-6)
    for segment in tl.static_range(7):
        col = lane + segment * 1024
        w = tl.load(W + col).to(tl.float32)
        y = (values[segment].to(tl.float32) * scale) * w
        tl.store(Y + row * 7168 + col, y, cache_modifier=".cs")


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch <= 64:
        bucket = 1 if batch == 1 else 7 if batch <= 7 else 32 if batch <= 32 else 64
        tile, warps, stages = _LAUNCH[bucket]
        _small[(batch, triton.cdiv(7168, tile))](
            hidden_states, weight, output, tile, num_warps=warps, num_stages=stages
        )
    elif batch < 1024:
        _, warps, stages = _LAUNCH["medium"]
        _medium[(batch,)](hidden_states, weight, output, num_warps=warps, num_stages=stages)
    else:
        _, warps, stages = _LAUNCH["large"]
        _large[(batch,)](hidden_states, weight, output, num_warps=warps, num_stages=stages)
