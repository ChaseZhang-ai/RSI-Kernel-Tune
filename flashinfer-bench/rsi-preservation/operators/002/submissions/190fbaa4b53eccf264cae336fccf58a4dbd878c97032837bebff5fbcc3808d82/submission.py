# SPDX-License-Identifier: Apache-2.0
# Dispatch and row splitting follow the supplied RSI FlashInfer 002 seed.
# The seed credits CompoundingKernel Explorer (QianQu/FlashInfer/002_fused_add_rmsnorm_h4096).
import torch
import triton
import triton.language as tl


@triton.jit
def _aligned_rms(H, R, W, O, BLOCK: tl.constexpr, PARTS: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // PARTS
    local_col = tl.arange(0, BLOCK)
    if PARTS == 1:
        offset = row * BLOCK + local_col
        h = tl.load(H + offset, cache_modifier=".cg")
        r = tl.load(R + offset, cache_modifier=".cg")
        w = tl.load(W + local_col, eviction_policy="evict_last")
    else:
        SLICE: tl.constexpr = BLOCK // PARTS
        # Put the CTA's output slice first in its register tile. The XOR
        # permutes the slices while keeping every column in the RMS statistic.
        slice_id = (local_col // SLICE) ^ (pid % PARTS)
        col = slice_id * SLICE + local_col % SLICE
        offset = row * BLOCK + col
        owns_col = local_col < SLICE
        h = tl.load(H + offset, eviction_policy="evict_last")
        r = tl.load(R + offset, eviction_policy="evict_last")
        w = tl.load(W + col, owns_col, other=0, eviction_policy="evict_last")

    x = h.to(tl.float32) + r.to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / BLOCK) + 1.0e-5)
    y = ((x * scale) * w.to(tl.float32)).to(tl.bfloat16)
    if PARTS == 1:
        tl.store(O + offset, y, cache_modifier=".cs")
    else:
        tl.store(O + offset, y, owns_col)


@triton.jit
def quartile_rows(H, R, W, O, BLOCK: tl.constexpr, PARTS: tl.constexpr):
    _aligned_rms(H, R, W, O, BLOCK, PARTS)


@triton.jit
def half_rows(H, R, W, O, BLOCK: tl.constexpr, PARTS: tl.constexpr):
    _aligned_rms(H, R, W, O, BLOCK, PARTS)


@triton.jit
def streaming_rows(H, R, W, O, BLOCK: tl.constexpr, PARTS: tl.constexpr):
    _aligned_rms(H, R, W, O, BLOCK, PARTS)


@triton.jit
def _strided_row(H, R, W, O, HS0: tl.constexpr, HS1: tl.constexpr,
                 RS0: tl.constexpr, RS1: tl.constexpr, WS: tl.constexpr,
                 OS0: tl.constexpr, OS1: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    h = tl.load(H + row * HS0 + col * HS1).to(tl.float32)
    r = tl.load(R + row * RS0 + col * RS1).to(tl.float32)
    w = tl.load(W + col * WS).to(tl.float32)
    x = h + r
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / BLOCK) + 1.0e-5)
    tl.store(O + row * OS0 + col * OS1, ((x * scale) * w).to(tl.bfloat16))

# Each row contains the kernel, CTAs per row, warps, stages, and row width.
_DISPATCH = {
    "quartile": (quartile_rows, 4, 8, 1, 4096),
    "half": (half_rows, 2, 8, 1, 4096),
    "streaming": (streaming_rows, 1, 4, 1, 4096),
    "strided": (_strided_row, 1, 4, 1, 4096),
}


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    tensors = (hidden_states, residual, weight, output)
    aligned = all(tensor.is_contiguous() and tensor.data_ptr() % 32 == 0 for tensor in tensors)
    with torch.cuda.device(output.device):
        if not aligned:
            kernel, parts, warps, stages, block = _DISPATCH["strided"]
            kernel[(batch * parts,)](
                *tensors, *hidden_states.stride(), *residual.stride(), *weight.stride(),
                *output.stride(), BLOCK=block, num_warps=warps, num_stages=stages,
            )
            return

        if batch <= 16:
            kernel, parts, warps, stages, block = _DISPATCH["quartile"]
        elif batch <= 170:
            kernel, parts, warps, stages, block = _DISPATCH["half"]
        else:
            kernel, parts, warps, stages, block = _DISPATCH["streaming"]
        kernel[(batch * parts,)](
            *tensors, BLOCK=block, PARTS=parts, num_warps=warps, num_stages=stages,
        )
