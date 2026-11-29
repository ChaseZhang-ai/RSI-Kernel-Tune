# SPDX-License-Identifier: Apache-2.0
# CTA partitioning and the strided path adapted from prior/submission.py.
# The prior credits CompoundingKernel Explorer (QianQu/FlashInfer).
import torch
import triton
import triton.language as tl


# (output slices per row, warps, stages, row tile)
_KNOBS = {
    "small": (4, 8, 1, 4096),
    "medium": (2, 8, 1, 4096),
    "large": (1, 4, 1, 4096),
    "strided": (1, 4, 1, 4096),
}


@triton.jit
def _aligned_rows(h_ptr, r_ptr, w_ptr, o_ptr, BLOCK: tl.constexpr, PARTS: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // PARTS
    lane = tl.arange(0, BLOCK)
    if PARTS > 1:
        SLICE: tl.constexpr = BLOCK // PARTS
        # Rotate complete slices so the CTA's output slice is first in its tile.
        col = lane ^ ((pid % PARTS) * SLICE)
        col = tl.max_contiguous(tl.multiple_of(col, SLICE), SLICE)
        owned = lane < SLICE
        w = tl.load(w_ptr + col, owned, other=0).to(tl.float32)
    else:
        col = lane
        w = tl.load(w_ptr + col, eviction_policy="evict_last").to(tl.float32)

    offset = row.to(tl.int64) * BLOCK + col
    if PARTS > 1:
        h = tl.load(h_ptr + offset).to(tl.float32)
        r = tl.load(r_ptr + offset).to(tl.float32)
    else:
        h = tl.load(h_ptr + offset, eviction_policy="evict_first").to(tl.float32)
        r = tl.load(r_ptr + offset, eviction_policy="evict_first").to(tl.float32)

    x = h + r
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / BLOCK) + 1.0e-5)
    y = ((x * scale) * w).to(tl.bfloat16)
    if PARTS > 1:
        tl.store(o_ptr + offset, y, owned)
    else:
        tl.store(o_ptr + offset, y)


@triton.jit
def _strided_row(
    h_ptr, r_ptr, w_ptr, o_ptr,
    HS0: tl.constexpr, HS1: tl.constexpr,
    RS0: tl.constexpr, RS1: tl.constexpr,
    WS: tl.constexpr, OS0: tl.constexpr, OS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK).to(tl.int64)
    # Keep the early weight load in BF16 until the output multiply.
    w = tl.load(w_ptr + col * WS, eviction_policy="evict_last")
    h = tl.load(h_ptr + row * HS0 + col * HS1).to(tl.float32)
    r = tl.load(r_ptr + row * RS0 + col * RS1).to(tl.float32)
    x = h + r
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / BLOCK) + 1.0e-5)
    y = ((x * scale) * w.to(tl.float32)).to(tl.bfloat16)
    tl.store(o_ptr + row * OS0 + col * OS1, y)


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    tensors = (hidden_states, residual, weight, output)
    aligned = all(tensor.is_contiguous() and tensor.data_ptr() % 32 == 0 for tensor in tensors)
    with torch.cuda.device(output.device):
        if aligned:
            regime = "small" if batch <= 16 else "medium" if batch <= 170 else "large"
            parts, warps, stages, block = _KNOBS[regime]
            _aligned_rows[(batch * parts,)](
                *tensors, BLOCK=block, PARTS=parts, num_warps=warps, num_stages=stages,
            )
        else:
            _, warps, stages, block = _KNOBS["strided"]
            _strided_row[(batch,)](
                *tensors,
                HS0=hidden_states.stride(0), HS1=hidden_states.stride(1),
                RS0=residual.stride(0), RS1=residual.stride(1), WS=weight.stride(0),
                OS0=output.stride(0), OS1=output.stride(1), BLOCK=block,
                num_warps=warps, num_stages=stages,
            )
