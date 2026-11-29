# SPDX-License-Identifier: Apache-2.0
# Row partitioning follows the supplied Apache-2.0 prior submission.
import torch
import triton
import triton.language as tl


# (partitions, columns per partition, warps, stages)
_ROW_CONFIGS = {
    "quarter": (4, 1024, 8, 1),
    "half": (2, 2048, 8, 1),
    "dense": (1, 4096, 4, 1),
    "strided": (1, 4096, 4, 1),
}


@triton.jit
def _fused_row(
    H, R, W, O,
    HS0: tl.constexpr, HS1: tl.constexpr,
    RS0: tl.constexpr, RS1: tl.constexpr,
    WS: tl.constexpr,
    OS0: tl.constexpr, OS1: tl.constexpr,
    PARTITIONS: tl.constexpr, SLICE: tl.constexpr, DENSE: tl.constexpr,
):
    program = tl.program_id(0)
    row = program // PARTITIONS
    partition = program % PARTITIONS
    local_col = tl.arange(0, SLICE)
    if not DENSE:
        row = row.to(tl.int64)
        local_col = local_col.to(tl.int64)

    h_row = H + row * HS0
    r_row = R + row * RS0
    o_row = O + row * OS0
    col = partition * SLICE + local_col

    if DENSE and PARTITIONS == 1:
        h = tl.load(h_row + col, cache_modifier=".cg")
        r = tl.load(r_row + col, cache_modifier=".cg")
    else:
        h = tl.load(h_row + col * HS1)
        r = tl.load(r_row + col * RS1)
    owned = h.to(tl.float32) + r.to(tl.float32)
    sum_sq = owned * owned

    # Start with the slice this CTA will write, then add every other slice
    # to the statistic without retaining those values for the epilogue.
    for other in tl.static_range(1, PARTITIONS):
        other_col = (partition ^ other) * SLICE + local_col
        h = tl.load(h_row + other_col * HS1).to(tl.float32)
        r = tl.load(r_row + other_col * RS1).to(tl.float32)
        added = h + r
        sum_sq = tl.fma(added, added, sum_sq)

    scale = tl.rsqrt(tl.sum(sum_sq, axis=0) * (1.0 / 4096) + 1.0e-5)
    weight = tl.load(W + col * WS).to(tl.float32)
    result = ((owned * scale) * weight).to(tl.bfloat16)
    if DENSE and PARTITIONS == 1:
        tl.store(o_row + col, result, cache_modifier=".cs")
    else:
        tl.store(o_row + col * OS1, result)


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    tensors = (hidden_states, residual, weight, output)
    dense = all(tensor.is_contiguous() and tensor.data_ptr() % 32 == 0 for tensor in tensors)
    if dense:
        strides = (4096, 1, 4096, 1, 1, 4096, 1)
        if batch <= 16:
            regime = "quarter"
        elif batch <= 170:
            regime = "half"
        else:
            regime = "dense"
    else:
        strides = (*hidden_states.stride(), *residual.stride(), *weight.stride(), *output.stride())
        regime = "strided"

    partitions, columns, warps, stages = _ROW_CONFIGS[regime]
    with torch.cuda.device(output.device):
        _fused_row[(batch * partitions,)](
            *tensors, *strides,
            PARTITIONS=partitions, SLICE=columns, DENSE=dense,
            num_warps=warps, num_stages=stages,
        )
