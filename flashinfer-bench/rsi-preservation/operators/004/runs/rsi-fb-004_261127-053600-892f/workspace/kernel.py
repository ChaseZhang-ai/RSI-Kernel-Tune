"""Destination-passing FP16 GEMM with FP32 accumulation."""

import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


# (rows per CTA, warps, stages) for the two short-row launch shapes.
_SHORT_ROW_CONFIG = {
    "single": (1, 8, 1),
    "paired": (2, 8, 1),
}

# Upper row-count bounds mapped to (tile M, tile N, warps, stages).
_INTERMEDIATE_ROW_CONFIG = {
    64: (8, 8, 16, 1),
    128: (16, 8, 16, 1),
    512: (16, 16, 16, 1),
    2047: (16, 8, 16, 1),
}

# (tile M, tile N, tile K, epilogue warps, operand stages).
_SUSTAINED_ROW_CONFIG = {
    "medium": (64, 128, 128, 4, 4),
    "large": (128, 128, 64, 4, 6),
}


@triton.jit(do_not_specialize=["M"])
def _short_rows(
    A, B, C, M, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr, WARPS: tl.constexpr
):
    col = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, K)
    valid_rows = rows < M

    weights = tl.load(B + col * K + k).to(tl.float32)
    activations = tl.load(
        A + rows[:, None] * K + k[None, :], valid_rows[:, None], other=0
    ).to(tl.float32)
    products = tl.reshape(activations * weights[None, :], (ROWS, WARPS, K // WARPS))
    warp_partials = tl.sum(products, axis=2)
    # Gather the warp partials into a layout that can finish the sum within a warp.
    warp_ids = tl.broadcast_to(tl.arange(0, WARPS)[None, :], (ROWS, WARPS))
    result = tl.sum(tl.gather(warp_partials, warp_ids, axis=1), axis=1)
    tl.store(C + rows * N + col, result.to(tl.float16), valid_rows)


@triton.jit
def _load_fragment(ptr, valid):
    return tl.inline_asm_elementwise(
        "{ .reg .pred p;\n"
        "  setp.ne.s32 p, $5, 0;\n"
        "  @p ld.global.v4.b32 {$0, $1, $2, $3}, [$4];\n"
        "  @!p mov.b32 $0, 0;\n"
        "  @!p mov.b32 $1, 0;\n"
        "  @!p mov.b32 $2, 0;\n"
        "  @!p mov.b32 $3, 0; }",
        "=r,=r,=r,=r,l,r",
        [ptr, valid.to(tl.int32)],
        (tl.uint32,) * 4,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _mma_step(acc, a_low, a_high, b, PAIR: tl.constexpr):
    return tl.inline_asm_elementwise(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        [
            a_low[PAIR], a_high[PAIR], a_low[PAIR + 1], a_high[PAIR + 1],
            b[PAIR], b[PAIR + 1], acc[0], acc[1], acc[2], acc[3],
        ],
        (tl.float32,) * 4,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _add_four(a0, a1, a2, a3, b0, b1, b2, b3):
    return a0 + b0, a1 + b1, a2 + b2, a3 + b3


@triton.jit
def _add_eight(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7):
    return a0 + b0, a1 + b1, a2 + b2, a3 + b3, a4 + b4, a5 + b5, a6 + b6, a7 + b7


@triton.jit
def _store_pair(ptr, low, high, valid):
    pair = tl.inline_asm_elementwise(
        "cvt.rn.f16x2.f32 $0, $2, $1;",
        "=r,f,f",
        [low, high],
        tl.uint32,
        is_pure=True,
        pack=1,
    )
    tl.store(ptr.to(tl.pointer_type(tl.uint32)), pair, valid)


@triton.jit
def _store_fragment(C, M, N: tl.constexpr, BM: tl.constexpr, row, col, values):
    _store_pair(C + row * N + col, values[0], values[1], row < M)
    if BM == 16:
        _store_pair(C + (row + 8) * N + col, values[2], values[3], row + 8 < M)


@triton.jit(do_not_specialize=["M"])
def _intermediate_rows(
    A, B, C, M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, WARPS: tl.constexpr,
):
    tile_row = tl.program_id(1) * BM
    tile_col = tl.program_id(0) * BN
    thread = tl.arange(0, WARPS * 32)
    group = (thread % 32) // 4
    # Matching K permutations let each lane load eight contiguous values
    # from each operand for two MMA instructions within its warp's K slice.
    k_base = (thread // 32) * (K // WARPS) + (thread % 4) * 8
    a = A + (tile_row + group) * K + k_base
    b = B + (tile_col + group) * K + k_base
    valid_low = tile_row + group < M
    valid_high = tile_row + group + 8 < M
    valid_weight = tl.full((WARPS * 32,), True, tl.int1)
    zero = tl.full((WARPS * 32,), 0, tl.float32)
    acc_left = (zero, zero, zero, zero)
    acc_right = (zero, zero, zero, zero)

    for step in tl.range(K // (32 * WARPS), loop_unroll_factor=2):
        k = step * 32
        a_low = _load_fragment(a + k, valid_low)
        if BM == 16:
            a_high = _load_fragment(a + 8 * K + k, valid_high)
        else:
            zero_word = tl.full((WARPS * 32,), 0, tl.uint32)
            a_high = (zero_word, zero_word, zero_word, zero_word)
        b_left = _load_fragment(b + k, valid_weight)
        acc_left = _mma_step(acc_left, a_low, a_high, b_left, 0)
        acc_left = _mma_step(acc_left, a_low, a_high, b_left, 2)
        if BN == 16:
            b_right = _load_fragment(b + 8 * K + k, valid_weight)
            acc_right = _mma_step(acc_right, a_low, a_high, b_right, 0)
            acc_right = _mma_step(acc_right, a_low, a_high, b_right, 2)

    # Reduce every FP32 fragment together after the last K step.
    partials = ()
    for i in tl.static_range(4):
        partials += (acc_left[i].reshape(WARPS, 32),)
    lane = tl.arange(0, 32)
    row = tile_row + lane // 4
    col = tile_col + 2 * (lane % 4)
    if BN == 16:
        for i in tl.static_range(4):
            partials += (acc_right[i].reshape(WARPS, 32),)
        values = tl.reduce(partials, axis=0, combine_fn=_add_eight)
        _store_fragment(C, M, N, BM, row, col + 8, (values[4], values[5], values[6], values[7]))
    else:
        values = tl.reduce(partials, axis=0, combine_fn=_add_four)
    _store_fragment(C, M, N, BM, row, col, (values[0], values[1], values[2], values[3]))


@triton.jit(do_not_specialize=["M"])
def _sustained_rows(
    A, B, C, M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    row_offset = tl.arange(0, BM)
    col = tl.arange(0, BN)
    # Flatten the tile and K loops so the generated pipeline spans tile boundaries.
    for tile in tl.range(
        tl.program_id(0), tl.cdiv(M, BM), tl.num_programs(0),
        flatten=True, warp_specialize=True,
    ):
        first_row = tile * BM
        # Put the full output width on the MMA row axis to use all TMEM rows.
        acc = tl.full((BN, BM), 0, tl.float32)
        for step in range(K // BK):
            a = A.load([first_row, step * BK])
            b = B.load([0, step * BK])
            acc = tl.dot(b, a.T, acc)

        rows = first_row + row_offset
        tl.store(C + rows[:, None] * N + col[None, :], acc.T.to(tl.float16), rows[:, None] < M)


def run(A, B, C):
    """Write the result into the caller-provided output."""
    m, k = A.shape
    n = B.shape[0]
    if m == 0 or n == 0:
        return
    if m <= 8:
        rows, warps, stages = _SHORT_ROW_CONFIG["single" if m == 2 else "paired"]
        grid = (n, triton.cdiv(m, rows))
        _short_rows[grid](
            A, B, C, m, N=n, K=k, ROWS=rows, WARPS=warps, num_warps=warps, num_stages=stages
        )
        return

    if m >= 2048:
        bm, bn, bk, warps, stages = _SUSTAINED_ROW_CONFIG["medium" if m <= 9216 else "large"]
        sm_count = torch.cuda.get_device_properties(A.device).multi_processor_count
        effective_sms = max(1, min(sm_count, int(os.environ.get("FK_TARGET_SMS", sm_count))))
        grid = (min(effective_sms, triton.cdiv(m, bm)),)
        _sustained_rows[grid](
            TensorDescriptor.from_tensor(A, [bm, bk]),
            TensorDescriptor.from_tensor(B, [bn, bk]),
            C, m, N=n, K=k, BM=bm, BN=bn, BK=bk, num_warps=warps, num_stages=stages,
        )
        return

    bound = 64 if m <= 64 else 128 if m <= 128 else 512 if m <= 512 else 2047
    bm, bn, warps, stages = _INTERMEDIATE_ROW_CONFIG[bound]
    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm))
    _intermediate_rows[grid](
        A, B, C, m, N=n, K=k, BM=bm, BN=bn, WARPS=warps, num_warps=warps, num_stages=stages
    )
