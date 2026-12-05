"""Fused destination-passing BF16 RMSNorm for 128 channels."""

import triton
import triton.language as tl


# (maximum batch, rows per CTA, warps, channels per lane)
_TIERS = (
    (512, 4, 2, 16),
    (4096, 8, 4, 16),
    (131072, 32, 2, 8),
    (float("inf"), 16, 4, 8),
)


@triton.jit(do_not_specialize=["batch"])
def _rmsnorm(x_ptr, weight_ptr, out_ptr, batch, ROWS: tl.constexpr,
             PACK: tl.constexpr, FULL: tl.constexpr):
    # Axis order is (lane group along channels, row, channels within a pack).
    # The shallow tiers replicate rows to fill their extra warp slots.
    ROW_SLOTS: tl.constexpr = ROWS * 2 if PACK == 16 else ROWS
    slot = tl.arange(0, ROW_SLOTS)
    row = tl.program_id(0) * ROWS + slot % ROWS
    group = tl.arange(0, 128 // PACK)
    element = tl.arange(0, 8)
    channel = group[:, None, None] * PACK + element[None, None, :]
    offset = row[None, :, None] * 128 + channel
    # Give the broadcast weights the same lane layout as the activations.
    weight_offset = tl.broadcast_to(channel, (128 // PACK, ROW_SLOTS, 8))

    if FULL:
        row_mask = None
        load_other = None
    else:
        row_mask = row[None, :, None] < batch
        load_other = 0

    if PACK == 16:
        store_mask = slot[None, :, None] < ROWS
        if not FULL:
            store_mask = store_mask & row_mask
    else:
        store_mask = row_mask

    x_lo = tl.load(x_ptr + offset, row_mask, load_other).to(tl.float32)
    w_lo = tl.load(weight_ptr + weight_offset).to(tl.float32)
    squares = x_lo * x_lo
    if PACK == 16:
        x_hi = tl.load(x_ptr + offset + 8, row_mask, load_other).to(tl.float32)
        w_hi = tl.load(weight_ptr + weight_offset + 8).to(tl.float32)
        squares += x_hi * x_hi

    # Reduce the register pack first, then the lanes belonging to each row.
    square_sum = tl.sum(tl.sum(squares, 2), 0)
    inverse_rms = tl.rsqrt(square_sum * (1.0 / 128) + 1.0e-6)[None, :, None]
    y_lo = (x_lo * inverse_rms * w_lo).to(tl.bfloat16)
    tl.store(out_ptr + offset, y_lo, store_mask)
    if PACK == 16:
        y_hi = (x_hi * inverse_rms * w_hi).to(tl.bfloat16)
        tl.store(out_ptr + offset + 8, y_hi, store_mask)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    for max_batch, rows, warps, pack in _TIERS:
        if batch <= max_batch:
            break

    _rmsnorm[(triton.cdiv(batch, rows),)](
        hidden_states, weight, output, batch,
        ROWS=rows, PACK=pack, FULL=batch % rows == 0, num_warps=warps,
    )
