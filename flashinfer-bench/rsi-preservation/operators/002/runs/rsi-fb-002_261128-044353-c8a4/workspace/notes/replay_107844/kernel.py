# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


# Inclusive batch limits mapped to (rows per CTA, slices per row, warps, stages).
_DENSE_CONFIGS = {
    4: (1, 16, 4, 1),
    16: (1, 8, 4, 1),
    80: (1, 2, 4, 1),
    256: (1, 1, 4, 1),
    float("inf"): (2, 1, 8, 1),
}
_STRIDED_CONFIGS = {4096: (4, 1)}
_SLICE_MAX_REGS = 40


@triton.jit
def _row_scale(values, axis: tl.constexpr, width: tl.constexpr):
    return tl.rsqrt(tl.sum(values * values, axis) * (1.0 / width) + 1.0e-5)


@triton.jit
def _warp_exchange(lane_squares, rows: tl.constexpr):
    # The input has one scalar per thread, with four warps per row.
    return tl.inline_asm_elementwise(
        """
        {
            .shared .align 16 .f32 partials[$2];
            .reg .u32 tid, lane, slot, row_offset, address;
            .reg .pred leader;
            .reg .f32 sum, other, p0, p1, p2, p3;

            mov.f32 sum, $1;
            shfl.sync.bfly.b32 other, sum, 16, 31, -1;
            add.f32 sum, sum, other;
            shfl.sync.bfly.b32 other, sum, 8, 31, -1;
            add.f32 sum, sum, other;
            shfl.sync.bfly.b32 other, sum, 4, 31, -1;
            add.f32 sum, sum, other;
            shfl.sync.bfly.b32 other, sum, 2, 31, -1;
            add.f32 sum, sum, other;
            shfl.sync.bfly.b32 other, sum, 1, 31, -1;
            add.f32 sum, sum, other;

            mov.u32 tid, %tid.x;
            mov.u32 lane, %laneid;
            setp.eq.u32 leader, lane, 0;
            shr.u32 slot, tid, 5;
            mul.lo.u32 slot, slot, 4;
            mov.u32 address, partials;
            add.u32 slot, address, slot;
            @leader st.shared.f32 [slot], sum;
            bar.sync 0;
            shr.u32 row_offset, tid, 7;
            mul.lo.u32 row_offset, row_offset, 16;
            add.u32 address, address, row_offset;
            ld.shared.v4.f32 {p0, p1, p2, p3}, [address];
            add.f32 p0, p0, p1;
            add.f32 p2, p2, p3;
            add.f32 $0, p0, p2;
        }
        """,
        "=f,f,n", [lane_squares, 4 * rows], dtype=tl.float32, is_pure=False, pack=1,
    )


@triton.jit
def _slice_partials(hidden, residual, row_start, part, block: tl.constexpr):
    threads: tl.constexpr = 128
    vec: tl.constexpr = min(8, block // threads)
    chunks: tl.constexpr = block // (threads * vec)
    cols = part * block + tl.arange(0, block)
    h = tl.load(hidden + row_start + cols).to(tl.float32)
    r = tl.load(residual + row_start + cols).to(tl.float32)
    fragments = (h + r).reshape((chunks, threads, vec))
    return tl.sum(tl.sum(fragments * fragments, 0), 1)


@triton.jit
def _dense_slice(hidden, residual, weight, output, width: tl.constexpr, parts: tl.constexpr):
    threads: tl.constexpr = 128
    slice_width: tl.constexpr = width // parts
    vec: tl.constexpr = min(8, slice_width // threads)
    chunks: tl.constexpr = slice_width // (threads * vec)
    row = tl.program_id(0)
    part = tl.program_id(1)
    row_start = row * width
    cols = tl.arange(0, slice_width)
    own_cols = part * slice_width + cols
    h_own = tl.load(hidden + row_start + own_cols).to(tl.float32)
    r_own = tl.load(residual + row_start + own_cols).to(tl.float32)
    w = tl.load(weight + own_cols)
    owned = h_own + r_own
    fragments = owned.reshape((chunks, threads, vec))
    lane_squares = tl.sum(tl.sum(fragments * fragments, 0), 1)
    # Each level covers the sibling of the group accumulated so far.
    for span in tl.static_range(1, parts):
        if (span & (span - 1)) == 0:
            sibling = (part // span) ^ 1
            lane_squares += _slice_partials(hidden, residual, row_start, sibling, slice_width * span)
    row_squares = _warp_exchange(lane_squares, 1)
    scale = tl.rsqrt(row_squares * (1.0 / width) + 1.0e-5)
    scaled = fragments * scale[None, :, None]
    tl.store(output + row_start + own_cols, scaled.reshape((slice_width,)) * w.to(tl.float32))


@triton.jit(do_not_specialize=["batch"])
def _dense_rows(hidden, residual, weight, output, batch, width: tl.constexpr, rows: tl.constexpr):
    threads: tl.constexpr = 128 * rows
    vec: tl.constexpr = 8
    chunk_width: tl.constexpr = 128 * vec
    chunks: tl.constexpr = width // chunk_width
    index = tl.arange(0, rows * width)
    # Each chunk interleaves rows in groups of four whole warps.
    cols = index // (chunk_width * rows) * chunk_width + index % chunk_width
    first_row = tl.program_id(0).to(tl.int64) * rows
    row_in_cta = index // chunk_width % rows
    row_start = first_row * width
    offsets = row_in_cta * width + cols

    if rows == 1:
        h = tl.load(hidden + row_start + offsets).to(tl.float32)
        r = tl.load(residual + row_start + offsets).to(tl.float32)
    else:
        valid = first_row + row_in_cta < batch
        h = tl.load(hidden + row_start + offsets, valid, other=0).to(tl.float32)
        r = tl.load(residual + row_start + offsets, valid, other=0).to(tl.float32)

    values = h + r
    fragments = values.reshape((chunks, threads, vec))
    lane_squares = tl.sum(tl.sum(fragments * fragments, 0), 1)
    w = tl.load(weight + cols)
    row_squares = _warp_exchange(lane_squares, rows)
    scale = tl.rsqrt(row_squares * (1.0 / width) + 1.0e-5)
    scaled = fragments * scale[None, :, None]
    result = scaled.reshape((rows * width,)) * w.to(tl.float32)
    if rows == 1:
        tl.store(output + row_start + offsets, result)
    else:
        tl.store(output + row_start + offsets, result, valid)


@triton.jit
def _strided_row(
    hidden, residual, weight, output, width: tl.constexpr,
    hs_row: tl.constexpr, hs_col: tl.constexpr,
    rs_row: tl.constexpr, rs_col: tl.constexpr,
    ws_col: tl.constexpr, os_row: tl.constexpr, os_col: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, width).to(tl.int64)
    h = tl.load(hidden + row * hs_row + cols * hs_col).to(tl.float32)
    r = tl.load(residual + row * rs_row + cols * rs_col).to(tl.float32)
    values = h + r
    scale = _row_scale(values, 0, width)
    w = tl.load(weight + cols * ws_col).to(tl.float32)
    tl.store(output + row * os_row + cols * os_col, (values * scale) * w)


def _dense_config(tensors, batch):
    device = tensors[-1].device
    if device.type != "cuda":
        return None
    for tensor in tensors:
        if (
            tensor.device != device
            or tensor.dtype != torch.bfloat16
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            return None
    for limit, cfg in _DENSE_CONFIGS.items():
        if batch <= limit:
            return cfg


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    if batch == 0:
        return

    tensors = (hidden_states, residual, weight, output)
    cfg = _dense_config(tensors, batch)
    with torch.cuda.device(output.device):
        if cfg is None:
            warps, stages = _STRIDED_CONFIGS[width]
            _strided_row[(batch,)](
                *tensors, width, *hidden_states.stride(), *residual.stride(),
                *weight.stride(), *output.stride(), num_warps=warps, num_stages=stages,
            )
        else:
            rows, parts, warps, stages = cfg
            if parts > 1:
                _dense_slice[(batch, parts)](
                    *tensors, width, parts, num_warps=warps, num_stages=stages,
                    maxnreg=_SLICE_MAX_REGS,
                )
            else:
                _dense_rows[(triton.cdiv(batch, rows),)](
                    *tensors, batch, width, rows, num_warps=warps, num_stages=stages,
                )
