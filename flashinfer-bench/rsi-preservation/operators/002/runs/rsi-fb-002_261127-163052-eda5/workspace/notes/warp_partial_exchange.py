"""Check that the aligned warp layout gives every output lane all CTA partials."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _fold_warp_partials(partial, WARPS: tl.constexpr):
    return tl.inline_asm_elementwise(
        """
        {
            .shared .align 16 .f32 partials[$2];
            .reg .u32 tid, lane, offset, base;
            .reg .pred leader;
            .reg .f32 p<8>, a, b;

            mov.u32 tid, %tid.x;
            mov.u32 lane, %laneid;
            shr.u32 offset, tid, 3;
            setp.eq.u32 leader, lane, 0;
            mov.u32 base, partials;
            add.u32 offset, offset, base;
            @leader st.shared.f32 [offset], $1;
            bar.sync 0;
            ld.shared.v4.f32 {p0, p1, p2, p3}, [partials];
            add.f32 a, p0, p1;
            add.f32 b, p2, p3;
        """ + (
            """
            ld.shared.v4.f32 {p4, p5, p6, p7}, [partials + 16];
            add.f32 p4, p4, p5;
            add.f32 p6, p6, p7;
            add.f32 a, a, b;
            add.f32 b, p4, p6;
            """ if WARPS == 8 else ""
        ) + """
            add.f32 $0, a, b;
        }
        """,
        constraints="=f,f,n",
        args=[partial, WARPS],
        dtype=tl.float32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _exchange(X, Y, WARPS: tl.constexpr, PARTS: tl.constexpr):
    BLOCK: tl.constexpr = 4096
    SLICE: tl.constexpr = BLOCK // PARTS
    WARP_COLS: tl.constexpr = 256
    CHUNKS: tl.constexpr = BLOCK // (WARPS * WARP_COLS)

    pid = tl.program_id(0)
    row_start = (pid // PARTS) * BLOCK
    local_col = tl.arange(0, BLOCK)
    slice_id = (local_col // SLICE) ^ (pid % PARTS)
    col = slice_id * SLICE + local_col % SLICE
    values = tl.load(X + row_start + col).to(tl.float32)
    values_by_warp = values.reshape(CHUNKS, WARPS, WARP_COLS)
    partial = tl.sum(tl.sum(values_by_warp, 0), 1)
    total = _fold_warp_partials(partial, WARPS)
    result = (total[None, :, None] + values_by_warp).reshape(BLOCK)
    tl.store(Y + row_start + col, result.to(tl.bfloat16), local_col < SLICE)


def main():
    block = 4096
    inputs = np.zeros((7, block), dtype=np.float32)
    for row, stride in enumerate((8, 128, 256, 512, 1024, 2048, 4096)):
        for j, col in enumerate(range(stride - 1, block, stride)):
            if j % max(1, 128 // stride) == 0:
                inputs[row, col] = 1 + j % 4
    reference = inputs + inputs.sum(axis=1, keepdims=True)
    x = torch.from_numpy(inputs).to(device="cuda", dtype=torch.bfloat16)
    max_diff = 0.0
    for warps, parts in ((4, 1), (8, 2), (8, 4)):
        result = torch.empty_like(x)
        _exchange[(inputs.shape[0] * parts,)](x, result, warps, parts, num_warps=warps)
        diff = np.abs(result.float().cpu().numpy() - reference).max()
        max_diff = float(np.maximum(max_diff, diff))
    verdict = "PASS" if max_diff == 0.0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")


if __name__ == "__main__":
    main()
