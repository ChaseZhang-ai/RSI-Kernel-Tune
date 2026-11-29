"""Check the thread-to-row mapping of the aligned FP32 warp-partial exchange."""

import torch
import triton
import triton.language as tl


@triton.jit
def _warp_exchange(lane_squares, rows: tl.constexpr):
    # Four warps serve each row. Only their leaders publish to the row's
    # four FP32 slots, and each lane reads the slots for its own row.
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
def _check_exchange(source, output, rows: tl.constexpr, vec: tl.constexpr, chunks: tl.constexpr):
    threads: tl.constexpr = 128 * rows
    chunk_width: tl.constexpr = 128 * vec
    width: tl.constexpr = chunks * chunk_width
    index = tl.arange(0, rows * width)
    cols = index // (chunk_width * rows) * chunk_width + index % chunk_width
    row = index // chunk_width % rows
    offsets = (tl.program_id(0) * rows + row) * width + cols

    values = tl.load(source + offsets).to(tl.float32).reshape((chunks, threads, vec))
    lane_sums = tl.sum(tl.sum(values, 0), 1)
    row_sums = _warp_exchange(lane_sums, rows)
    result = tl.broadcast_to(row_sums[None, :, None], (chunks, threads, vec))
    tl.store(output + offsets, result.reshape((rows * width,)))


def main():
    cases = ((1, 2, 1), (1, 4, 1), (1, 8, 2), (1, 8, 4), (2, 8, 4))
    max_diff = 0.0
    for rows, vec, chunks in cases:
        width = chunks * 128 * vec
        programs = 3
        row = torch.arange(rows * programs, dtype=torch.float32)[:, None]
        col = torch.arange(width, dtype=torch.float32)[None, :]
        # Distinct row and warp contributions catch a read from the wrong
        # row, a lost warp, or an exchange executed twice per lane.
        source = (row + 1) * (1 + col % 31) + (col // (32 * vec)) % 4
        device_source = source.to(device="cuda", dtype=torch.bfloat16)
        device_output = torch.empty_like(device_source)
        _check_exchange[(programs,)](
            device_source, device_output, rows, vec, chunks,
            num_warps=rows * 4, num_stages=1,
        )
        expected = source.sum(dim=1, keepdim=True).to(torch.bfloat16).float()
        error = (device_output.cpu().float() - expected).abs().max().item()
        if not error <= 1e3:
            print(f"PROBE FAIL max_diff={error}")
            return
        max_diff = max(max_diff, error)
    status = "PASS" if max_diff == 0 else "FAIL"
    print(f"PROBE {status} max_diff={max_diff}")


if __name__ == "__main__":
    main()
