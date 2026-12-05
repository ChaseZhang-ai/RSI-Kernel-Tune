"""Check the column grouping and global access widths for D1.1."""

import re

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["batch"])
def _copy(X, Y, batch, ROWS: tl.constexpr, SPLIT: tl.constexpr, FULL: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 128 // SPLIT)
    if SPLIT == 2:
        col = col // 8 * 16 + col % 8

    for half in tl.static_range(SPLIT):
        offset = row[:, None] * 128 + col[None, :] + half * 8
        if FULL:
            values = tl.load(X + offset)
            tl.store(Y + offset, values)
        else:
            valid = row[:, None] < batch
            values = tl.load(X + offset, valid, 0)
            tl.store(Y + offset, values, valid)


def check(batch, rows, warps, split, x_start, y_start):
    count = batch * 128
    expected = (torch.arange(count, device="cuda", dtype=torch.int32) % 251).to(torch.bfloat16)
    source = torch.empty(x_start + count, device="cuda", dtype=torch.bfloat16)
    x = source[x_start:]
    x.copy_(expected)
    sentinel = -127
    stop = y_start + count
    destination = torch.full((stop + rows * 128,), sentinel, device="cuda", dtype=x.dtype)
    full = batch % rows == 0
    compiled = _copy[(triton.cdiv(batch, rows),)](
        x, destination[y_start:stop], batch, rows, split, full, num_warps=warps,
    )
    torch.cuda.synchronize()

    ptx = compiled.asm["ptx"]
    loads = sorted(set(re.findall(r"ld\.global[.\w]+", ptx)))
    stores = sorted(set(re.findall(r"st\.global[.\w]+", ptx)))
    layouts = [line for line in compiled.asm["ttgir"].splitlines() if "#ttg.blocked<" in line]
    aligned = x_start % 8 == 0 and y_start % 8 == 0
    lanes_per_row = 16 // split
    layout = (
        f"sizePerThread = [1, 8], threadsPerWarp = [{32 // lanes_per_row}, {lanes_per_row}], "
        f"warpsPerCTA = [{warps}, 1], order = [1, 0]"
    )
    wide = "ld.global.v4.b32" in loads and "st.global.v4.b32" in stores
    layout_ok = not aligned or (wide and any(layout in line for line in layouts))
    resources_ok = compiled.metadata.shared == 0 and compiled.n_spills == 0
    error = (destination[y_start:stop].float() - expected.float()).abs().amax().item()
    guards = torch.cat((destination[:y_start], destination[stop:]))
    guard_error = (guards.float() - sentinel).abs().amax().item()
    print(
        f"batch={batch} vector={8 * split} full={full} aligned={aligned} "
        f"X={','.join(loads)} Y={','.join(stores)} "
        f"shared={compiled.metadata.shared} registers={compiled.n_regs} spills={compiled.n_spills} "
        f"layouts={layouts}"
    )
    return max(error, guard_error), layout_ok and resources_ok


def main():
    max_diff = 0.0
    mechanism_ok = True
    aligned = ((520128, 16, 4), (65016, 32, 2), (49532, 32, 2))
    cases = [(batch, rows, warps, split, 0, 8) for batch, rows, warps in aligned for split in (1, 2)]
    cases.extend(((131088, 16, 4, 2, 1, 3), (4129, 32, 2, 2, 1, 3)))
    for case in cases:
        error, ok = check(*case)
        max_diff = max(max_diff, error)
        mechanism_ok &= ok
    print(f"PROBE {'PASS' if max_diff == 0.0 else 'FAIL'} max_diff={max_diff}")
    print(f"PROBE {'PASS' if mechanism_ok else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
