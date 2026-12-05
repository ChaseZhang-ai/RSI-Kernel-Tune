"""Verify packed BF16 row addressing and tail coverage with a copy."""
import re

import torch
import triton
import triton.language as tl


TIERS = ((4, 2, 16), (8, 4, 16), (32, 2, 8), (16, 4, 8))


@triton.jit(do_not_specialize=["batch"])
def copy_rows(src, dst, batch, ROWS: tl.constexpr, PACK: tl.constexpr, FULL: tl.constexpr):
    PAD_ROWS: tl.constexpr = ROWS * 2 if PACK == 16 else ROWS
    local_row = tl.arange(0, PAD_ROWS)
    row = tl.program_id(0) * ROWS + local_row % ROWS
    group = tl.arange(0, 128 // PACK)
    element = tl.arange(0, 8)
    channel = group[:, None, None] * PACK + element[None, None, :]
    offset = row[None, :, None] * 128 + channel

    if FULL:
        load_mask = None
    else:
        load_mask = row[None, :, None] < batch

    # The extra warp slots in the shallow tiles have replicated addresses.
    if PACK == 16:
        store_mask = local_row[None, :, None] < ROWS
        if not FULL:
            store_mask = store_mask & load_mask
    else:
        store_mask = load_mask

    other = None if FULL else 0
    value = tl.load(src + offset, load_mask, other)
    tl.store(dst + offset, value, store_mask)
    if PACK == 16:
        value_hi = tl.load(src + offset + 8, load_mask, other)
        tl.store(dst + offset + 8, value_hi, store_mask)


def has_packed_layout(compiled, warps, pack):
    lanes = 128 // pack
    expected = (
        f"sizePerThread=[1,1,8],threadsPerWarp=[{lanes},{32 // lanes},1],"
        f"warpsPerCTA=[1,{warps},1],order=[2,0,1]"
    )
    ir = compiled.asm["ttgir"]
    layouts = re.findall(r"^(#[\w]+) = #ttg\.blocked<\{(.*?)\}>", ir, re.MULTILINE)
    packed = {name for name, layout in layouts if "".join(layout.split()) == expected}
    accesses = [line for line in ir.splitlines() if "tt.load " in line or "tt.store " in line]
    return (
        compiled.metadata.shared == 0
        and bool(accesses)
        and all(any(f", {name}>" in line for name in packed) for line in accesses)
    )


def main():
    max_diff = 0.0
    layout_ok = True
    for rows, warps, pack in TIERS:
        for batch in (2 * rows, 3 * rows - 1):
            full = batch % rows == 0
            pattern = torch.arange(batch * 128, dtype=torch.int32)
            values = ((pattern + pattern // 128 * 11) % 251).reshape(batch, 128)
            src = values.to(device="cuda", dtype=torch.bfloat16)
            dst = torch.full((batch + rows, 128), -1, device=src.device, dtype=src.dtype)
            compiled = copy_rows[(triton.cdiv(batch, rows),)](
                src, dst, batch, ROWS=rows, PACK=pack, FULL=full, num_warps=warps
            )
            expected = torch.full_like(dst, -1, device="cpu")
            expected[:batch] = values
            diff = (dst.cpu().float() - expected.float()).abs()
            if not torch.isfinite(diff).all():
                max_diff = float("inf")
            else:
                max_diff = max(max_diff, diff.max().item())
            layout_ok = has_packed_layout(compiled, warps, pack) and layout_ok
    print(f"PROBE {'PASS' if max_diff == 0 else 'FAIL'} max_diff={max_diff}")
    print(f"PROBE {'PASS' if layout_ok else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
