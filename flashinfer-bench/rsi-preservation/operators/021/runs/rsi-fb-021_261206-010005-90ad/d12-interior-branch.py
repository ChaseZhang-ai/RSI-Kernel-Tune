"""Check that the interior branch preserves wide accesses and tail bounds."""

import re

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_tile(X, Y, row, batch, FULL: tl.constexpr):
    col = tl.arange(0, 64)
    col = col // 8 * 16 + col % 8
    offset = row[:, None] * 128 + col[None, :]
    for half in tl.static_range(2):
        if FULL:
            value = tl.load(X + offset + half * 8)
            tl.store(Y + offset + half * 8, value)
        else:
            valid = row[:, None] < batch
            value = tl.load(X + offset + half * 8, valid, 0)
            tl.store(Y + offset + half * 8, value, valid)


@triton.jit(do_not_specialize=["batch"])
def _copy(X, Y, batch, ROWS: tl.constexpr, FULL: tl.constexpr, BRANCH: tl.constexpr):
    tile = tl.program_id(0)
    row = tile * ROWS + tl.arange(0, ROWS)
    if FULL:
        _copy_tile(X, Y, row, batch, True)
    elif BRANCH:
        if tile < batch // ROWS:
            _copy_tile(X, Y, row, batch, True)
        else:
            _copy_tile(X, Y, row, batch, False)
    else:
        _copy_tile(X, Y, row, batch, False)


def check(batch, rows, warps, branch):
    count = batch * 128
    guard = 8
    sentinel = -123
    device = "cuda"
    dtype = torch.bfloat16
    expected = (torch.arange(count, device=device, dtype=torch.int32) % 251).to(dtype)
    source = torch.empty(count + guard, device=device, dtype=dtype)[guard:]
    source.copy_(expected)
    end = guard + count
    destination = torch.full((end + rows * 128,), sentinel, device=device, dtype=dtype)
    full = batch % rows == 0
    compiled = _copy[(triton.cdiv(batch, rows),)](
        source, destination[guard:end], batch, rows, full, branch, num_warps=warps,
    )
    torch.cuda.synchronize()

    ptx = compiled.asm["ptx"]
    access = re.findall(r"^\s*(@!?%p\d+\s+)?((?:ld|st)\.global[.\w]+)\s", ptx, re.M)
    unpredicated = sorted({op for pred, op in access if not pred})
    predicated = sorted({op for pred, op in access if pred})
    wide = {"ld.global.v4.b32", "st.global.v4.b32"}
    paths_ok = (
        wide.issubset(unpredicated) == (full or branch)
        and wide.issubset(predicated) == (not full)
        and bool(re.search(r"@!?%p\d+\s+bra(?:\.uni)?\s", ptx)) == (branch and not full)
    )
    resources_ok = compiled.metadata.shared == 0 and compiled.n_spills == 0
    print(
        f"batch={batch} vector=16 full={full} branch={branch} "
        f"unpredicated={unpredicated} predicated={predicated} "
        f"shared={compiled.metadata.shared} registers={compiled.n_regs} spills={compiled.n_spills}"
    )
    error = (destination[guard:end].float() - expected.float()).abs().amax().item()
    guards = torch.cat((destination[:guard], destination[end:]))
    guard_error = (guards.float() - sentinel).abs().amax().item()
    return max(error, guard_error), paths_ok and resources_ok


def main():
    max_diff = 0.0
    mechanism_ok = True
    cases = [(batch, 32, 2, branch) for batch in (65016, 49532) for branch in (False, True)]
    cases.append((520128, 16, 4, True))
    for case in cases:
        error, ok = check(*case)
        max_diff = max(max_diff, error)
        mechanism_ok &= ok
    print(f"PROBE {'PASS' if max_diff == 0 else 'FAIL'} max_diff={max_diff}")
    print(f"PROBE {'PASS' if mechanism_ok else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
