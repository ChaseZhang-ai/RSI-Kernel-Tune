"""Check V1/V2 row ownership using a one-hot selector and poisoned guards."""

import re

import triton
import triton.language as tl


@triton.jit
def _vector_rows(A, C, weights, row_start, col, ROWS: tl.constexpr,
                 VALID_ROWS: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    row = tl.arange(0, ROWS)
    k = tl.arange(0, K)
    a_ptrs = A + (row_start + row[:, None]) * K + k[None, :]
    c_ptrs = C + (row_start + row) * N + col
    if VALID_ROWS == ROWS:
        a = tl.load(a_ptrs)
    else:
        a = tl.load(a_ptrs, row[:, None] < VALID_ROWS, other=0)
    result = tl.sum(a.to(tl.float32) * weights[None, :], axis=1)
    if VALID_ROWS == ROWS:
        tl.store(c_ptrs, result.to(tl.float16))
    else:
        tl.store(c_ptrs, result.to(tl.float16), row < VALID_ROWS)


@triton.jit(do_not_specialize=["m"])
def _vector_gemv(A, B, C, m, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
                 TAIL_ROWS: tl.constexpr):
    col = tl.program_id(0)
    tile = tl.program_id(1)
    k = tl.arange(0, K)
    weights = tl.load(B + col * K + k).to(tl.float32)
    if TAIL_ROWS == 0:
        _vector_rows(A, C, weights, tile * ROWS, col, ROWS, ROWS, N, K)
    else:
        if tile == m // ROWS:
            _vector_rows(A, C, weights, tile * ROWS, col, ROWS, TAIL_ROWS, N, K)
        else:
            _vector_rows(A, C, weights, tile * ROWS, col, ROWS, ROWS, N, K)


def _operand_counts(ttir, op):
    # Custom TTIR syntax lists the memory operands before the type or attributes.
    return {
        len(operands.split(","))
        for operands in re.findall(r"\btt\." + op + r" ([^:{\n]+)", ttir)
    }


def main():
    import torch

    n, k = 128, 2048
    columns = torch.arange(n)
    selected = (columns * 17 + 3) % k
    b = torch.zeros((n, k), dtype=torch.float16)
    b[columns, selected] = 1
    b = b.cuda()

    max_diff = 0.0
    for m, rows in ((1, 1), (5, 2), (6, 2)):
        a = ((torch.arange(m)[:, None] * 313 + torch.arange(k)[None, :]) % 1021)
        a = a.to(torch.float16)
        # Backing rows are accessible even for the test case with a partial CTA.
        a_storage = torch.full((m + 2, k), float("nan"), device="cuda", dtype=torch.float16)
        a_storage[1 : m + 1].copy_(a)
        c_storage = torch.full((m + 2, n), -1, device="cuda", dtype=torch.float16)
        expected = torch.full((m + 2, n), -1, dtype=torch.float16)
        expected[1 : m + 1] = a[:, selected]

        tail = m % rows
        compiled = _vector_gemv[(n, triton.cdiv(m, rows))](
            a_storage[1 : m + 1], b, c_storage[1 : m + 1],
            m, n, k, rows, tail, num_warps=4, num_stages=1,
        )
        torch.cuda.synchronize()
        error = (c_storage.cpu().float() - expected.float()).abs()
        max_diff = max(max_diff, error.nan_to_num(nan=1021, posinf=1021).max().item())

        ttir = compiled.asm["ttir"]
        loads = _operand_counts(ttir, "load")
        stores = _operand_counts(ttir, "store")
        if loads != ({1, 3} if tail else {1}) or stores != ({2, 3} if tail else {2}):
            raise RuntimeError(f"Unexpected TTIR operands for M={m}: {loads=}, {stores=}")

    verdict = "PASS" if max_diff == 0.0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")


if __name__ == "__main__":
    main()
