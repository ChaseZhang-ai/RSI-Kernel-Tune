import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _route_selected_values(A, Selectors, C, M, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr):
    col = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, K)
    selector = tl.load(Selectors + col * K + k)
    values = tl.load(A + rows[:, None] * K + k[None, :], rows[:, None] < M, other=0)
    gathered = tl.sum(values.to(tl.float32) * selector[None, :].to(tl.float32), axis=1)
    tl.store(C + rows * N + col, gathered.to(tl.float16), rows < M)


def main():
    n, k = 128, 2048
    columns = np.arange(n)
    selected = (columns * 257 + 255) % k
    selectors = np.zeros((n, k), dtype=np.float16)
    selectors[columns, selected] = 1
    selectors_gpu = torch.from_numpy(selectors).cuda()

    max_diff = 0.0
    for m, rows in ((1, 2), (2, 1), (5, 2)):
        allocation = (np.arange((m + 1) * k).reshape(m + 1, k) % 1021).astype(np.float16)
        activations = torch.from_numpy(allocation).cuda()
        output = torch.full((m + 1, n), -1, device="cuda", dtype=torch.float16)
        _route_selected_values[(n, triton.cdiv(m, rows))](
            activations, selectors_gpu, output, m, N=n, K=k, ROWS=rows,
            num_warps=8, num_stages=1,
        )
        expected = np.full((m + 1, n), -1, dtype=np.float32)
        expected[:m] = allocation[:m, selected]
        error = np.max(np.abs(output.cpu().numpy().astype(np.float32) - expected))
        max_diff = float(np.maximum(max_diff, error))

    verdict = "PASS" if max_diff == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")


if __name__ == "__main__":
    main()
