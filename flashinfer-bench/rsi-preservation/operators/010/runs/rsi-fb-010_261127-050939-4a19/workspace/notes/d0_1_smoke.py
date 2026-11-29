"""Launch every D0.1 route and synchronize at the card dimensions."""

import json
from pathlib import Path

import torch

import kernel


def main():
    card = Path(__file__).resolve().parents[1] / "eval" / "leaderboard" / "problem.json"
    problem = json.loads(card.read_text())
    axes = problem["definition"]["axes"]
    n, k = axes["N"]["value"], axes["K"]["value"]
    rows = [item["workload"]["axes"]["M"] for item in problem["group"]]
    options = {"device": "cuda", "dtype": torch.float16}
    b = torch.zeros((n, k), **options)

    def launch(a, c, route):
        print(f"smoke M={a.shape[0]} route={route}", flush=True)
        kernel.run(a, b, c)
        torch.cuda.synchronize()

    # Start with the regular and swapped epilogues before checking the full group.
    for m in dict.fromkeys([256, 7, *rows, 0]):
        launch(torch.zeros((m, k), **options), torch.empty((m, n), **options), "aligned")

    m = 7
    a = torch.zeros((m, k * 2), **options)[:, ::2]
    c = torch.empty((m, n * 2), **options)[:, ::2]
    assert not a.is_contiguous() and not c.is_contiguous()
    launch(a, c, "strided")

    a = torch.zeros((m * k + 1,), **options)[1:].view(m, k)
    c = torch.empty((m * n + 1,), **options)[1:].view(m, n)
    assert all(t.is_contiguous() and t.data_ptr() % 16 for t in (a, c))
    launch(a, c, "shifted")

    device = torch.cuda.current_device()
    for entry in (kernel._matmul, kernel._gemv, kernel._strided_gemm):
        for compiled in entry.device_caches[device][0].values():
            metadata = compiled.metadata
            print(
                f"compiled {compiled.name} shared={metadata.shared} "
                f"tmem_cols={metadata.tmem_size} registers={compiled.n_regs} "
                f"spills={compiled.n_spills}",
                flush=True,
            )

    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
