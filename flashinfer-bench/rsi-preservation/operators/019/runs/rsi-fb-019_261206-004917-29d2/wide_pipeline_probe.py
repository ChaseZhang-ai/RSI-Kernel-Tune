"""Smoke the guarded wide pipeline and report its compiler-managed storage."""

from pathlib import Path
import sys

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _HEADS, _LAUNCH, _POSITION_DIM, _VALUE_DIM, _tiled_attention


def main():
    # Match the wl7 extents. The first request takes one trip, while the
    # other two contain multiple trips, a causal diagonal, and tail tiles.
    queries, pages, entries = 1187, 989669, 1205
    qo = torch.tensor([0, 4, 73, queries], dtype=torch.int32, device="cuda")
    ko = torch.tensor([0, 4, 79, entries], dtype=torch.int32, device="cuda")
    indices = torch.arange(entries, dtype=torch.int32, device="cuda")
    heads, dc, dp = _HEADS.value, _VALUE_DIM.value, _POSITION_DIM.value
    bf16 = dict(dtype=torch.bfloat16, device="cuda")
    q = torch.ones((queries, heads, dc), **bf16)
    qp = torch.ones((queries, heads, dp), **bf16)
    ckv = torch.empty((pages, 1, dc), **bf16)
    kpe = torch.empty((pages, 1, dp), **bf16)
    ckv[:entries].fill_(0.25)
    kpe[:entries].fill_(0.5)
    out = torch.empty_like(q)
    lse = torch.empty((queries, heads), dtype=torch.float32, device="cuda")

    requests = qo.numel() - 1
    rows, keys, warps, stages = _LAUNCH["wide", 0]
    blocks = triton.cdiv(queries, rows // heads) + requests - 1
    compiled = _tiled_attention[(blocks,)](
        q, qp, ckv, kpe, qo, ko, indices, out, lse, 0.04, requests,
        triton.next_power_of_2(requests), rows, keys, 1,
        num_warps=warps, num_stages=stages,
    )
    torch.cuda.synchronize()

    print(
        f"wide grid={blocks} rows={rows} keys={keys} warps={warps} stages={stages} "
        f"shared={compiled.metadata.shared} regs={getattr(compiled, 'n_regs', None)} "
        f"spills={getattr(compiled, 'n_spills', None)}",
        file=sys.stderr,
    )
    for line in compiled.asm["ttir"].splitlines():
        if "tt.dot " in line:
            print(line, file=sys.stderr)
    pipeline_ops = ("ttg.local_alloc", "ttng.tmem_alloc", "tc_gen5_mma",
                    "ttng.wait_barrier", "ttg.async_wait")
    for line in compiled.asm["ttgir"].splitlines():
        if any(op in line for op in pipeline_ops):
            print(line, file=sys.stderr)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
