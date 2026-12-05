"""Compile and launch the wide wl7 specialization with the evaluation stack."""

from importlib import metadata
import math
from pathlib import Path
import sys

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _tiled_attention


def main():
    try:
        distribution = f"fbtriton {metadata.version('fbtriton')}"
    except metadata.PackageNotFoundError:
        distribution = f"triton {triton.__version__}"
    print(f"FACT compiler={distribution} device={torch.cuda.get_device_name()}", flush=True)

    total_q, total_k, num_pages = 1187, 1205, 989669
    batch, heads, feature_dim, position_dim = 3, 16, 512, 64
    block_rows, block_keys, warps, stages = 64, 64, 8, 2
    grid = (triton.cdiv(total_q, block_rows // heads) + batch - 1,)

    query = torch.zeros((total_q, heads, feature_dim), device="cuda", dtype=torch.bfloat16)
    query_pos = torch.zeros((total_q, heads, position_dim), device="cuda", dtype=torch.bfloat16)
    values = torch.empty((num_pages, 1, feature_dim), device="cuda", dtype=torch.bfloat16)
    position_keys = torch.empty((num_pages, 1, position_dim), device="cuda", dtype=torch.bfloat16)
    values[:total_k].fill_(1)
    position_keys[:total_k].fill_(1)
    query_offsets = torch.tensor([0, 401, 790, total_q], device="cuda", dtype=torch.int32)
    key_offsets = torch.tensor([0, 409, 793, total_k], device="cuda", dtype=torch.int32)
    pages = torch.arange(total_k, device="cuda", dtype=torch.int32)
    output = torch.empty_like(query)
    lse = torch.empty((total_q, heads), device="cuda", dtype=torch.float32)

    print(f"FACT grid={grid} block={32 * warps} tile=({block_rows},{block_keys}) stages={stages}",
          flush=True)
    compiled = _tiled_attention[grid](
        query, query_pos, values, position_keys, query_offsets, key_offsets, pages,
        output, lse, math.log2(math.e) / math.sqrt(feature_dim + position_dim),
        batch, triton.next_power_of_2(batch), block_rows, block_keys, 1,
        num_warps=warps, num_stages=stages,
    )
    torch.cuda.synchronize()
    print(f"FACT registers={compiled.n_regs} shared={compiled.metadata.shared} "
          f"spills={compiled.n_spills}", flush=True)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
