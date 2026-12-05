import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _OUTPUT_BLOCK, _TILE_OWNERS, _clear


def main():
    # One card token leaves a partial final clear tile. Back it with a guard.
    size = 7168
    blocks = triton.cdiv(size, _OUTPUT_BLOCK)
    metadata_size = _TILE_OWNERS.value + 33
    metadata = torch.full((metadata_size,), 17, dtype=torch.int32, device="cuda")
    accumulation = torch.full(
        (blocks * _OUTPUT_BLOCK,), 3.0, dtype=torch.float32, device="cuda"
    )
    _clear[(blocks,)](metadata, accumulation, size, _OUTPUT_BLOCK, num_warps=4)

    expected_metadata = torch.full((metadata_size,), 17, dtype=torch.int32)
    expected_metadata[:32] = 0
    expected_accumulation = torch.full((accumulation.numel(),), 3.0)
    expected_accumulation[:size] = 0
    max_diff = max(
        (metadata.cpu() - expected_metadata).abs().max().item(),
        (accumulation.cpu() - expected_accumulation).abs().max().item(),
    )
    verdict = "PASS" if max_diff == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={float(max_diff)}")


if __name__ == "__main__":
    main()
