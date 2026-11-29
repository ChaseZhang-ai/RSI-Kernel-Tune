"""Verify that the small-batch RMSNorm collective needs no shared scratch at one warp."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _FEATURES, _ROW_CONFIGS, _rmsnorm


def main():
    _, rows, seed_warps, stages = _ROW_CONFIGS[0]
    weight = torch.ones(_FEATURES, device="cuda", dtype=torch.bfloat16)
    passed = True
    for batch in (7, 1, 32, 18, 64):
        inputs = torch.ones((batch, _FEATURES), device="cuda", dtype=torch.bfloat16)
        output = torch.empty_like(inputs)
        for warps in (seed_warps, 1):
            compiled = _rmsnorm[(batch,)](
                inputs,
                weight,
                output,
                batch,
                ROWS=rows,
                FEATURES=_FEATURES,
                HAS_TAIL=False,
                num_warps=warps,
                num_stages=stages,
            )
            torch.cuda.synchronize()
            shared = compiled.metadata.shared
            registers = compiled.n_regs
            spills = compiled.n_spills
            print(
                f"batch={batch} grid={batch} warps={compiled.metadata.num_warps} "
                f"shared={shared} registers={registers} spills={spills}",
                file=sys.stderr,
            )
            # At most 64 registers per thread leaves room for 32 one-warp CTAs.
            passed &= (
                compiled.metadata.num_warps == warps
                and shared == (0 if warps == 1 else 16)
                and 0 < registers <= 64
                and spills == 0
            )

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
