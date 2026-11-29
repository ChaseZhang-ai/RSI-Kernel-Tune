"""Launch the active RMSNorm entry at every card shape."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


def main():
    features = 512
    weight = torch.ones(features, dtype=torch.bfloat16, device="cuda")
    for batch_size in (7, 1, 32, 18, 539, 14521, 11949, 64):
        hidden_states = torch.ones(
            (batch_size, features), dtype=torch.bfloat16, device="cuda"
        )
        output = torch.empty_like(hidden_states)
        run(hidden_states, weight, output)
        torch.cuda.synchronize()

    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
