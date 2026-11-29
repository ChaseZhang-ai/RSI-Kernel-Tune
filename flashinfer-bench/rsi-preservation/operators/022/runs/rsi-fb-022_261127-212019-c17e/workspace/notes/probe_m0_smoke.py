"""Verify that the seed entry launches and completes for all M0 specializations."""

import torch

from kernel import run


def main():
    features = 512
    card_batches = (7, 1, 32, 18, 539, 14521, 11949, 64)
    divisible_batches = (540, 14520)
    weight = torch.ones(features, dtype=torch.bfloat16, device="cuda")

    for batch_size in card_batches + divisible_batches:
        hidden_states = torch.zeros(
            (batch_size, features), dtype=torch.bfloat16, device="cuda"
        )
        output = torch.empty_like(hidden_states)
        try:
            run(hidden_states, weight, output)
            torch.cuda.synchronize()
        except Exception as error:
            raise RuntimeError(f"M0 smoke failed for batch size {batch_size}") from error

    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
