"""Smoke-check the seed's fused destination-passing entry on the frozen card."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import leaderboard
from kernel import run


def main():
    device = torch.device("cuda")
    problem = leaderboard.load_problem()
    cases = leaderboard.workload_views(problem)
    anchors = {"wl1": 0, "wl16": 1}
    cases.sort(key=lambda case: anchors.get(case["_wl_name"], len(anchors)))
    torch.manual_seed(leaderboard.SOL_SEED)

    passed = True
    for case in cases:
        inputs = leaderboard.gen_inputs(case, device)
        output, lse = leaderboard.allocate_outputs(case, device)
        output.fill_(float("nan"))
        lse.fill_(float("nan"))
        torch.cuda.synchronize()

        activities = leaderboard._profile(
            lambda: run(*inputs, output, lse), include_memory=True
        )
        output_covered = not output.isnan().any().item()
        lse_covered = not lse.isnan().any().item()
        names = [name for name, _, _ in activities]
        fused = len(names) == 1 and not names[0].startswith(("Memcpy", "Memset"))
        passed &= fused and output_covered and lse_covered
        print(
            f"SMOKE {case['_wl_name']} synchronized=yes activities={names} "
            f"output_covered={output_covered} lse_covered={lse_covered}",
            flush=True,
        )

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
