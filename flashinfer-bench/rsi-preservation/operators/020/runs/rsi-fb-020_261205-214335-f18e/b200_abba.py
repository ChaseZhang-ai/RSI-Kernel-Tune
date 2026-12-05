"""Run two evaluations per source under one native Forge GPU lock."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


PROBLEM = Path("eval/leaderboard/problem.json")
VARIANTS = {"seed": "kernel.py", "candidate": "candidate.py"}


def evaluate(variant):
    from leaderboard import run_leaderboard_bench

    problem = json.loads(PROBLEM.read_text(encoding="utf-8"))
    problem["kernel_file"] = VARIANTS[variant]
    # The evaluator resolves the trace blobs relative to the problem's directory.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", dir=PROBLEM.parent) as config:
        json.dump(problem, config)
        config.flush()
        return run_leaderboard_bench(["--mode", "all"], problem_path=config.name)


def main():
    if len(sys.argv) == 2:
        return evaluate(sys.argv[1])
    for index, variant in enumerate(("seed", "candidate", "candidate", "seed"), start=1):
        print(f"ABBA_BEGIN {index} {variant}", flush=True)
        subprocess.run([sys.executable, __file__, variant], check=True)
        print(f"ABBA_END {index} {variant}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
