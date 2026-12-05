"""Check two small attention workloads in the Triton CPU interpreter."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import triton.language as tl
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("card", type=Path)
    args = parser.parse_args()
    if os.environ.get("TRITON_INTERPRET") != "1":
        parser.error("Set TRITON_INTERPRET=1 before running this CPU diagnostic.")

    sys.path.insert(0, str(args.card.resolve().parents[2]))
    from eval.leaderboard import load_entry, load_problem, sol_correctness, workload_views

    original_dot = InterpreterBuilder.create_dot

    def bf16_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        # Triton 3.6.0 stores BF16 as uint16 in the interpreter. Its NumPy dot
        # treats those bit patterns as integers. Decode the bits before NumPy dot.
        if a.dtype != tl.bfloat16 or b.dtype != tl.bfloat16:
            return original_dot(self, a, b, d, input_precision, max_num_imprecise_acc)
        a_fp32 = (a.data.astype(np.uint32) << 16).view(np.float32)
        b_fp32 = (b.data.astype(np.uint32) << 16).view(np.float32)
        output = np.matmul(a_fp32, b_fp32, dtype=d.data.dtype) + d.data
        return TensorHandle(output, d.dtype.scalar)

    InterpreterBuilder.create_dot = bf16_dot
    problem = load_problem(args.card)
    kernel = load_entry(args.source, "run")
    outcomes = []
    for row in workload_views(problem):
        if row["_wl_name"] not in ("wl0", "wl1"):
            continue
        verdict, _ = sol_correctness(row, kernel, True, torch.device("cpu"))
        fields = ("status", "pass", "max_abs", "matched_ratio", "error")
        outcomes.append({"workload": row["_wl_name"], "uuid": row["workload"]["uuid"],
                         **{key: verdict[key] for key in fields if key in verdict}})
    print(json.dumps(outcomes, indent=2))
    return int(len(outcomes) != 2 or not all(result["pass"] for result in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
