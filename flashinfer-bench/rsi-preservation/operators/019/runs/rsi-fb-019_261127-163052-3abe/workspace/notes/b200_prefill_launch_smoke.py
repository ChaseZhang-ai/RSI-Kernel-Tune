"""Launch the current submission at the official workload dimensions."""

import itertools
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def lengths(total, segments):
    width, tail = divmod(total, segments)
    return [width + (i < tail) for i in range(segments)]


def launch(run, torch, axes, ckv, kpe):
    queries = axes["total_q"]
    sequences = axes["len_indptr"] - 1
    keys = axes["num_kv_indices"]
    q_lengths = lengths(queries, sequences)
    prefixes = lengths(keys - queries, sequences)
    # Exercise ragged tile boundaries and a split with unequal prefix lengths.
    if queries > sequences and sequences > 1 and q_lengths[0] > 1:
        q_lengths[0] -= 1
        q_lengths[-1] += 1
    if prefixes[0] > 1 and sequences > 1:
        prefixes[-1] += prefixes[0] // 2
        prefixes[0] -= prefixes[0] // 2
    k_lengths = [q + prefix for q, prefix in zip(q_lengths, prefixes)]

    qo = torch.tensor(list(itertools.accumulate(q_lengths, initial=0)),
                      dtype=torch.int32, device="cuda")
    ko = torch.tensor(list(itertools.accumulate(k_lengths, initial=0)),
                      dtype=torch.int32, device="cuda")
    pages = (torch.arange(keys, dtype=torch.int32, device="cuda") * 8191 + 1) % ckv.size(0)
    q = torch.zeros((queries, 16, 512), dtype=torch.bfloat16, device="cuda")
    r = torch.zeros((queries, 16, 64), dtype=torch.bfloat16, device="cuda")
    output = torch.empty_like(q)
    lse = torch.empty((queries, 16), dtype=torch.float32, device="cuda")
    run(q, r, ckv, kpe, qo, ko, pages, 0.06, output, lse)
    torch.cuda.synchronize()


def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    os.environ["TRITON_CACHE_DIR"] = str(ROOT / "notes" / ".prefill-smoke-cache")

    import torch
    from kernel import run

    report = json.loads((ROOT / "prior" / "baseline-b200.json").read_text())
    workloads = [item["workload_axes"] for item in report["standalone_workloads"]]
    assert len(workloads) == 38
    num_pages = workloads[0]["num_pages"]
    assert all(axes["num_pages"] == num_pages for axes in workloads)
    ckv = torch.zeros((num_pages, 1, 512), dtype=torch.bfloat16, device="cuda")
    kpe = torch.zeros((num_pages, 1, 64), dtype=torch.bfloat16, device="cuda")
    for axes in workloads:
        try:
            launch(run, torch, axes, ckv, kpe)
        except Exception as error:
            raise RuntimeError(f"Smoke failed at workload shape {axes}") from error
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
