"""Smoke the frozen card and check the seeded launch and gather contracts."""

from pathlib import Path
import random
import sys

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import leaderboard
import kernel


def card_call(view):
    inputs = leaderboard.gen_inputs(view, "cuda")
    outputs = leaderboard.allocate_outputs(view, "cuda")
    kernel.run(*inputs, *outputs)
    torch.cuda.synchronize()


def check_launches(views):
    examples = {
        "wl0": ["_one_query"],
        "wl27": ["_sparse"],
        "wl11": ["_gather", "_dense"],
    }
    launches = []

    def record(metadata):
        launches.append(metadata.get()["name"])

    hook = triton.knobs.runtime.launch_exit_hook
    hook.add(record)
    try:
        ok = True
        for name, expected in examples.items():
            launches.clear()
            card_call(views[name])
            if launches != expected:
                print(f"{name}: expected {expected}, captured {launches}", file=sys.stderr)
                ok = False
        return ok
    finally:
        hook.remove(record)


def check_gather(view):
    _, k, v, _, _, indices, _ = leaderboard.gen_inputs(view, "cuda")
    keys = indices.numel()
    packed_k = k.new_empty((k.shape[2], keys, k.shape[3]))
    packed_v = torch.empty_like(packed_k)
    kernel._gather[(triton.cdiv(keys, 16), k.shape[2])](
        k, v, indices, packed_k, packed_v, keys, 16, num_warps=4,
    )
    page_ids = indices.to(torch.int64)
    expected_k = k[page_ids, 0].transpose(0, 1)
    expected_v = v[page_ids, 0].transpose(0, 1)
    return max(
        (packed_k.float() - expected_k.float()).abs().max().item(),
        (packed_v.float() - expected_v.float()).abs().max().item(),
    )


def check_value_dependency(view):
    q, k, v, qo, ko, indices, scale = leaderboard.gen_inputs(view, "cuda")
    q_offsets = qo.tolist()
    k_offsets = ko.tolist()
    req = min(
        (
            r for r in range(len(q_offsets) - 1)
            if q_offsets[r + 1] > q_offsets[r] and k_offsets[r + 1] > k_offsets[r]
        ),
        key=lambda r: k_offsets[r + 1] - k_offsets[r],
    )
    row = q_offsets[req + 1] - 1
    page = indices[k_offsets[req + 1] - 1].item()
    modified_v = v.clone()
    modified_v[page].add_(16)

    output, lse = leaderboard.allocate_outputs(view, "cuda")
    changed_output, changed_lse = leaderboard.allocate_outputs(view, "cuda")
    kernel.run(q, k, v, qo, ko, indices, scale, output, lse)
    kernel.run(q, k, modified_v, qo, ko, indices, scale, changed_output, changed_lse)
    torch.cuda.synchronize()

    original_row, changed_row = output[row], changed_output[row]
    changed = torch.isfinite(original_row) & torch.isfinite(changed_row)
    changed = (changed & (original_row != changed_row)).any().item()
    finite_lse = torch.isfinite(lse)
    same_lse = torch.equal(finite_lse, torch.isfinite(changed_lse))
    same_lse = same_lse and torch.equal(lse[finite_lse], changed_lse[finite_lse])
    if not changed or not same_lse:
        print(f"finite output changed={changed}, finite LSE equal={same_lse}", file=sys.stderr)
    return changed and same_lse


def report(ok, max_diff="n/a"):
    print(f"PROBE {'PASS' if ok else 'FAIL'} max_diff={max_diff}")


def main():
    random.seed(leaderboard.SOL_SEED)
    torch.manual_seed(leaderboard.SOL_SEED)
    problem = leaderboard.load_problem()
    views = {view["_wl_name"]: view for view in leaderboard.workload_views(problem)}
    for name, view in views.items():
        try:
            card_call(view)
        except Exception:
            print(f"Smoke failed on {name}", file=sys.stderr)
            raise

    launch_order_ok = check_launches(views)
    gather_diff = check_gather(views["wl11"])
    value_dependency_ok = check_value_dependency(views["wl11"])
    report(True)
    report(launch_order_ok)
    report(gather_diff == 0.0, gather_diff)
    report(value_dependency_ok)


if __name__ == "__main__":
    main()
