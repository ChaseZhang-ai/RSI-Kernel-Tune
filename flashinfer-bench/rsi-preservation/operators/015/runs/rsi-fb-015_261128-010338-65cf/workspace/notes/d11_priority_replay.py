import math
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import gen_inputs, load_problem, workload_views


PRIORITY = {
    "25f2945c-c282-47a9-ac12-bbc702a218f4": [("_direct_rows", (8,), 4, 18432)],
    "e24ab7f4-cee5-41a6-a346-0d3cf8389de1": [("_fused", (138,), 4, None)],
    "3b672ff1-11ba-4d30-bd7e-303472aecf0b": [("_fused", (2644,), 4, 32768)],
}


class LaunchRecorder:
    def __init__(self, jit, launches):
        self.jit = jit
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.jit[grid](*args, **kwargs)
            self.launches.append((self.jit.__name__, grid, compiled.metadata.num_warps,
                                  compiled.metadata.shared))

        return launch


def shift(tensor, offset_bytes):
    offset = offset_bytes // tensor.element_size()
    storage = torch.empty(tensor.numel() + offset, device=tensor.device, dtype=tensor.dtype)
    shifted = storage.narrow(0, offset, tensor.numel()).view_as(tensor)
    return shifted.copy_(tensor)


def expected(q, k, v, qo, ko, pages, scale):
    start, end = qo.tolist()
    first, last = ko.tolist()
    assert start == first == 0 and end == q.shape[0] and last == pages.numel()
    active = min(end, last)
    page_ids = pages.to(torch.int64)
    keys = k[page_ids, 0].float().repeat_interleave(4, dim=1)
    values = v[page_ids, 0].float().repeat_interleave(4, dim=1)
    scores = torch.einsum("qhd,khd->qhk", q[-active:].float(), keys) * scale
    row = torch.arange(end - active, end, device=q.device)
    key = torch.arange(last, device=q.device)
    scores.masked_fill_(key[None, None, :] > (row + last - end)[:, None, None], -math.inf)
    return (torch.einsum("qhk,khd->qhd", scores.softmax(-1), values).to(q.dtype),
            scores.logsumexp(-1) / math.log(2), active)


def main():
    torch.manual_seed(200)
    launches = []
    for name in ("_direct_rows", "_fused", "_long", "_join"):
        setattr(kernel, name, LaunchRecorder(getattr(kernel, name), launches))

    passed = True
    max_diff = 0.0
    seen = set()
    card = load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    for view in workload_views(card):
        workload_id = view["workload"]["uuid"]
        if workload_id not in PRIORITY:
            continue
        seen.add(workload_id)
        inputs = gen_inputs(view, "cuda")
        ref_out, ref_lse, active = expected(*inputs)
        for offset in (256, 768):
            shifted = [shift(value, offset) if torch.is_tensor(value) else value for value in inputs]
            out = shift(torch.full_like(inputs[0], 7), offset)
            lse = shift(torch.full(inputs[0].shape[:2], 7., device="cuda"), offset)
            launches.clear()
            kernel.run(*shifted, out, lse)
            torch.cuda.synchronize()
            expected_launches = PRIORITY[workload_id]
            assert len(launches) == len(expected_launches), launches
            for (name, grid, warps, shared), route in zip(launches, expected_launches):
                assert (name, grid, warps) == route[:3], (workload_id, launches)
                assert route[3] is None or shared == route[3], (workload_id, launches)
            for got, want in ((out[-active:].float(), ref_out.float()), (lse[-active:], ref_lse)):
                diff = (got - want).abs().max().item()
                max_diff = max(max_diff, diff) if math.isfinite(diff) else math.inf
                passed &= torch.isclose(got, want, atol=0.01, rtol=0.01).all().item()
            if out.shape[0] > active:
                diff = out[:-active].float().abs().max().item()
                max_diff = max(max_diff, diff) if math.isfinite(diff) else math.inf
                passed &= diff == 0
                if not torch.isneginf(lse[:-active]).all().item():
                    passed = False
                    max_diff = math.inf

    assert seen == PRIORITY.keys(), seen
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={max_diff}")


if __name__ == "__main__":
    main()
