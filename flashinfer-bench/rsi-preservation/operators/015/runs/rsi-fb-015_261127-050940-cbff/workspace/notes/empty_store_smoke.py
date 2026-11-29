import json
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import run


def smoke(workload, card_dir):
    axes = workload["axes"]
    specs = workload["inputs"]
    indptr_blob = load_file(card_dir / specs["qo_indptr"]["path"])
    qo = indptr_blob[specs["qo_indptr"]["tensor_key"]].cuda()
    ko = indptr_blob[specs["kv_indptr"]["tensor_key"]].cuda()
    pages = indptr_blob[specs["kv_indices"]["tensor_key"]].cuda()

    q = torch.zeros((axes["total_q"], 32, 128), device="cuda", dtype=torch.bfloat16)
    kv_shape = (axes["num_pages"], 1, 8, 128)
    k = torch.empty(kv_shape, device=q.device, dtype=q.dtype)
    v = torch.empty_like(k)
    physical_rows = pages.to(torch.int64).unique()
    k.index_fill_(0, physical_rows, 0)
    v.index_fill_(0, physical_rows, 0)
    output = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
    run(q, k, v, qo, ko, pages, specs["sm_scale"]["value"], output, lse)
    torch.cuda.synchronize()


def main():
    card_dir = ROOT / "eval" / "leaderboard"
    workloads = json.loads((card_dir / "problem.json").read_text())["group"]
    for index in (0, 1, 8, 37):
        smoke(workloads[index]["workload"], card_dir)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
