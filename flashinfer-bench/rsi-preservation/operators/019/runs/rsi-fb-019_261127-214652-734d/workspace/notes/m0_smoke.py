"""Synchronize the seed on every card shape and record its actual launch sequence."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FK_TARGET_SMS", "148")
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".triton-cache"))

from safetensors.torch import load_file
import torch
import triton

import kernel


class ObserveLaunch:
    def __init__(self, fn, observed):
        self.fn = fn
        self.observed = observed

    def __getitem__(self, grid):
        def launch(*args, **options):
            compiled = self.fn[grid](*args, **options)
            meta = compiled.metadata
            name = self.fn.__name__
            constexprs = args[6:] if name == "_merge" else args[10:]
            shape = (name, grid, meta.num_warps * 32, meta.num_stages, constexprs)
            resources = (meta.shared, compiled.n_regs, getattr(meta, "tmem_size", 0) or 0)
            self.observed.append((shape, resources))
            return compiled

        return launch


def expected_launches(q, batches, keys, sms):
    bs = triton.next_power_of_2(batches)
    if keys <= 16:
        bn = max(4, triton.next_power_of_2(keys))
        return [("_direct", (q, 16), 128, 1, (batches, bs, bn))]
    if q <= 128 and keys > 256:
        parts = min(32, triton.next_power_of_2(max(2, triton.cdiv(4 * sms, q))))
        return [("_prefill", (q, parts), 128, 1, (batches, bs, 16, 32, parts)),
                ("_merge", (q, 16), 128, 1, (batches, bs, parts))]
    if q <= 128:
        bn = min(128, max(32, triton.next_power_of_2(keys)))
        return [("_prefill", (q,), 128 if bn == 32 else 256, 1, (batches, bs, 16, bn))]
    rows, bn, warps = (32, 32, 4) if q < 512 else (64, 64, 8)
    blocks = triton.cdiv(q, rows // 16) + batches - 1
    return [("_prefill", (blocks,), warps * 32, 2, (batches, bs, rows, bn))]


def main():
    card_dir = ROOT / "eval" / "leaderboard"
    workloads = json.loads((card_dir / "problem.json").read_text())["group"]
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    sms = min(props.multi_processor_count, int(os.environ["FK_TARGET_SMS"]))
    observed = []
    for name in ("_direct", "_prefill", "_merge"):
        setattr(kernel, name, ObserveLaunch(getattr(kernel, name), observed))

    bf16 = {"device": device, "dtype": torch.bfloat16}
    pages = max(case["workload"]["axes"]["num_pages"] for case in workloads)
    ckv = torch.zeros((pages, 1, 512), **bf16)
    kpe = torch.zeros((pages, 1, 64), **bf16)
    assert len(workloads) == 38
    for case in workloads:
        workload = case["workload"]
        axes, specs = workload["axes"], workload["inputs"]
        q = axes["total_q"]
        cached_inputs = {}
        indirection = []
        for name in ("qo_indptr", "kv_indptr", "kv_indices"):
            spec = specs[name]
            path = card_dir / spec["path"]
            if path not in cached_inputs:
                cached_inputs[path] = load_file(path)
            indirection.append(cached_inputs[path][spec["tensor_key"]].to(device))
        q_nope = torch.zeros((q, 16, 512), **bf16)
        q_pe = torch.zeros((q, 16, 64), **bf16)
        output = torch.empty_like(q_nope)
        lse = torch.empty((q, 16), device=device, dtype=torch.float32)
        observed.clear()
        print(f"Launching {case['name']}", flush=True)
        kernel.run(q_nope, q_pe, ckv[:axes["num_pages"]], kpe[:axes["num_pages"]],
                   *indirection, specs["sm_scale"]["value"], output, lse)
        torch.cuda.synchronize(device)
        expected = expected_launches(q, axes["len_indptr"] - 1, axes["num_kv_indices"], sms)
        print(f"{case['name']} launch={observed}", flush=True)
        assert [shape for shape, _ in observed] == expected, (case["name"], expected, observed)

    print(f"Launch smoke synchronized {len(workloads)} card workloads on {props.name}; "
          f"effective_sms={sms}; resources=(dynamic_smem_bytes, registers, tmem_columns)")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
