"""Compare RMSNorm sources in Triton's CPU interpreter with synthetic inputs."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("batch", nargs="+", type=int)
    args = parser.parse_args()
    sources = [load("seed", args.seed), load("candidate", args.candidate)]
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(200)
    results = []
    for batch in args.batch:
        x = torch.randn((batch, 7168), dtype=torch.bfloat16, generator=generator)
        weight = torch.randn((7168,), dtype=torch.bfloat16, generator=generator)
        destinations = [torch.full_like(x, float("nan")) for _ in sources]
        f32 = x.float()
        scale = torch.rsqrt(f32.square().mean(-1, keepdim=True) + 1e-6)
        ref = ((f32 * scale) * weight.float()).bfloat16().float()
        limit = 0.01 + 0.01 * ref.abs()
        fractions = []
        for source, out in zip(sources, destinations):
            source.run(x, weight, out)
            fraction = ((out.float() - ref).abs() <= limit).float().mean().item()
            if not out.isfinite().all() or fraction < 0.99:
                raise RuntimeError(f"{source.__name__} failed synthetic batch {batch}")
            fractions.append(fraction)
        results.append({
            "batch_size": batch,
            "seed_match_fraction": fractions[0],
            "candidate_match_fraction": fractions[1],
            "bitwise_equal": torch.equal(*destinations),
        })
    print(json.dumps({"verification_scope": "synthetic Triton CPU interpreter",
                      "seed": 200, "results": results}, indent=2))


if __name__ == "__main__":
    main()
