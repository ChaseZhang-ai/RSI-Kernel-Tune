"""Launch the official B200 seed through its DPS wrapper on every card workload."""

import hashlib
import os
from pathlib import Path

import torch

import kernel
from leaderboard import _apply_b200_memory_cap, allocate_outputs, gen_inputs, load_problem, workload_views


SEED_SHA256 = "c18c0fe162bb24f1da478c2b351a623b9fe3983f6514824e119b34804eeed0c0"
RUNTIME_ERRORS_107436 = {
    "wl0": "55b51e96-eecc-4dc9-814a-0f1301b2951e",
    "wl17": "cb60b649-f5da-49a7-b21e-0b9022bf9ff1",
    "wl21": "4eeb9b51-ce9b-40a3-9f8f-2604fed79629",
    "wl23": "9722a8a5-542e-4b96-b962-7ae93eb259ac",
}


def expected_launches(axes):
    q = axes["total_q"]
    k = axes["num_kv_indices"]
    batch = axes["len_indptr"] - 1
    if k <= 16:
        return [("_direct", (q, 16), 1, max(4, 1 << (k - 1).bit_length()), 1, 4, 1)]
    if q <= 128 and k > 256:
        return [("_prefill", (q, 32), 16, 32, 32, 4, 1),
                ("_merge", (q, 16), 1, 0, 32, 4, 1)]
    if q <= 128:
        width = min(128, max(32, 1 << (k - 1).bit_length()))
        return [("_prefill", (q,), 16, width, 1, 4 if width == 32 else 8, 1)]
    if q < 512:
        return [("_prefill", ((q + 1) // 2 + batch - 1,), 32, 32, 1, 4, 2)]
    return [("_prefill", ((q + 3) // 4 + batch - 1,), 64, 64, 1, 8, 2)]


class ObserveLaunch:
    def __init__(self, jit, launches):
        self.jit = jit
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            bound = self.jit.signature.bind_partial(*args)
            bound.apply_defaults()
            spec = bound.arguments
            compiled = self.jit[grid](*args, **kwargs)
            md = compiled.metadata
            name = self.jit.__name__
            row = (name, grid, spec.get("BM", 1), spec.get("BN", 0),
                   spec.get("SPLIT", 1), md.num_warps, md.num_stages)
            resources = (md.shared, md.tmem_size or 0, compiled.n_regs, compiled.n_spills)
            self.launches.append((row, resources))
            return compiled

        return launch


def main():
    digest = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        raise ValueError(f"unexpected submission 107558 seed digest {digest}")

    os.environ.setdefault("FK_TARGET_SMS", "148")
    os.environ.setdefault("RSI_B200_MEMORY_CAP_BYTES", "180000000000")
    _apply_b200_memory_cap()
    views = workload_views(load_problem())
    if len(views) != 38:
        raise ValueError(f"expected 38 card workloads, found {len(views)}")

    launches = []
    for name in ("_direct", "_prefill", "_merge"):
        setattr(kernel, name, ObserveLaunch(getattr(kernel, name), launches))

    for view in views:
        workload = view["workload"]
        name, uuid = view["_wl_name"], workload["uuid"]
        if name in RUNTIME_ERRORS_107436 and uuid != RUNTIME_ERRORS_107436[name]:
            raise ValueError(f"unexpected UUID for {name}: {uuid}")
        expected = expected_launches(workload["axes"])
        print(f"Launching {name} {uuid} axes={workload['axes']} expected={expected}", flush=True)
        inputs = gen_inputs(view, "cuda")
        outputs = allocate_outputs(view, "cuda")
        launches.clear()
        kernel.run(*inputs, *outputs)
        torch.cuda.synchronize()

        if [row for row, _ in launches] != expected:
            raise AssertionError(f"{name}: unexpected launches {launches!r}")
        for row, (shared, tmem, regs, spills) in launches:
            fn, grid, bm, bn, parts, warps, stages = row
            cta_regs = ((regs + 7) // 8) * 256 * warps
            if shared > 227 * 1024 or tmem > 512 or regs > 255 or cta_regs > 65536:
                raise AssertionError(f"{name}: resource bounds exceeded {launches!r}")
            print(f"{name} {fn} grid={grid} block={32 * warps} tile={bm}x{bn} "
                  f"partitions={parts} stages={stages} shared={shared} tmem={tmem} "
                  f"regs={regs} spills={spills}", flush=True)
        del inputs, outputs

    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(error)
        print("PROBE FAIL max_diff=n/a")
