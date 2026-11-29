"""Certify the seeded launch routes using card inputs and offline target lowering."""

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import kernel
import leaderboard

SEED_SHA = "6188a4876296420fd9bf3afa10789fce3ffb4ab3d0b0e8c5e98f6ead8f5e8c12"
CASES = ("wl0", "wl1", "wl2", "wl3", "wl6", "wl9", "wl13", "wl15", "wl22", "wl37", "wl46")
REPLAYS = {
    "wl37": ("f4367b30-b3e2-4e11-8554-e10602245b1d", 439, 403, 7_248_768),
    "wl46": ("1c3743b9-d48e-453a-a023-9b52b1b73989", 601, 573, 9_923_712),
}


def check_target(source, warps, stages):
    compiled = triton.compile(
        source, target=GPUTarget("cuda", 100, 32),
        options={"num_warps": warps, "num_stages": stages},
    )
    metadata = compiled.metadata
    ptx = compiled.asm["ptx"]
    assert ".target sm_100a" in ptx
    assert 0 <= metadata.shared <= 227 * 1024
    assert metadata.num_warps * 32 <= 1024
    assert not (getattr(metadata, "tmem_size", 0) or 0)
    if source.name == "_decode":
        assert re.search(r"mma\.sync[^;]*\.f32\.bf16\.bf16\.f32", ptx)
    assert "tcgen05.mma" not in ptx

    cubin = next(path for name, path in compiled.metadata_group.items() if name.endswith(".cubin"))
    usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", cubin], text=True)
    registers = int(re.search(r"\bREG:(\d+)", usage)[1])
    static_shared = int(re.search(r"\bSHARED:(\d+)", usage)[1])
    assert 0 < registers <= 255
    warp_registers = triton.cdiv(registers * 32, 256) * 256
    shared = metadata.shared + static_shared
    assert shared <= 227 * 1024
    ctas = min(32, 64 // warps, 65_536 // (warp_registers * warps))
    if shared:
        ctas = min(ctas, 228 * 1024 // (triton.cdiv(shared, 256) * 256))
    assert ctas > 0
    print(f"B200 {source.name} {source.constants}: regs={registers}, "
          f"smem={shared}, TMEM=0, resource CTA ceiling={ctas}", flush=True)


class TracedLaunch:
    def __init__(self, function, launches):
        self.function = function
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            name = self.function.__name__
            print(f"Launching {name} grid={grid}", flush=True)
            compiled = self.function[grid](*args, **kwargs)
            torch.cuda.synchronize()
            self.launches.append((name, grid, args, compiled))
        return launch


def check_replay(view, args, outputs, launches):
    name = view["_wl_name"]
    uuid, slots, live, scratch = REPLAYS[name]
    assert view["workload"]["uuid"] == uuid
    assert [(fn, grid) for fn, grid, _, _ in launches] == [
        ("_decode", (slots,)), ("_merge", (64, 16, 1)),
    ]
    producer, merge = [entry[2] for entry in launches]
    for source, consumer in zip(producer[6:8], merge[1:3]):
        assert source is consumer
    assert sum(t.numel() * t.element_size() for t in producer[6:8]) == scratch
    starts = args[4].tolist()
    chunk, tile = producer[-2:]
    assert merge[5] == chunk == 128
    assert tile == 32
    lengths = [end - start for start, end in zip(starts, starts[1:])]
    bases = [start // chunk + row for row, start in enumerate(starts[:-1])] + [slots]
    counts = [triton.cdiv(length, chunk) for length in lengths]
    assert starts[0] == 0 and starts[-1] == args[5].numel()
    assert sum(counts) == live and all(c >= 0 for c in counts)
    assert all(base + count <= limit for base, count, limit in zip(bases, counts, bases[1:]))
    print(f"{name} {uuid}: {live}/{slots} valid slots, {scratch} workspace bytes")
    print(f"  CSR row lengths={lengths}, final tile live lanes="
          f"{[(n - 1) % tile + 1 if n else 0 for n in lengths]}")
    for (label, _), tensor in zip(
        list(view["definition"]["inputs"].items())[:-1] + list(view["definition"]["outputs"].items()),
        [*args[:-1], *outputs],
    ):
        print(f"  {label}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
              f"stride={tensor.stride()}, pointer mod 256={tensor.data_ptr() % 256}")


def main():
    assert hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest() == SEED_SHA
    leaderboard._apply_b200_memory_cap()
    card = leaderboard.load_problem()
    views = {view["_wl_name"]: view for view in leaderboard.workload_views(card)}
    launches = []
    targets = set()
    for name in ("_small", "_decode", "_merge"):
        setattr(kernel, name, TracedLaunch(getattr(kernel, name), launches))

    for name in CASES:
        view = views[name]
        print(f"Smoke {name}", flush=True)
        torch.manual_seed(leaderboard.SOL_SEED)
        args = leaderboard.gen_inputs(view, "cuda")
        outputs = leaderboard.allocate_outputs(view, "cuda")
        launches.clear()
        kernel.run(*args, *outputs)
        expected = ("_small",) if name == "wl0" else ("_decode",) if name == "wl1" else (
            "_decode", "_merge",
        )
        assert tuple(entry[0] for entry in launches) == expected
        for _, grid, _, compiled in launches:
            metadata = compiled.metadata
            print(f"  Synchronized {compiled.src.name} grid={grid}, regs={compiled.n_regs}, "
                  f"spills={compiled.n_spills}, smem={metadata.shared}")
            if compiled.hash not in targets:
                check_target(compiled.src, metadata.num_warps, metadata.num_stages)
                targets.add(compiled.hash)
        if name in REPLAYS:
            check_replay(view, args, outputs, launches)
    assert len(targets) == 14
    for name, (uuid, slots, live, scratch) in REPLAYS.items():
        print(f"{name} {uuid}: synchronized _decode({slots},) then _merge(64,16,1), "
              f"{live} live slots, {scratch} workspace bytes")
    print(f"Synchronized {len(CASES)} card cases and cross-compiled {len(targets)} specializations")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".seed-check-", dir=ROOT) as scratch:
        os.environ["TRITON_CACHE_DIR"] = scratch
        os.environ["TMPDIR"] = scratch
        tempfile.tempdir = scratch
        main()
