"""Exercise the M0 launch topology at the frozen route extents."""

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


# Name, query count, request count, key references, expected launch geometry.
CASES = (
    ("direct4", 1, 1, 4, (("scalar", (1, 16), 4),)),
    ("wl6", 5, 1, 7, (("scalar", (5, 16), 4),)),
    ("wl8", 10, 1, 12, (("scalar", (10, 16), 4),)),
    ("wl17", 15, 1, 18, (("tiled", (15,), 4),)),
    ("wl0", 33, 1, 34, (("tiled", (33,), 8),)),
    ("wl23", 96, 1, 98, (("tiled", (96,), 8),)),
    ("wl3", 52, 4, 67, (("tiled", (52,), 8),)),
    ("wl21", 199, 1, 203, (("tiled", (100,), 4),)),
    ("wl35", 138, 4, 151, (("tiled", (72,), 4),)),
    ("wl7", 1187, 3, 1205, (("tiled", (299,), 8),)),
    ("wl25", 16384, 1, 16387, (("tiled", (4096,), 8),)),
)


class LaunchRecorder:
    def __init__(self, name, jit_function, launches):
        self.name = name
        self.jit_function = jit_function
        self.launches = launches

    def __getitem__(self, grid):
        launch = self.jit_function[grid]

        def record(*args, **kwargs):
            compiled = launch(*args, **kwargs)
            self.launches.append((self.name, grid, compiled))
            return compiled

        return record


def make_offsets(lengths):
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return torch.tensor(offsets, dtype=torch.int32, device="cuda")


def smoke(case, ckv, kpe, launches, shared_limit):
    name, queries, requests, keys, expected = case
    q_lengths = [queries // requests + (i < queries % requests) for i in range(requests)]
    extra = keys - queries
    k_lengths = [length + extra // requests + (i < extra % requests)
                 for i, length in enumerate(q_lengths)]
    if name == "wl16":
        # Keep empty partitions and exercise a request with many live trips.
        k_lengths = [0, 1, 33] + [65] * 18
        k_lengths.append(keys - sum(k_lengths))

    q = torch.zeros((queries, 16, 512), dtype=torch.bfloat16, device="cuda")
    q_pos = torch.zeros((queries, 16, 64), dtype=torch.bfloat16, device="cuda")
    output = torch.empty_like(q)
    lse = torch.empty((queries, 16), device="cuda", dtype=torch.float32)
    page_ids = (torch.arange(keys, dtype=torch.int32, device="cuda") // 2 * 101) % ckv.shape[0]
    launches.clear()
    kernel.run(q, q_pos, ckv, kpe, make_offsets(q_lengths), make_offsets(k_lengths),
               page_ids, 1.0 / (576 ** 0.5), output, lse)
    torch.cuda.synchronize()

    observed = tuple((route, grid, compiled.metadata.num_warps)
                     for route, grid, compiled in launches)
    if observed != expected:
        raise ValueError(f"{name} expected {expected}, observed {observed}")
    for route, grid, compiled in launches:
        meta = compiled.metadata
        if meta.shared > shared_limit:
            raise ValueError(f"{name}/{route} uses {meta.shared} shared bytes")
        print(f"{name}/{route} grid={grid} block_size={32 * meta.num_warps} "
              f"shared={meta.shared} regs={compiled.n_regs} spills={compiled.n_spills}", flush=True)
        if name in ("wl21", "wl7"):
            for line in compiled.asm["ttgir"].splitlines():
                if "tt.load" in line or "mma" in line or "tt.dot" in line:
                    print(line.strip())


def main():
    launches = []
    for route, name in (("scalar", "_scalar_attention"), ("tiled", "_tiled_attention"),
                        ("merge", "_join_partitions")):
        setattr(kernel, name, LaunchRecorder(route, getattr(kernel, name), launches))

    props = torch.cuda.get_device_properties(0)
    shared_limit = 227 * 1024
    sms = props.multi_processor_count
    target_sms = max(1, min(sms, int(os.environ.get("FK_TARGET_SMS") or sms)))
    groups = max(2, (4 * target_sms + 21) // 22)
    parts = min(32, 1 << (groups - 1).bit_length())
    split = ("wl16", 22, 22, 17759, (("tiled", (22, parts), 4), ("merge", (22, 16), 4)))

    ckv = torch.zeros((989669, 1, 512), dtype=torch.bfloat16, device="cuda")
    kpe = torch.zeros((989669, 1, 64), dtype=torch.bfloat16, device="cuda")
    try:
        for case in (*CASES, split):
            smoke(case, ckv, kpe, launches, shared_limit)
    except ValueError as error:
        print(error, flush=True)
        print("PROBE FAIL max_diff=n/a")
        return
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
