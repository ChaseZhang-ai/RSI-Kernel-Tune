"""Smoke the production dispatch and report its compiler lowering on the GPU."""

import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


# Card shapes grouped by preset, plus full-tile descriptor neighbors.
PRESETS = (
    ("V1", "_vector_gemv", 1, 1, 4, 1, (1,)),
    ("V2", "_vector_gemv", 2, 1, 4, 1, (2, 4, 5, 6, 8)),
    ("S1", "_split_gemm", 8, 8, 8, 1, (16, 17, 25, 32, 34, 63, 64)),
    ("S2", "_split_gemm", 16, 8, 8, 1, (93, 128, 172)),
    ("S3", "_split_gemm", 16, 16, 8, 1, (289, 492)),
    ("S4", "_split_gemm", 16, 32, 4, 1, (952,)),
    ("T1", "_descriptor_gemm", 64, 128, 4, 3, (8828, 8832)),
    ("T2", "_descriptor_gemm", 128, 128, 4, 3,
     (11006, 12251, 12853, 14915, 14976, 16294)),
)


class RecordLaunch:
    def __init__(self, name, launches):
        self.name = name
        self.jit_kernel = getattr(kernel, name)
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.jit_kernel[grid](*args, **kwargs)
            self.launches.append((self.name, grid, kwargs, compiled))
            return compiled

        return launch


def check_lowering(name, compiled):
    ttir = compiled.asm["ttir"]
    ptx = compiled.asm["ptx"]
    if name == "_vector_gemv":
        return '"tt.reduce"' in ttir and "arith.addf" in ttir
    if name == "_split_gemm":
        dot = re.search(r"tt\.dot[^\n]+", ttir)
        merge = re.search(r'"tt\.reduce"[^\n]+axis = 0', ttir)
        cast = re.search(r"arith\.truncf[^\n]+f32[^\n]+f16", ttir)
        return bool(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in ptx
            and dot and dot[0].count("xf16>") >= 2 and "xf32>" in dot[0]
            and merge and cast and dot.start() < merge.start() < cast.start()
        )

    copies = ptx.count("cp.async.bulk.tensor.2d")
    mma = ptx.count("tcgen05.mma")
    print(f"descriptor lowering {copies=} {mma=}")
    for line in compiled.asm["ttgir"].splitlines():
        if any(op in line for op in ("wait_barrier", "async_tma_copy_global_to_local",
                                     "tc_gen5_mma", "tmem_alloc")):
            print(line.strip())
    return copies >= 2 and mma > 0


def main():
    print(f"GPU {torch.cuda.get_device_name()} capability {torch.cuda.get_device_capability()}")
    launches = []
    for name in ("_vector_gemv", "_split_gemm", "_descriptor_gemm"):
        setattr(kernel, name, RecordLaunch(name, launches))

    n, k = 128, 2048
    b = torch.empty((n, k), device="cuda", dtype=torch.float16)
    b.fill_(1)
    checked = {}
    passed = True
    for preset, name, bm, bn, warps, stages, shapes in PRESETS:
        for m in shapes:
            a = torch.full((m, k), 0.25, device="cuda", dtype=torch.float16)
            c = torch.empty((m, n), device="cuda", dtype=torch.float16)
            rows = (m + bm - 1) // bm
            grid = (rows,) if name == "_descriptor_gemm" else (n // bn, rows)
            print(f"launching {preset} M={m} expected_grid={grid}", flush=True)
            launches.clear()
            result = kernel.run(a, b, c)
            torch.cuda.synchronize()
            if result is not None or len(launches) != 1:
                print(f"unexpected return or launch count {len(launches)}")
                passed = False
                continue

            actual_name, actual_grid, options, compiled = launches[0]
            if compiled not in checked:
                checked[compiled] = check_lowering(actual_name, compiled)
            passed &= (
                actual_name == name and actual_grid == grid
                and options["num_warps"] == compiled.metadata.num_warps == warps
                and options["num_stages"] == stages
                and compiled.n_regs <= 255 and compiled.n_spills == 0
                and checked[compiled]
            )
            print(f"completed {preset} M={m} {actual_name} grid={actual_grid} "
                  f"block={32 * compiled.metadata.num_warps} stages={options['num_stages']} "
                  f"shared={compiled.metadata.shared} regs={compiled.n_regs} "
                  f"spills={compiled.n_spills} lowering={checked[compiled]}")

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
