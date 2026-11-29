"""Launch the frozen seed and inspect each dispatched B200 specialization."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

SEED = "de19cd42c6a4fc66805bf17441f133f9887ebbb7d5481f53e3d7e95631ce8eb5"
HISTORICAL_FAILURES = {
    "995bbfe6-34a2-423d-8539-daa8bfa84483": 64,
    "787cce2f-8971-4c13-94a7-860e15cc5f3a": 16,
    "63685675-d12d-48c3-b9cb-3f9267730506": 24,
}


class LaunchCapture:
    def __init__(self, name, function, calls):
        self.name = name
        self.function = function
        self.calls = calls

    def __getitem__(self, grid):
        def launch(*args, **options):
            compiled = self.function[grid](*args, **options)
            self.calls.append((self.name, grid, args, options, compiled))
            return compiled

        return launch


def expected_route(m):
    if m == 1:
        return "_gemv"
    if m in (16, 64):
        return "_full_small_mma"
    if m < 16:
        return "_small_mma"
    if m < 64:
        return "_weight_first"
    return "_persistent"


def check_grid(route, grid, args, m, n, sms):
    if route != "_persistent":
        assert grid == (n // (4 if route == "_gemv" else 64),), (m, grid)
        return
    _, _, c, group, bn, _ = args
    row_tiles = (m + 127) // 128
    col_tiles = n // bn
    tiles = row_tiles * col_tiles
    assert grid == (min(sms, tiles),), (m, grid, tiles)
    assert tuple(c.shape) == (m, n)
    owners = set()
    for pid in range(grid[0]):
        for tile in range(pid, tiles, grid[0]):
            row_start = tile // (group * col_tiles) * group
            rows = min(row_tiles - row_start, group)
            col, row = divmod(tile % (group * col_tiles), rows)
            coord = (row_start + row, col)
            assert coord not in owners and coord[0] < row_tiles and col < col_tiles
            owners.add(coord)
    assert len(owners) == tiles


def check_persistent(knobs, ptx, ir):
    bn, stages, width = knobs
    slices = bn // width
    supply = [line for line in ir.splitlines() if "async_tma_copy_global_to_local " in line]
    expect = re.search(r"barrier_expect (%[\w.]+), (\d+),", ir)
    assert expect and int(expect[2]) == (128 + bn) * 64 * 2
    assert len(supply) == 2 and all(f", {expect[1]}," in line for line in supply)
    assert ptx.count("mbarrier.init.") == 2 * stages + 4
    assert ptx.count("mbarrier.try_wait.") == 4 and ptx.count("tcgen05.commit.") == 2
    assert "mbarrier.arrive.shared" in ptx
    assert re.search(rf"tmem_alloc .*2x128x{bn}xf32", ir)
    assert len(re.findall(r"tmem_subslice .*", ir)) == slices
    assert ptx.count("cp.async.bulk.tensor.2d.global.") == slices
    assert ir.count("async_tma_store_wait ") == slices + 1
    return f"{stages} paired stages, 2 FP32 TMEM slots, {slices} stores of width {width}"


def check_build(route, m, knobs, compiled, build_dir):
    ptx = compiled.asm["ptx"]
    ir = compiled.asm["ttgir"]
    cubin = build_dir / "seed.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    resource = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(cubin)], text=True)
    sass = subprocess.check_output(["nvdisasm", str(cubin)], text=True)
    regs, stack, static, local = map(int, re.search(
        r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", resource
    ).groups())
    warps = compiled.metadata.num_warps
    dynamic = compiled.metadata.shared
    tmem = getattr(compiled.metadata, "tmem_size", 0) or 0
    # Allow an additional 1 KiB reservation and round shared and registers up.
    shared_per_cta = (dynamic + static + 1024 + 255) // 256 * 256
    regs_per_cta = ((regs + 7) // 8 * 256) * ((warps + 3) // 4 * 4)
    assert 0 < regs <= 255 and warps <= 32 and regs_per_cta <= 65536
    assert stack == local == 0 and dynamic + static <= 227 * 1024
    assert shared_per_cta <= 228 * 1024 and tmem <= 512
    assert getattr(compiled.metadata, "num_ctas", 1) == 1
    assert tmem == 0 or tmem in (32, 64, 128, 256, 512)
    resident = min(32, 64 // warps, 65536 // regs_per_cta, 228 * 1024 // shared_per_cta)
    if tmem:
        resident = min(resident, 512 // tmem)

    mechanism = ""
    if route == "_gemv":
        assert "mul.f32" in ptx and "FADD" in sass and tmem == 0
    elif route == "_small_mma" or m == 16:
        assert ".f32.f16.f16.f32" in ptx and "HMMA." in sass and tmem == 0
        if route == "_small_mma":
            assert "LDGSTS" in sass
    else:
        assert "tcgen05.mma.cta_group::1.kind::f16" in ptx and "UTCHMMA" in sass and tmem > 0
        assert "tcgen05.ld." in ptx and "xf32" in ir
        if route == "_weight_first":
            assert "UTMALDG" in sass
        elif m == 64:
            assert "LDGSTS" in sass
        else:
            assert "UTMALDG" in sass and "UTMASTG" in sass and "UTCBAR" in sass
            assert tmem == 2 * knobs[0] and resident == 1
            mechanism = check_persistent(knobs, ptx, ir)
    if route != "_persistent":
        stores = re.findall(r"\btt.store ([^:{\n]+)", ir)
        expected_operands = 3 if route in ("_small_mma", "_weight_first") else 2
        assert stores and all(store.count(",") == expected_operands - 1 for store in stores)
    ops = sorted(set(re.findall(r"\b(?:FADD|HMMA|UTCHMMA|UTCBAR|UTMALDG|UTMASTG|LDGSTS)\b", sass)))
    print(f"B200 {route} M={m} warps={warps} shared={dynamic}+{static} "
          f"rounded_shared_per_cta={shared_per_cta} regs={regs} rounded_regs_per_cta={regs_per_cta} "
          f"tmem={tmem} cta_capacity={resident} "
          f"stack={stack} local={local} SASS={','.join(ops)} {mechanism}", flush=True)


def main(scratch):
    os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
    os.environ["FK_TARGET_SMS"] = "148"
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    import kernel

    assert sha256(Path(kernel.__file__).read_bytes()).hexdigest() == SEED
    assert torch.cuda.get_device_capability() == (10, 3)
    clock = os.environ.get("LB_CLOCK_STATE", "")
    assert clock.startswith("locked "), clock
    sms = min(torch.cuda.get_device_properties(0).multi_processor_count, int(os.environ["FK_TARGET_SMS"]))

    with (ROOT / "eval/leaderboard/problem.json").open() as f:
        card = json.load(f)
    n, k = (card["definition"]["axes"][axis]["value"] for axis in ("N", "K"))
    workloads = [row["workload"] for row in card["group"]]
    assert len(workloads) == 43
    calls, builds, historical = [], {}, {}
    for name in ("_gemv", "_small_mma", "_full_small_mma", "_weight_first", "_persistent"):
        setattr(kernel, name, LaunchCapture(name, getattr(kernel, name), calls))

    b = torch.randn((n, k), dtype=torch.float16, device="cuda")
    for workload in workloads:
        m, uuid = workload["axes"]["M"], workload["uuid"]
        a = torch.randn((m, k), dtype=torch.float16, device="cuda")
        c = torch.empty((m, n), dtype=torch.float16, device="cuda")
        calls.clear()
        print(f"Launching {uuid} M={m} route={expected_route(m)}", flush=True)
        assert kernel.run(a, b, c) is None
        torch.cuda.synchronize()
        assert len(calls) == 1
        route, grid, args, options, compiled = calls.pop()
        assert route == expected_route(m)
        check_grid(route, grid, args, m, n, sms)
        if uuid in HISTORICAL_FAILURES:
            historical[uuid] = m
        assert compiled.n_spills == 0, (m, compiled.n_spills)
        # Keep only compile inputs and tile settings, never workload tensor buffers.
        knobs = (args[4], args[5], args[2].block_shape[1]) if route == "_persistent" else ()
        builds.setdefault(compiled.hash, (route, m, knobs, dict(options), compiled.src))
    assert historical == HISTORICAL_FAILURES

    for route, m, knobs, options, source in builds.values():
        built = triton.compile(source, target=GPUTarget("cuda", 100, 32), options=options)
        check_build(route, m, knobs, built, scratch)

    print(f"Seed {SEED}, {len(workloads)} synchronized workloads, "
          f"{len(builds)} B200 specializations, FK_TARGET_SMS={sms}, {clock}", flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".d07-smoke-", dir=ROOT) as scratch:
        main(Path(scratch))
