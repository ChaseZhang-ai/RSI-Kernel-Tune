"""Profile the staged run on the card's three dispatch regimes without a math check.

Offline Triton 3.6.0 on both targets, in sparse up/down then standard up/down order:
allocated registers 128/128/168/255, dynamic shared bytes 18440/22536/41224/57608,
tensor-memory columns 32/64/0/0, zero stack/local bytes. Register-limited B200
residency is 4/4/3/2 CTAs before considering the other resource limits, which
permit those counts. Instruction hashes on the development target, respectively:
9da5fb5aaecd83ea/57d538158eb68309/1cd4ccbee2a9c894/610bb385993ba39f.
The first graph has one MMA commit per block, the second has three with two
same-block read/reseed waits. Standard up/down pre-warm two blocks, commit four/six
copy groups per block, wait at four/six in the loop, and drain at zero in both.

nvdisasm live GPRs per thread / uniform words per warp, same on both targets.
The two steady segments below deduct the identified 16/32 running-sum registers
for sparse/standard; entry and drain include every live word.
                        entry       issue/wait    promote/refill  drain/write
    sparse up           89/32       110/30        107/22          63/32
    sparse down         81/48        99/57        110/48          63/32
    standard up         82/10        95/13        131/12          50/3
    standard down      115/21       118/19        220/18          64/8
Standard down's disassembly-only register-count metadata was normalized for
nvdisasm. Its executable instruction hash is identical to the original cubin.
"""

import csv
import hashlib
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = ("wl0", "wl4", "wl8")
STAGES = ("_clear", "_route", "_plan", "_gemm", "_swiglu", "_gemm", "_finish")
PROJECTIONS = (3, 5)
METRICS = {
    "tensor": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "read": "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "write": "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "stall": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
}


def text_id(cubin):
    """Hash executable instructions, excluding the build path in debug data."""
    section_offset, = struct.unpack_from("<Q", cubin, 40)
    stride, count = struct.unpack_from("<HH", cubin, 58)
    code = bytearray()
    for index in range(count):
        section = section_offset + index * stride
        flags, = struct.unpack_from("<Q", cubin, section + 8)
        if flags & 4:
            start, size = struct.unpack_from("<QQ", cubin, section + 24)
            code.extend(cubin[start:start + size])
    assert code
    return hashlib.sha256(code).hexdigest()[:16]


class Capture:
    """Record the CompiledKernel and grid returned by a real launch."""

    def __init__(self, jit):
        self.jit = jit
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            result = self.jit[grid](*args, **kwargs)
            self.launches.append((grid, result))
            return result

        return launch


def workload(name):
    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    import torch
    import kernel
    from leaderboard import (
        SOL_SEED, _apply_b200_memory_cap, allocate_outputs, gen_inputs,
        load_problem, workload_views,
    )

    os.environ.setdefault("RSI_B200_MEMORY_CAP_BYTES", "180000000000")
    _apply_b200_memory_cap()
    torch.manual_seed(SOL_SEED)
    random.seed(SOL_SEED)
    view = next(item for item in workload_views(load_problem()) if item["_wl_name"] == name)
    inputs = gen_inputs(view, "cuda")
    outputs = allocate_outputs(view, "cuda")
    t = view["workload"]["axes"]["seq_len"]
    gemm = kernel._gemm = Capture(kernel._gemm)
    activation = kernel._swiglu = Capture(kernel._swiglu)
    device_sms = torch.cuda.get_device_properties(inputs[0].device).multi_processor_count
    cap = int(os.environ.get("FK_TARGET_SMS") or device_sms)

    for _ in range(3):
        kernel.run(*inputs, *outputs)
    torch.cuda.synchronize()

    if name == "wl8":
        capped_grid = activation.launches[-1][0]
        assert capped_grid == (8 * min(device_sms, cap),), capped_grid
        override = os.environ.pop("FK_TARGET_SMS", None)
        try:
            kernel.run(*inputs, *outputs)
            torch.cuda.synchronize()
        finally:
            if override is not None:
                os.environ["FK_TARGET_SMS"] = override
        assert activation.launches[-1][0] == (8 * device_sms,), activation.launches[-1][0]
        print(f"CAP grid={capped_grid[0]} queried_grid={8 * device_sms}", flush=True)

    for variant, (grid, compiled) in zip(("up", "down"), gemm.launches[-2:], strict=True):
        meta = compiled.metadata
        ptx = compiled.asm["ptx"]
        waits = re.findall(r"cp\.async\.wait_group\s+(\d+)", ptx)
        chains = ptx.count("tcgen05.commit.")
        transfers = ptx.count("tcgen05.wait::st.")
        assert (chains, transfers, waits) == (
            (1 if variant == "up" else 3, 0 if variant == "up" else 2, [])
            if t <= 80 else (0, 0, ["4" if variant == "up" else "6", "0"])
        ), (name, variant, chains, transfers, waits)
        assert compiled.n_regs <= 255 and compiled.n_spills == 0
        assert meta.shared <= 227 * 1024 and (meta.tmem_size or 0) <= 512
        print(f"GEMM {variant} grid={grid[0]} regs={compiled.n_regs} "
              f"shared={meta.shared} tmem={meta.tmem_size or 0} "
              f"text={text_id(compiled.asm['cubin'])}", flush=True)

    torch.cuda.profiler.start()
    for _ in range(2):
        kernel.run(*inputs, *outputs)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def parse_launches(path):
    with path.open(newline="") as source:
        rows = csv.reader(source)
        header = next(row for row in rows if "Kernel Name" in row and "Metric Name" in row)
        launches = {}
        for row in rows:
            if len(row) != len(header):
                continue
            fields = dict(zip(header, row, strict=True))
            if not fields["ID"].isdigit():
                continue
            launch = launches.setdefault(int(fields["ID"]), {
                "name": fields["Kernel Name"].split("(", 1)[0].split()[-1],
                "grid": dimensions(fields["Grid Size"]),
                "block": dimensions(fields["Block Size"]),
            })
            launch[fields["Metric Name"]] = fields["Metric Value"].replace(",", "")
    return [launches[i] for i in sorted(launches)]


def dimensions(value):
    return math.prod(int(dim.replace(",", "")) for dim in re.findall(r"\d{1,3}(?:,\d{3})+|\d+", value))


def profile():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    summaries = []
    with tempfile.TemporaryDirectory(prefix="m0-ncu-", dir=ROOT / "notes") as scratch:
        env = {**os.environ, "TRITON_CACHE_DIR": str(Path(scratch) / "cache"), "TMPDIR": scratch}
        for name in WORKLOADS:
            report = Path(scratch) / f"{name}.csv"
            result = subprocess.run([
                "ncu", "--csv", "--log-file", str(report), "--target-processes", "all",
                "--profile-from-start", "off", "--metrics", ",".join(METRICS.values()),
                sys.executable, "-B", __file__, name,
            ], capture_output=True, text=True, env=env)
            print(f"{name} {result.stdout.strip()}", flush=True)
            if result.returncode:
                print(result.stderr[-800:], flush=True)
                if report.exists():
                    print(report.read_text()[-800:], flush=True)
                result.check_returncode()
            launches = parse_launches(report)
            assert tuple(item["name"] for item in launches) == STAGES * 2, launches
            if name == "wl0":
                assert [(launches[i]["grid"], launches[i]["block"]) for i in PROJECTIONS] == [
                    (1152, 128), (2016, 128),
                ]
            for stage, index in zip(("up", "down"), PROJECTIONS, strict=True):
                pair = (launches[index], launches[index + len(STAGES)])
                counters = {key: [float(item[metric]) for item in pair] for key, metric in METRICS.items()}
                summaries.append(f"{name}/{stage} " + " ".join(
                    f"{key}={min(values):g}–{max(values):g}" for key, values in counters.items()
                ))
    print("\n".join(summaries), flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        workload(sys.argv[1])
    else:
        profile()
