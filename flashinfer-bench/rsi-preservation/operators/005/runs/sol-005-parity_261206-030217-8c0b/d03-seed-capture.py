"""Capture D0.3 launch metrics and annotated SASS from the exact seed images.

The verdict covers evidence collection. Segment and role attribution is done
from the emitted instruction, control-flow, and register-life-range tables.
"""

import csv
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from d01_smoke import ROOT, ROWS, SEED_SHA256


WORKLOADS = ("wl7", "wl4", "wl1", "wl10", "wl2", "wl3", "wl8", "wl9",
             "wl7_strided_unaligned")
METRICS = {
    "launch__registers_per_thread": "regs",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum": "local_ld",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum": "local_st",
}
SECTION = re.compile(r"^\s*\.section\s+\.text\.([^,\s]+)", re.MULTILINE)
INSTRUCTION = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+\S")
OCCUPANCY = re.compile(r"//\s*\|\s*(\d+)\s+[ :x^v]*\|")


def profile_seed(directory):
    sys.path.insert(0, str(ROOT))
    import torch
    import kernel

    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(device)
    if "B200" not in device_name:
        raise RuntimeError(f"D0.3 requires B200, found {device_name}")
    print(f"D03 device={device_name} capability={torch.cuda.get_device_capability(device)}",
          flush=True)

    options = {"device": device, "dtype": torch.float16}
    cases = {}
    for workload in WORKLOADS:
        if workload.endswith("_strided_unaligned"):
            m = ROWS[7]
            cases[workload] = (
                torch.empty((m, 2 * 7168 + 1), **options)[:, 1::2],
                torch.empty((256, 2 * 7168 + 1), **options)[:, 1::2],
                torch.empty((m, 2 * 256 + 1), **options)[:, 1::2],
            )
        else:
            m = ROWS[int(workload[2:])]
            cases[workload] = (torch.empty((m, 7168), **options),
                               torch.empty((256, 7168), **options),
                               torch.empty((m, 256), **options))

    def save_image(image):
        digest = sha256(image).hexdigest()
        (directory / f"{digest}.cubin").write_bytes(image)
        return digest

    native_symbols = {}
    native_digest = None
    lowered_name = kernel.nvrtc.nvrtcGetLoweredName
    get_cubin = kernel.nvrtc.nvrtcGetCUBIN
    launch_native = kernel._native
    compiled = {}

    def record_symbol(program, expression):
        result = lowered_name(program, expression)
        if int(result[0]) == 0:
            native_symbols[expression.decode()] = bytes(result[1]).rstrip(b"\0").decode()
        return result

    def record_cubin(program, buffer):
        nonlocal native_digest
        result = get_cubin(program, buffer)
        if int(result[0]) == 0:
            native_digest = save_image(bytes(buffer))
        return result

    def record_native(a, b, c, variant, *args):
        launch_native(a, b, c, variant, *args)
        compiled["binary"] = native_digest
        compiled["symbol"] = native_symbols[kernel._VARIANTS[variant]]

    def record_triton(launcher):
        @wraps(launcher)
        def launch(*args, **kwargs):
            result = launcher(*args, **kwargs)
            compiled["binary"] = save_image(result.asm["cubin"])
            compiled["symbol"] = result.name
            return result

        return launch

    metadata = {}
    # Observe the images the normal warm launches actually use. The measured
    # launches below run with the original Python entry points restored.
    with (
        patch.object(kernel.nvrtc, "nvrtcGetLoweredName", record_symbol),
        patch.object(kernel.nvrtc, "nvrtcGetCUBIN", record_cubin),
        patch.object(kernel, "_native", record_native),
        patch.object(kernel._tma_gemm, "run", record_triton(kernel._tma_gemm.run)),
        patch.object(kernel._strided_gemm, "run", record_triton(kernel._strided_gemm.run)),
    ):
        for workload, args in cases.items():
            compiled.clear()
            kernel.run(*args)
            torch.cuda.synchronize(device)
            if not compiled.get("binary") or not compiled.get("symbol"):
                raise RuntimeError(f"{workload}: no image from warm launch")
            metadata[workload] = dict(compiled, m=args[0].shape[0],
                                      strides=[tensor.stride() for tensor in args])

    torch.cuda.profiler.start()
    for args in cases.values():
        kernel.run(*args)
        torch.cuda.synchronize(device)
    torch.cuda.profiler.stop()
    (directory / "launches.json").write_text(json.dumps(metadata))


def read_ncu(path):
    columns = None
    launches = {}
    for row in csv.reader(path.read_text().splitlines()):
        if {"ID", "Kernel Name", "Metric Name", "Metric Value"} <= set(row):
            columns = row
        if columns is None or len(row) != len(columns) or row == columns:
            continue
        record = dict(zip(columns, row))
        metric = METRICS.get(record["Metric Name"])
        if metric is None:
            continue
        launch = launches.setdefault(int(record["ID"]), {"symbol": record["Kernel Name"]})
        value = record["Metric Value"].replace(",", "")
        launch[metric] = int(float(value))
    return [launches[identifier] for identifier in sorted(launches)]


def instruction_tables(path):
    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm is None:
        import triton.backends.nvidia

        nvdisasm = str(Path(triton.backends.nvidia.__file__).with_name("bin") / "nvdisasm")
    output = subprocess.run(
        [nvdisasm, "-c", "-lrm", "narrow", "-hex", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    sections = list(SECTION.finditer(output))
    return {
        section[1]: output[section.start():end]
        for section, end in zip(sections, [s.start() for s in sections[1:]] + [len(output)])
    }


def collect(directory):
    metrics_path = directory / "ncu.csv"
    subprocess.run(
        ["ncu", "--csv", "--page", "details", "--print-kernel-base", "mangled",
         "--print-units", "base", "--log-file", str(metrics_path),
         "--profile-from-start", "off", "--metrics", ",".join(METRICS),
         sys.executable, str(Path(__file__).resolve()), "--profile", str(directory)],
        cwd=ROOT, check=True,
    )
    try:
        metrics = read_ncu(metrics_path)
    except (ValueError, OSError):
        if metrics_path.is_file():
            print(metrics_path.read_text()[-1200:], flush=True)
        raise
    if len(metrics) != len(WORKLOADS):
        print(metrics_path.read_text()[-1200:], flush=True)
        raise RuntimeError(f"expected {len(WORKLOADS)} scoped NCU launches, found {len(metrics)}")
    metadata = json.loads((directory / "launches.json").read_text())
    tables_by_binary = {}
    processed = {}
    summaries = []
    for workload, counters in zip(WORKLOADS, metrics):
        launch = metadata[workload]
        binary = launch["binary"]
        symbol = launch["symbol"]
        if symbol != counters["symbol"] or set(METRICS.values()) - counters.keys():
            raise RuntimeError(f"{workload}: compiled symbol {symbol}, NCU row {counters}")
        key = binary, symbol
        if key not in processed:
            if binary not in tables_by_binary:
                tables_by_binary[binary] = instruction_tables(directory / f"{binary}.cubin")
            table = tables_by_binary[binary][symbol]
            count = sum(bool(INSTRUCTION.match(line)) for line in table.splitlines())
            occupied = [int(match[1]) for match in OCCUPANCY.finditer(table)]
            if not count or not occupied:
                raise RuntimeError(f"{workload}: missing disassembly or register annotations")
            processed[key] = count
            print(f"D03-SASS BEGIN binary={binary} symbol={symbol}\n{table}"
                  f"D03-SASS END binary={binary} symbol={symbol}", flush=True)
        print(f"D03-SCOPE {workload} {json.dumps(launch)} {json.dumps(counters)}", flush=True)
        summaries.append(f"{workload} bin={binary[:12]} insn={processed[key]} "
                         f"regs={counters['regs']} local={counters['local_ld']}/"
                         f"{counters['local_st']}")
    print(f"D03 seed_sha256={SEED_SHA256} shared_seed_gate_image=yes")
    print("\n".join(summaries))


def main():
    if sha256((ROOT / "kernel.py").read_bytes()).hexdigest() != SEED_SHA256:
        raise RuntimeError("kernel.py differs from the D0.3 seed")
    if sys.argv[1:2] == ["--profile"]:
        profile_seed(Path(sys.argv[2]))
        return
    with TemporaryDirectory(prefix=".d03-", dir=ROOT) as directory:
        collect(Path(directory))
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
