"""Measure the executed SASS families for the current RMSNorm CTA exchange."""

import csv
from pathlib import Path
import re
import subprocess
import sys


CASES = (
    ("wl0-split", 7, "_split_row"),
    ("wl1-split", 1, "_split_row"),
    ("wl2-single", 32, "_aligned_rows"),
    ("wl3-split", 18, "_split_row"),
    ("wl4-pair", 539, "_aligned_rows"),
    ("wl5-packed", 14521, "_exact_rows"),
    ("wl6-packed", 11949, "_exact_rows"),
    ("wl7-split", 64, "_split_row"),
    ("strided", 7, "_strided_row"),
)
OPCODE = re.compile(r"\b(?:STS|LDS)(?:\.[A-Z0-9_]+)*\b")
METRIC = "thread_inst_executed_true"
METRIC_LABEL = "Predicated-On Thread Instructions Executed"


def launch(rows, strided):
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kernel import run

    width = 1536
    step = 2 if strided else 1
    options = {"dtype": torch.bfloat16, "device": "cuda"}
    x = torch.ones((rows, width * step), **options)[:, ::step]
    w = torch.ones(width * step, **options)[::step]
    y = torch.empty_like(x) if not strided else torch.empty_strided(
        (rows, width), (width * step, step), **options
    )

    run(x, w, y)
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        run(x, w, y)
        torch.cuda.synchronize()


def opcode_counts(report):
    metric_column = None
    counts = {}
    for row in csv.reader(report.splitlines()):
        fields = tuple(field.strip() for field in row)
        for header in (METRIC, METRIC_LABEL):
            if header in fields:
                metric_column = fields.index(header)
                break
        if metric_column is None or metric_column >= len(fields):
            continue
        for field in fields:
            instruction = OPCODE.search(field)
            if instruction is None:
                continue
            value = fields[metric_column].replace(",", "")
            if not value.isdecimal():
                raise ValueError(f"invalid executed instruction count {value!r} for {field!r}")
            opcode = instruction.group(0)
            counts[opcode] = counts.get(opcode, 0) + int(value)
            break
    if metric_column is None:
        raise ValueError(f"missing source metric {METRIC}")
    return {opcode: count for opcode, count in counts.items() if count > 0}


def profile(name, rows, kernel):
    command = [
        "ncu", "--clock-control", "none", "--profile-from-start", "off",
        "--launch-count", "1", "--kernel-name", kernel,
        "--metrics", METRIC, "--page", "source", "--print-source", "sass", "--csv",
        sys.executable, str(Path(__file__).resolve()), "--launch", str(rows),
    ]
    if name == "strided":
        command.append("--strided")
    result = subprocess.run(command, capture_output=True, text=True)
    try:
        result.check_returncode()
        return opcode_counts(result.stdout)
    except (subprocess.CalledProcessError, ValueError):
        print(f"{name} Nsight Compute output:\n{result.stdout[-6000:]}\n{result.stderr}")
        raise


def main():
    results = [(name, profile(name, rows, kernel)) for name, rows, kernel in CASES]
    for name, counts in results:
        print(f"{name}: {METRIC}={counts}")
        verdict = "PASS" if set(counts) == {"STS", "LDS"} else "FAIL"
        print(f"PROBE {verdict} max_diff=n/a")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--launch":
        launch(int(sys.argv[2]), "--strided" in sys.argv[3:])
    else:
        main()
