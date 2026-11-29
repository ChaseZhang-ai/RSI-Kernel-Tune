"""Localize the reported B200 coverage failures on the unchanged delivery tree."""

import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

SOURCE = "6531930482d53c70352de29327599d5e449f624e25e4768e46d1f2ccfeea7a4c"
FIRST = "wl1"
FAILED = "wl1 wl9 wl27 wl28 wl42 wl0 wl17 wl21 wl38 wl44".split()
STAGES = {
    "_decode": (5, 6),
    "_chunked": (5, 6),
    "_chunked_merge": (3, 4),
}


def diagnostic(names, *, check_writes):
    import torch

    import kernel
    from eval import leaderboard as card

    card._apply_b200_memory_cap()
    current_workload = None

    class Stage:
        def __init__(self, name):
            self.name = name
            self.fn = getattr(kernel, name)

        def __getitem__(self, grid):
            def launch(*args, **options):
                out_arg, lse_arg = STAGES[self.name]
                out, lse = args[out_arg], args[lse_arg]
                if check_writes:
                    out.fill_(float("nan"))
                    lse.fill_(float("nan"))
                print(f"{current_workload} {self.name} compile grid={grid} "
                      f"block={32 * options['num_warps']} stages={options['num_stages']}", flush=True)
                self.fn.run(*args, grid=grid, warmup=True, **options)
                print(f"{current_workload} {self.name} launch", flush=True)
                self.fn[grid](*args, **options)
                torch.cuda.synchronize()
                print(f"{current_workload} {self.name} synchronized", flush=True)
                if check_writes:
                    assert torch.isfinite(out).all().item(), (current_workload, self.name, "vector write")
                    assert (lse < float("inf")).all().item(), (current_workload, self.name, "LSE write")
                    print(f"{current_workload} {self.name} initialized both destinations", flush=True)

            return launch

    for name in STAGES:
        setattr(kernel, name, Stage(name))

    print(f"diagnostic cc={torch.cuda.get_device_capability()}", flush=True)
    for current_workload in names:
        problem = card.load_problem()
        card.apply_workload_scope(problem, {card.WORKLOAD_SCOPE_ENV: current_workload})
        axes = problem["workload"]["axes"]
        print(f"{current_workload} {problem['workload']['uuid']} axes={axes}", flush=True)
        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        inputs = card.gen_inputs(problem, "cuda")
        outputs = card.allocate_outputs(problem, "cuda")
        torch.cuda.synchronize()
        kernel.run(*inputs, *outputs)


def memcheck(env):
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
         sys.executable, __file__, "--memcheck-child"],
        cwd=ROOT, env=dict(env, PYTORCH_NO_CUDA_MEMORY_CACHING="1"),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    lines = result.stdout.splitlines()
    for line in lines:
        if not line.startswith("========="):
            print(line)
    for index, line in enumerate(lines):
        if line.startswith("=========") and re.search(r"Invalid |CUDA error|Hardware exception", line):
            for detail in lines[index:]:
                if detail.strip() == "=========" or not detail.startswith("========="):
                    break
                print(detail)
            break
    summaries = [line for line in lines if "ERROR SUMMARY:" in line]
    print("\n".join(summaries) if summaries else result.stdout, flush=True)
    assert result.returncode == 0 and summaries, f"memcheck rc={result.returncode}"
    assert all(re.search(r"ERROR SUMMARY: 0 errors\b", line) for line in summaries), summaries
    assert any(f"{FIRST} _decode synchronized" in line for line in lines), "producer did not synchronize"


def timed_card(env):
    command = [sys.executable, "-u", "eval/bench.py", "--mode", "all"]
    env = dict(env, TRITON_CACHE_DIR=str(ROOT / "notes" / ".d04-card-cache"))
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as process:
        report = []
        for line in process.stdout:
            if report or line.strip() == "=== JSON ===":
                report.append(line)
            else:
                print(line, end="", flush=True)
        assert process.wait() == 0, "timed card process failed"
    assert report, "timed card did not emit a result"
    result = json.loads("".join(report[1:]))
    verdict = result["correctness"]
    assert verdict["pass"], (verdict["status"], verdict.get("error"))
    workloads = result["performance"]["workloads"]
    assert {workload["name"] for workload in workloads} == {f"wl{i}" for i in range(48)}
    for workload in workloads:
        elapsed = workload["device_median_ms"]
        assert elapsed is not None and math.isfinite(elapsed) and elapsed > 0, workload["name"]
    return verdict["max_abs"]


def main():
    actual = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert actual == SOURCE, actual
    print(f"delivery_source={actual} clock={os.environ.get('LB_CLOCK_STATE')}", flush=True)
    campaign = json.loads((ROOT / "prior" / "B200_CAMPAIGN.json").read_text())
    for trial in campaign["previous_official_b200_evaluations"]:
        if trial["id"] in (107414, 107454):
            print(f"B200 historical_submission={trial['id']} source={trial['source_sha256']} "
                  f"timed={trial['timed']}/{trial['expected']}", flush=True)
    env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0", PYTHONDONTWRITEBYTECODE="1",
               TRITON_CACHE_DIR=str(ROOT / "notes" / ".d04-stage-cache"))
    env.pop("FK_LB_WORKLOAD_SCOPE", None)
    memcheck(env)
    subprocess.run([sys.executable, "-u", __file__, "--stage-child"], cwd=ROOT, env=env, check=True)
    max_diff = timed_card(env)
    assert math.isfinite(max_diff) and 0 <= max_diff <= 1e3, max_diff
    print(f"PROBE PASS max_diff={max_diff}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--memcheck-child"]:
        diagnostic([FIRST], check_writes=False)
    elif sys.argv[1:] == ["--stage-child"]:
        diagnostic(FAILED, check_writes=True)
    else:
        try:
            main()
        except (AssertionError, OSError, subprocess.SubprocessError, ValueError) as error:
            print(f"D0.4 {type(error).__name__}: {error}", flush=True)
            print("PROBE FAIL max_diff=n/a", flush=True)
