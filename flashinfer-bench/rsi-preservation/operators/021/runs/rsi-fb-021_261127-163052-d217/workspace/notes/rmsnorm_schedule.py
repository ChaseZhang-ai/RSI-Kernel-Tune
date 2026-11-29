"""Check the seeded RMSNorm schedule and live ranges on the locked runner."""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"seed": ROOT / "prior/submission.py", "candidate": ROOT / "kernel.py"}
SEED_SHA256 = "97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3"
PRIORITY = {"wl10", "wl11", "wl13"}

# Use real shapes where the card exercises the path.
CASES = {
    (1, True): "wl13",
    (1, False): 5,
    (2, True): "wl4",
    (2, False): 513,
    (3, True): 4128,
    (3, False): "wl11",
    (4, True): "wl10",
    (4, False): 131073,
}
TIERS = {1: (4, 2, 16), 2: (8, 4, 16), 3: (32, 2, 8), 4: (16, 4, 8)}

# The first two tiers share the same SASS schedule. R marks a reciprocal
# square root. X and W mark the activation and weight loads in the M0 ledger.
WINDOWS = {
    (1, True): "X:00c0>0180 X:0120>0250 W:0160>0520 R:0500>0510 W:0610>0700",
    (1, False): "X:0130>0220 X:01b0>02e0 W:01e0>05b0 R:0590>05a0 W:06a0>0780",
    (3, True): (
        "X:00c0>0120 X:00d0>0150 X:00e0>0380 W:0110>0720 X:0490>0b70 "
        "R:04d0>0540 R:0500>05f0 X:0610>0ce0 X:09b0>0fb0 R:09d0>09e0 "
        "X:0c20>1280 X:0c40>14f0 R:0f70>0fc0 R:0fa0>1020 R:1270>12c0 "
        "R:14e0>1520 R:1740>1810"
    ),
    (3, False): (
        "X:01b0>02c0 W:01e0>05b0 X:0230>08c0 X:0290>0ba0 X:04c0>0ba0 "
        "X:0550>0ba0 R:0560>05c0 X:0610>11d0 X:0700>1510 X:0890>11d0 "
        "R:0a90>0aa0 R:1150>11a0 R:1170>11c0 R:1190>1220 R:14f0>1530 "
        "R:17a0>1820 R:1a70>1b40"
    ),
    (4, True): "X:00c0>0110 X:00d0>0150 W:0100>0440 R:04c0>0500 R:04f0>0590",
    (4, False): "X:0120>01d0 W:0150>02d0 X:01c0>0580 R:0420>0430 R:07d0>07e0",
}
# Inclusive PC ranges and maximum GPR words from the milestone.
SEGMENTS = {
    (1, True): ((0x0000, 0x0170, 21), (0x0180, 0x0500, 30), (0x0510, 0x0880, 31)),
    (1, False): ((0x0000, 0x0210, 23), (0x0220, 0x0590, 30), (0x05A0, 0x0920, 29)),
    (3, True): (
        (0x0000, 0x0110, 29), (0x0120, 0x0C60, 49),
        (0x0C70, 0x1740, 54), (0x1750, 0x1BE0, 53),
    ),
    (3, False): (
        (0x0000, 0x02B0, 45), (0x02C0, 0x0C60, 63),
        (0x0C70, 0x1A70, 70), (0x1A80, 0x1F90, 69),
    ),
    (4, True): ((0x0000, 0x0100, 19), (0x0110, 0x04F0, 28), (0x0500, 0x0860, 26)),
    (4, False): ((0x0000, 0x01C0, 23), (0x01D0, 0x0690, 27), (0x06A0, 0x0940, 22)),
}

INSTRUCTION = re.compile(
    r"^\s*/\*(?P<pc>[0-9a-f]+)\*/\s+(?P<op>[^;\n]+);"
    r"\s*/\*\s*0x(?P<low>[0-9a-f]+)\s*\*/[^\n]*\n"
    r"\s*/\*\s*0x(?P<high>[0-9a-f]+)\s*\*/\s*//"
    r"\s*\|\s*(?P<gpr>\d*)\s*\|\s*(?P<pred>\d*)\s*\|\s*(?P<ugpr>\d*)\s*\|",
    re.MULTILINE,
)


class Instruction(NamedTuple):
    pc: int
    op: str
    low: int
    high: int
    live: tuple

    @property
    def write_barrier(self):
        return (self.high >> 46) & 7

    @property
    def wait_mask(self):
        return (self.high >> 52) & 63


def disassemble(cubin):
    listing = subprocess.check_output(
        ["nvdisasm", "-c", "-lrm", "count", "-hex", str(cubin)], text=True,
    )
    cubin.with_suffix(".sass").write_text(listing)
    code = [
        Instruction(
            int(match["pc"], 16), " ".join(match["op"].split()),
            int(match["low"], 16), int(match["high"], 16),
            tuple(int(match[name] or 0) for name in ("gpr", "pred", "ugpr")),
        )
        for match in INSTRUCTION.finditer(listing)
    ]
    if len(code) != len(re.findall(r"^\s*/\*[0-9a-f]+\*/", listing, re.MULTILINE)):
        raise ValueError(f"incomplete nvdisasm parsing for {cubin.name}")
    if not code or any(instruction.pc != i * 16 for i, instruction in enumerate(code)):
        raise ValueError(f"missing or noncontiguous instructions for {cubin.name}")
    return code


def check_schedule(code, tier, full):
    key = (1 if tier == 2 else tier, full)
    expected = {}
    for window in WINDOWS[key].split():
        role, addresses = window.split(":")
        producer, waiter = (int(pc, 16) for pc in addresses.split(">"))
        expected[producer] = (role, waiter)

    issued = set()
    for i, inst in enumerate(code):
        opcode = inst.op.split()[1 if inst.op.startswith("@") else 0]
        if not (opcode.startswith("LDG.") or opcode == "MUFU.RSQ"):
            continue
        role, expected_wait = expected.get(inst.pc, ("?", -1))
        if role == "?" or (role == "R") != (opcode == "MUFU.RSQ"):
            raise ValueError(f"unexpected {opcode} at {inst.pc:04x}")
        if inst.write_barrier >= 6:
            raise ValueError(f"no producer scoreboard barrier at {inst.pc:04x}")
        wait_bit = 1 << inst.write_barrier
        waiter = next((op for op in code[i + 1:] if op.wait_mask & wait_bit), None)
        if waiter is None or waiter.pc != expected_wait:
            actual = "none" if waiter is None else f"{waiter.pc:04x}"
            raise ValueError(f"{role} at {inst.pc:04x} waits at {actual}, expected {expected_wait:04x}")
        print(f"  {role} {inst.pc:04x} {inst.op} -> {waiter.pc:04x} {waiter.op} "
              f"(barrier {inst.write_barrier})", flush=True)
        issued.add(inst.pc)
    if missing := expected.keys() - issued:
        raise ValueError(f"missing producers {[f'{pc:04x}' for pc in sorted(missing)]}")

    peaks = []
    for start, end, cap in SEGMENTS[key]:
        segment = code[start // 16:end // 16 + 1]
        if not segment or segment[-1].pc != end:
            raise ValueError(f"incomplete segment {start:04x}-{end:04x}")
        gpr, pred, ugpr = map(max, zip(*(op.live for op in segment)))
        print(f"  {start:04x}-{end:04x} peak GPR={gpr}/{cap} PRED={pred} UGPR={ugpr}",
              flush=True)
        if gpr > cap:
            raise ValueError(f"segment {start:04x}-{end:04x} uses {gpr} GPR words, cap {cap}")
        peaks.append(f"{gpr}/{cap}")
    return ",".join(peaks)


def launch_and_capture(module, inputs, batch, config, label):
    import torch

    expected_rows, expected_warps, expected_vector, expected_full = config
    expected = (
        ((batch + expected_rows - 1) // expected_rows,),
        batch, expected_rows, expected_warps, expected_vector, expected_full, expected_warps,
    )
    run_kernel = module._rmsnorm.run
    captured = []
    stage = "lowering"

    def capture(x, w, y, size, rows, warps, vector, full, *, grid, warmup, **options):
        actual = (grid, size, rows, warps, vector, full, options.get("num_warps"))
        print(f"{label} {stage} dispatch={actual}", flush=True)
        if actual != expected:
            raise ValueError(f"expected dispatch {expected}, got {actual}")
        compiled = run_kernel(
            x, w, y, size, rows, warps, vector, full,
            grid=grid, warmup=(stage == "lowering"), **options,
        )
        compiled = compiled.result() if hasattr(compiled, "result") else compiled
        if compiled is None:
            raise RuntimeError("Triton returned no binary")
        captured.append(compiled)
        return compiled

    try:
        with patch.object(module._rmsnorm, "run", capture):
            module.run(*inputs)
            if len(captured) != 1:
                raise RuntimeError(f"expected one lowered kernel, got {len(captured)}")
            print(f"{label} lowering=PASS", flush=True)
            stage = "launch+sync"
            module.run(*inputs)
            torch.cuda.synchronize(inputs[0].device)
            print(f"{label} launch+sync=PASS", flush=True)
    except Exception:
        outcome = "lowering=FAIL launch+sync=unrun" if stage == "lowering" else "launch+sync=FAIL"
        print(f"{label} {outcome}", flush=True)
        raise

    if len(captured) != 2 or captured[0].asm["cubin"] != captured[1].asm["cubin"]:
        raise RuntimeError("launch did not use the checked specialization")
    compiled = captured[1]
    if compiled.n_spills != 0 or compiled.metadata.shared != 0:
        raise ValueError(f"spills={compiled.n_spills} shared={compiled.metadata.shared}")
    return compiled


def run_paths(keys):
    import torch
    import triton

    modules = {}
    for role, path in SOURCES.items():
        spec = importlib.util.spec_from_file_location(f"schedule_{role}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[role] = module

    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    workloads = {case["name"]: case["workload"] for case in card["group"]}
    device = torch.device("cuda", torch.cuda.current_device())
    cc = ".".join(map(str, torch.cuda.get_device_capability(device)))
    print(f"device={torch.cuda.get_device_name(device)} cc={cc} triton={triton.__version__}", flush=True)
    failed = False
    for tier, full in keys:
        case = CASES[tier, full]
        workload = workloads.get(case)
        batch = case if workload is None else workload["axes"]["batch_size"]
        uuid = "off-card" if workload is None else workload["uuid"]
        tag = f"T{tier}/{'full' if full else 'masked'}"
        label = f"{tag} {case} {uuid} B={batch} cc={cc}"
        try:
            activations = torch.zeros((batch, 128), dtype=torch.bfloat16, device=device)
            weight = torch.ones((128,), dtype=torch.bfloat16, device=device)
            inputs = activations, weight, torch.empty_like(activations)
            torch.cuda.synchronize(device)
            listings = {}
            work = Path(os.environ["TMPDIR"])
            for role, module in modules.items():
                compiled = launch_and_capture(
                    module, inputs, batch, (*TIERS[tier], full), f"{role} {label}",
                )
                binary = compiled.asm["cubin"]
                print(f"{role} {label} cubin_sha256={hashlib.sha256(binary).hexdigest()} "
                      f"regs={compiled.n_regs} spills={compiled.n_spills} shared={compiled.metadata.shared}",
                      flush=True)
                cubin = work / f"{role}-t{tier}-{int(full)}.cubin"
                cubin.write_bytes(binary)
                listings[role] = disassemble(cubin)

            for seed, candidate in zip_longest(listings["seed"], listings["candidate"]):
                if seed != candidate:
                    raise ValueError(f"first SASS/liveness difference: seed={seed} candidate={candidate}")
            peaks = check_schedule(listings["candidate"], tier, full)
            print(f"{tag} case={case} SASS identical, GPR peaks/caps={peaks}, zero spills", flush=True)
        except Exception as exc:
            print(f"{label} FAIL {type(exc).__name__}: {exc}", flush=True)
            failed = True
    return int(failed)


def main():
    clocks = os.environ.get("LB_CLOCK_STATE", "unreported")
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("FK_JOB_ID", "runner-log")
    print(f"job={job} clocks={clocks}", flush=True)
    if not clocks.startswith("locked "):
        print("PROBE FAIL max_diff=n/a")
        return

    for role, path in SOURCES.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{role} source_sha256={digest}", flush=True)
        if role == "seed" and digest != SEED_SHA256:
            print("Unexpected seed SHA-256", flush=True)
            print("PROBE FAIL max_diff=n/a")
            return
    priority = [(key,) for key, case in CASES.items() if case in PRIORITY]
    others = tuple(key for key, case in CASES.items() if case not in PRIORITY)
    passed = 0
    with TemporaryDirectory(prefix=".rmsnorm-schedule-", dir=ROOT / "notes") as scratch:
        env = dict(os.environ, TMPDIR=scratch, TRITON_CACHE_DIR=f"{scratch}/cache",
                   TRITON_ALWAYS_COMPILE="1", PYTHONDONTWRITEBYTECODE="1")
        for group in [others, *priority]:
            args = [f"{tier},{int(full)}" for tier, full in group]
            result = subprocess.run([sys.executable, "-B", __file__, *args], env=env)
            if result.returncode == 0:
                passed += len(group)
            else:
                print(f"paths={','.join(args)} child_exit={result.returncode}", flush=True)
    print(f"job={job} clocks={clocks} checked_paths={passed}/{len(CASES)}", flush=True)
    print(f"PROBE {'PASS' if passed == len(CASES) else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        paths = [(int(tier), full == "1") for tier, full in (arg.split(",") for arg in sys.argv[1:])]
        sys.exit(run_paths(paths))
    main()
