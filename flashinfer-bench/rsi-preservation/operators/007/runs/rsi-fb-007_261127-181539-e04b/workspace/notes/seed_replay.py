"""Replay the shipped DPS seed through the frozen card's correctness judge."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
PRIORITY = ("wl17", "wl38", "wl39", "wl24", "wl40")
SEED_SHA256 = "425efe2541b63d7b2850bb5b058284af70b0993006d3a4043b830f18ee81345a"
RESULT = "SEED_RESULT "


def expected_launch(m, sm_count):
    if m == 1:
        return "gemv", (1024,)
    if m <= 16:
        return "thin", (1, 256)
    if m <= 128:
        tm = min(64, 1 << (m - 1).bit_length())
        return "swapped", (min(((m + tm - 1) // tm) * 64, sm_count),)
    if m <= 256:
        return "swapped", (min(((m + 63) // 64) * 32, sm_count),)
    return "segmented", (min(((m + 127) // 128) * 16, sm_count),)


class LaunchRecorder:
    def __init__(self, target, path, launches):
        self.target = target
        self.path = path
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            path = self.path
            if path == "persistent":
                path = "swapped" if args[10] else "segmented" if args[13] else "direct"
            reading = {"path": path, "grid": tuple(grid)}
            self.launches.append(reading)
            compiled = self.target[grid](*args, **kwargs)
            metadata = compiled.metadata
            shared = metadata.shared
            registers = compiled.n_regs
            warps = metadata.num_warps
            tmem = getattr(metadata, "tmem_size", None) or 0
            registers_per_warp = ((registers * 32 + 255) // 256) * 256
            resident = min(32, 64 // warps, 65536 // max(1, registers_per_warp * warps),
                           (228 * 1024) // max(1, shared), 512 // max(1, tmem))
            reading.update(shared=shared, regs=registers, warps=warps, tmem=tmem,
                           resident_limit=resident, target=str(metadata.target.arch))
            return compiled

        return launch


def work(names):
    from types import SimpleNamespace

    import torch
    import kernel
    import leaderboard as card

    problem = card.load_problem()
    views = {view["_wl_name"]: view for view in card.workload_views(problem)}
    if names == ["rest"]:
        names = [name for name in views if name not in PRIORITY]
    device = torch.device("cuda")
    get_properties = torch.cuda.get_device_properties
    real_sms = get_properties(device).multi_processor_count
    override = os.environ.get("FK_TARGET_SMS")
    # The probe always models the grading grid on the development GPU.
    effective_sms = min(real_sms, int(override) if override else 148)
    if effective_sms < 1:
        raise ValueError("FK_TARGET_SMS must be positive")
    print(f"FACT build_cc={torch.cuda.get_device_capability(device)} physical_sms={real_sms} "
          f"effective_sms={effective_sms} FK_TARGET_SMS={override}", flush=True)
    os.environ.setdefault("RSI_B200_MEMORY_CAP_BYTES", "180000000000")
    card._apply_b200_memory_cap()

    launches = []
    original = {"_gemv": kernel._gemv, "_thin_gemm": kernel._thin_gemm,
                "_matmul": kernel._matmul, "_strided_gemm": kernel._strided_gemm}
    paths = ("gemv", "thin", "persistent", "strided")
    for (attr, target), path in zip(original.items(), paths):
        setattr(kernel, attr, LaunchRecorder(target, path, launches))

    # Scope the scheduling stand-in to the seed. The card and Triton see the real device.
    kernel.torch = SimpleNamespace(cuda=SimpleNamespace(
        get_device_properties=lambda _: SimpleNamespace(multi_processor_count=effective_sms)))
    for name in names:
        view = views[name]
        m = view["workload"]["axes"]["M"]
        launches.clear()
        print(f"FACT start smoke {name} M={m}", flush=True)
        a, b = card.gen_inputs(view, device)
        c, = card.allocate_outputs(view, device)
        if name in PRIORITY:
            c.fill_(float("nan"))
        try:
            kernel.run(a, b, c)
            torch.cuda.synchronize(device)
        except Exception:
            print(f"FACT failed smoke {name} selected={launches}", flush=True)
            raise
        count = len(launches)
        reading = launches[0] if count == 1 else {}
        expected = expected_launch(m, effective_sms)
        unwritten = torch.isnan(c).sum().item() if name in PRIORITY else None
        ok = (count == 1 and (reading["path"], reading["grid"]) == expected
              and reading["shared"] <= 227 * 1024 and reading["regs"] <= 255
              and 0 < reading["warps"] <= 32 and reading["tmem"] <= 512
              and reading["resident_limit"] >= 1 and unwritten in (None, 0))
        print(RESULT + json.dumps({**reading, "phase": "smoke", "name": name, "m": m,
                                  "complete": True, "count": count, "unwritten": unwritten,
                                  "real_sms": real_sms, "effective_sms": effective_sms,
                                  "override": override,
                                  "pass": ok}), flush=True)
        del a, b, c

    for attr, target in original.items():
        setattr(kernel, attr, target)

    def synchronized_run(*args):
        kernel.run(*args)
        torch.cuda.synchronize(device)

    for name in names:
        print(f"FACT start judge {name}", flush=True)
        verdict, _ = card._correctness(views[name], synchronized_run, problem["dps"], device)
        print(RESULT + json.dumps({"phase": "judge", "name": name, "pass": verdict["pass"],
                                  "status": verdict["status"], "max_abs": verdict["max_abs"],
                                  "matched_ratio": verdict["matched_ratio"],
                                  "error": verdict.get("error")}), flush=True)


def replay():
    source_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if source_hash != SEED_SHA256:
        raise RuntimeError(f"Expected the shipped seed, found {source_hash}")
    problem = json.loads((ROOT / "eval" / "leaderboard" / "problem.json").read_text())
    names = [row["name"] for row in problem["group"]]
    smoke, judged, errors = {}, {}, {}
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = str(ROOT / "notes" / ".seed-replay-cache")
    for batch in (*PRIORITY, "rest"):
        with subprocess.Popen([sys.executable, "-B", __file__, "--worker", batch], cwd=ROOT,
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as child:
            try:
                output, _ = child.communicate(timeout=90 if batch == "rest" else 45)
            except subprocess.TimeoutExpired:
                child.kill()
                output, _ = child.communicate()
                print(f"FACT {batch} worker timed out")
        print(output, end="", flush=True)
        for line in output.splitlines():
            if line.startswith(RESULT):
                row = json.loads(line[len(RESULT):])
                readings = smoke if row["phase"] == "smoke" else judged
                readings[row["name"]] = row
        if child.returncode:
            starts = [line for line in output.splitlines() if line.startswith("FACT start")]
            last_line = (output.strip().splitlines() or ["no output"])[-1]
            detail = " | ".join(starts[-1:] + [last_line[:180]])
            errors[batch] = f"exit={child.returncode} {detail}"

    print(f"FACT seed_sha256={source_hash}")
    for name in PRIORITY:
        s, j = smoke.get(name, {}), judged.get(name, {})
        print(f"FACT {name} path={s.get('path')} grid={s.get('grid')} "
              f"sync={s.get('complete', False)} unwritten={s.get('unwritten')} "
              f"judge={j.get('status', 'missing')} error={str(j.get('error') or '')[:100]}")
    resources = sorted({(r["path"], r["shared"], r["regs"], r["warps"], r["tmem"],
                         r["resident_limit"]) for r in smoke.values() if "path" in r})
    print(f"FACT resources(path,shared_bytes,regs,warps,TMEM_cols,resident_limit)={resources}")
    caps = {(r["target"], r["real_sms"], r["effective_sms"], r["override"])
            for r in smoke.values() if "target" in r}
    print(f"FACT caps(target,physical,effective,override)={sorted(caps)}")
    for batch, error in errors.items():
        print(f"FACT {batch} {error}")
    failed = [name for name in names if name in judged and not judged[name]["pass"]]
    missing = [name for name in names if name not in judged]
    print(f"FACT judged={len(judged)}/{len(names)} failed={failed} missing={missing}")
    if smoke:
        smoke_status = "PASS" if all(smoke.get(name, {}).get("pass") for name in names) else "FAIL"
        print(f"PROBE {smoke_status} max_diff=n/a synchronized_launch_and_destination_coverage")
    if not missing:
        status = "PASS" if not failed and not errors else "FAIL"
        diff = max(row["max_abs"] for row in judged.values())
        print(f"PROBE {status} max_diff={diff} frozen_card_numerical_correctness")
    elif smoke:
        print("PROBE FAIL max_diff=n/a incomplete_frozen_card_judge")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        work(sys.argv[2:])
    else:
        replay()
