"""Replay scoped launches without running the numerical judge."""

from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"107430": ROOT / "prior/submission.py", "candidate": ROOT / "kernel.py"}
SEED_DIGEST = "2da948b553f63006009e383e4338e6092f64640ca9486845f37a94a5dfe36a54"
CASES = (
    ("107430", "wl19", "_staged"),
    ("candidate", "wl19", "_stream"),
    ("candidate", "wl0", None),
    ("candidate", "wl9", None),
    ("candidate", "wl12", None),
)


def launch(source_name, workload):
    import random

    sys.path.insert(0, str(ROOT / "eval"))
    import leaderboard as card
    import torch
    from triton import knobs

    stage = "import"
    try:
        entry = card.load_entry(SOURCES[source_name], "run")
        stage = "input_setup"
        problem = card.load_problem(ROOT / "eval/leaderboard/problem.json")
        card.apply_workload_scope(problem, {card.WORKLOAD_SCOPE_ENV: workload})
        device = torch.device("cuda:0")
        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            args = card.gen_inputs(problem, device) + card.allocate_outputs(problem, device)
            stream.synchronize()
            shapes = [tuple(t.shape) for t in args]
            strides = [t.stride() for t in args]
            alignment = [t.data_ptr() % 16 for t in args]
            print(f"FACT {source_name}/{workload} cc={torch.cuda.get_device_capability(device)} "
                  f"shapes={shapes} strides={strides} dtype={args[0].dtype} mod16={alignment}",
                  flush=True)

            def mark(next_stage):
                nonlocal stage
                stage = next_stage
                print(f"STAGE {stage}", flush=True)

            def module_loaded(_module, _function, name, _metadata, _hash):
                print(f"FACT {source_name}/{workload} route={name}", flush=True)
                mark("launch")

            knobs.runtime.jit_post_compile_hook = lambda **_: mark("module_load")
            knobs.runtime.kernel_load_end_hook.add(module_loaded)
            mark("build")
            entry(*args)
            mark("stream_sync")
            stream.synchronize()
            mark("complete")
    except Exception as error:
        message = " ".join(str(error).split())
        print(f"FACT {source_name}/{workload} failed={stage} "
              f"{type(error).__name__} {message[-400:]}", flush=True)
        return 1
    return 0


def run_cases():
    if sha256(SOURCES["107430"].read_bytes()).hexdigest() != SEED_DIGEST:
        raise RuntimeError("Archived source digest does not match submission 107430")
    for label, source in SOURCES.items():
        print(f"FACT source={label} sha256={sha256(source.read_bytes()).hexdigest()}")
    print("FACT submission=107834 archived_export=unavailable controls=wl0,wl9")

    cache = ROOT / "notes/.d0_2_cache"
    cache.mkdir(exist_ok=True)
    env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0", TRITON_HOME=str(cache),
               TRITON_CACHE_DIR=str(cache / "triton"), XDG_CACHE_HOME=str(cache),
               TMPDIR=str(cache), CUDA_CACHE_DISABLE="1", PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("FK_TARGET_SMS", "148")

    for source, workload, sanitize_kernel in CASES:
        command = [sys.executable, "-B", str(Path(__file__).resolve()), source, workload]
        if sanitize_kernel is not None:
            command[:0] = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "99",
                           "--kernel-name", f"kns={sanitize_kernel}"]
        try:
            job = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, timeout=60)
            lines = job.stdout.splitlines()
            complete = job.returncode == 0 and "STAGE complete" in lines
        except subprocess.TimeoutExpired as error:
            lines = (error.stdout or b"").decode(errors="replace").splitlines()
            complete = False
            print(f"FACT {source}/{workload} timeout")

        for line in lines:
            if line.startswith("FACT "):
                print(line)
        stages = [line.removeprefix("STAGE ") for line in lines if line.startswith("STAGE ")]
        print(f"FACT {source}/{workload} stages={','.join(stages)}")
        fault = next((i for i, line in enumerate(lines) if "Invalid __" in line), None)
        if fault is not None:
            for line in lines[fault:fault + 8]:
                if line.strip() == "=========" or "ERROR SUMMARY" in line:
                    break
                print(line)
        for line in lines:
            if "ERROR SUMMARY" in line:
                print(line)
        if not complete and not stages:
            print("\n".join(lines[-5:]))
        print(f"PROBE {'PASS' if complete else 'FAIL'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        raise SystemExit(launch(*sys.argv[1:]))
    run_cases()
