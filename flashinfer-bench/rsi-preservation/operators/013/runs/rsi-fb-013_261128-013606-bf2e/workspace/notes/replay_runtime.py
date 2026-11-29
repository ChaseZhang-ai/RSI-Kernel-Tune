"""Replay submission 107707's runtime-error workloads and matched controls.

Submission 107707 scored 0.814879 with 44/48 workloads timed. Submission
107804 scored 0.782132 with 43/48 timed and also reported wl12 as a runtime
error. This probe uses the frozen card and reports runtime stages only.
"""

import argparse
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SEED = "0164ff2db94fef7ccf7de8616c7d8e5b60b2af2e9f9e7256f43a3a5e7a39342c"
PAIRS = (
    ("7e5dca40-aa7a-4128-ba16-359c7218a5e7", "62aad293-0e5f-440f-84b5-f2de59b14f6f"),
    ("cc152036-c9f2-4286-a344-0a6b309e3d31", "2f08e877-5dff-443b-b146-0c7c2b9d5e1e"),
    ("27b811f9-0d50-4dc0-8e92-e439bb170357", "d4415ca7-5414-4780-8623-5723e298054e"),
    ("817a4061-fb48-41ff-8bf2-aed83ac93bf1", "e165c254-4e5d-4e4d-8ad6-1f759743932b"),
)


def fact(event, **fields):
    print(event, json.dumps(fields, default=str), file=sys.stderr, flush=True)


def layout(tensor):
    return [list(tensor.shape), list(tensor.stride()), str(tensor.dtype),
            tensor.storage_offset(), tensor.data_ptr() % 256]


class RuntimeTrace:
    def __init__(self):
        self.stage = "setup"
        self.last = "none"
        self.sequence = []
        self.match_count = 0
        self.timing = False

    def correctness(self, check, problem, impl, dps, device):
        import torch
        from triton.runtime.jit import JITFunction

        launch = JITFunction.run
        first = True

        def traced_launch(jit, *args, **kwargs):
            self.stage = f"{jit.__name__} JIT/launch"
            compiled = launch(jit, *args, **kwargs)
            self.stage = f"{jit.__name__} synchronize"
            torch.cuda.synchronize(device)
            self.last = self.stage
            metadata = compiled.metadata
            fact("LAUNCH", kernel=jit.__name__, grid=kwargs["grid"],
                 warps=metadata.num_warps, stages=metadata.num_stages,
                 registers=compiled.n_regs, spills=compiled.n_spills,
                 shared=metadata.shared, tmem=getattr(metadata, "tmem_size", None))
            return compiled

        def traced_impl(*args):
            nonlocal first
            if not first:
                return impl(*args)
            first = False
            self.stage = "first solution call"
            names = [*problem["definition"]["inputs"], *problem["definition"]["outputs"]]
            fact("LAYOUT", stream=torch.cuda.current_stream(device).cuda_stream,
                 tensors={name: layout(arg) for name, arg in zip(names, args)
                          if isinstance(arg, torch.Tensor)})
            with patch.object(JITFunction, "run", traced_launch):
                result = impl(*args)
            self.stage = "correctness judge"
            return result

        self.stage = "correctness input setup"
        verdict, sets = check(problem, traced_impl, dps, device)
        if verdict["pass"]:
            self.last = "correctness judge"
        return verdict, sets

    def instrument_timer(self, module, collector_name, selector_name):
        original_collect = getattr(module, collector_name)
        original_select = getattr(module, selector_name)
        discovering = True

        @contextmanager
        def collect(*args, **kwargs):
            nonlocal discovering
            if not self.timing:
                with original_collect(*args, **kwargs) as result:
                    yield result
                return
            if discovering:
                self.last, self.stage = "warmup", "CUPTI discovery"
            else:
                self.last, self.stage = "CUPTI discovery", "CUPTI timed collection"
            with original_collect(*args, **kwargs) as result:
                yield result
            discovering = not discovering

        def select(window, expected, *args, **kwargs):
            if not self.timing:
                return original_select(window, expected, *args, **kwargs)
            self.last, self.stage = "CUPTI timed collection", "CUPTI sequence matching"
            self.sequence = list(expected)
            selected = original_select(window, expected, *args, **kwargs)
            if selected is not None:
                self.match_count += 1
            return selected

        setattr(module, collector_name, collect)
        setattr(module, selector_name, select)

    def install(self, card, timer):
        from functools import partial

        card._correctness = partial(self.correctness, card._correctness)
        measure = card.measure
        integrity = card._integrity_finish

        def measured(*args, **kwargs):
            self.stage = "timing setup or warmup"
            self.timing = True
            try:
                result = measure(*args, **kwargs)
            finally:
                self.timing = False
            self.last, self.stage = "timing", "post-timing card checks"
            return result

        def checked(*args, **kwargs):
            self.stage = "integrity checks"
            return integrity(*args, **kwargs)

        card.measure = measured
        card._integrity_finish = checked
        if timer == "upstream":
            from sol_execbench.core.bench import timing

            self.instrument_timer(timing, "collect_cupti_activities", "select_activity_sequence")
        elif timer == "cupti":
            self.instrument_timer(card, "_cupti_collect", "_select_sequence")


def driver_version():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=5, check=True)
        return ",".join(dict.fromkeys(result.stdout.splitlines()))
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def replay(uuid, diagnostic):
    sys.path[:0] = [str(ROOT / "eval"), str(ROOT)]
    import leaderboard as card
    import torch
    import triton

    trace = RuntimeTrace()
    name = uuid
    captured = io.StringIO()
    try:
        problem = card.load_problem()
        view, = (v for v in card.workload_views(problem) if v["workload"]["uuid"] == uuid)
        name = view["_wl_name"]
        os.environ[card.WORKLOAD_SCOPE_ENV] = name
        # Use the card's own CUPTI collector if the upstream timer is unavailable.
        if not os.environ.get("FK_LB_TIMER") and not card._upstream_timer(problem["suite"]):
            os.environ["FK_LB_TIMER"] = "cupti"
        timer, _ = card.choose_timer(problem["suite"])
        device = torch.cuda.get_device_properties("cuda")
        fact("REPLAY", name=name, uuid=uuid, mode="diagnostic" if diagnostic else "plain",
             axes=view["workload"]["axes"], device=device.name, capability=[device.major, device.minor],
             torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
             timer=timer, driver=driver_version())
        if diagnostic:
            trace.install(card, timer)
        with redirect_stdout(captured):
            card.run_leaderboard_bench(["--mode", "all"])
        result = json.loads(captured.getvalue().split("\n=== JSON ===\n", 1)[1])
        verdict = result["correctness"]
        perf = result.get("performance") or {}
        timing = perf.get("leaderboard", {})
        protocol = timing.get("protocol", {})
        timed = (timing.get("timer") in ("upstream", "cupti") and perf["device_median_ms"] > 0
                 and protocol.get("warmup") == card.SOL_WARMUP
                 and protocol.get("iters") == card.SOL_ITERS)
        ok = verdict["pass"] and timed
        error = verdict.get("error") or ("missing positive full-protocol CUPTI timing" if not timed else "")
        if ok and diagnostic and (not trace.sequence or trace.match_count < card.SOL_ITERS):
            trace.stage = "diagnostic CUPTI instrumentation"
            ok, error = False, "missing expected sequence or timed-window matches"
    except Exception as exc:
        ok, error = False, f"{type(exc).__name__}: {exc}"
        if not diagnostic and "correctness: PASSED" in captured.getvalue():
            trace.last, trace.stage = "correctness judge", "timing or post-timing checks"
    sequence = [next((n for n in ("_chunked_merge", "_chunked", "_decode", "_merge", "_small")
                      if n in s), s[:60]) for s in trace.sequence]
    fact("STAGES", name=name, last="card complete" if ok else trace.last,
         failure="" if ok else trace.stage, sequence=sequence, matches=trace.match_count, error=error)
    crash = any(message in error.lower() for message in (
        "illegal memory access", "launch failed", "launch_failed", "illegal_address",
        "unspecified launch failure", "misaligned address",
    ))
    print(json.dumps(dict(name=name, ok=ok, crash=crash, stage=trace.stage,
                          error=error[:160], sequence=sequence, matches=trace.match_count)))


def run_worker(uuid, mode, cache):
    cache = cache / uuid / mode
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               TRITON_CACHE_DIR=str(cache / "triton"), CUDA_CACHE_PATH=str(cache / "cuda"))
    env.pop("RSI_B300_SMOKE_TIMING", None)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", uuid, mode]
    try:
        proc = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True,
                              timeout=90, check=False)
        return json.loads(proc.stdout.splitlines()[-1])
    except (subprocess.TimeoutExpired, IndexError, ValueError) as exc:
        return dict(name=uuid, ok=False, crash=False, stage="worker", error=type(exc).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, metavar=("UUID", "MODE"))
    args = parser.parse_args()
    if args.worker:
        uuid, mode = args.worker
        replay(uuid, diagnostic=(mode == "diagnostic"))
        return

    source = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if source != SEED:
        fact("SEED MISMATCH", expected=SEED, actual=source)
        print("PROBE FAIL max_diff=n/a")
        return

    summaries = []
    with tempfile.TemporaryDirectory(dir=ROOT / "notes") as scratch:
        cache = Path(scratch)
        for pair in PAIRS:
            plain = [run_worker(uuid, "plain", cache) for uuid in pair]
            for uuid, stock in zip(pair, plain):
                diagnostic = None if stock["crash"] else run_worker(uuid, "diagnostic", cache)
                summaries.append((stock, diagnostic))

    fact("SEED", submission=107707, sha256=source, latest=107804)
    for stock, diagnostic in summaries:
        parts = [f"{stock['name']} plain={'pass' if stock['ok'] else stock['error']}"]
        if diagnostic is None:
            parts.append("memcheck required")
        elif diagnostic["ok"]:
            sequence = ",".join(diagnostic["sequence"])
            parts.append(f"diagnostic=pass ({sequence}, {diagnostic['matches']} windows)")
        else:
            parts.append(f"diagnostic={diagnostic['stage']}: {diagnostic['error']}")
        print(" | ".join(parts), file=sys.stderr)
    passed = all(stock["ok"] and diagnostic and diagnostic["ok"]
                 for stock, diagnostic in summaries)
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
