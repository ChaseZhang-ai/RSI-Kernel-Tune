"""Replay the dispatch and timing stages using the local card and full-pass control."""

import hashlib
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from eval import leaderboard as card


CONTROL = ROOT / "prior" / "submission.py"
CONTROL_HASH = "c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837"
REPLAY = {
    "wl5": 107636,
    "wl8": 107636,
    "wl0": 107464,
}


def tensor_metadata(args):
    return [
        (tuple(t.shape), str(t.dtype), t.stride(), t.storage_offset(), t.data_ptr() % 32)
        for t in args
    ]


def load_control():
    assert hashlib.sha256(CONTROL.read_bytes()).hexdigest() == CONTROL_HASH
    spec = importlib.util.spec_from_file_location("b200_control", CONTROL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate_launch(candidate, args, stream, expect_aligned, observed):
    config = candidate._aligned_config(args[0].shape[0], args)
    assert (config is not None) == expect_aligned, config
    jit = candidate._aligned_row if expect_aligned else candidate._strided_row
    invoke = jit.run
    stage = "dispatch"
    compiled = None

    def observe(*values, **kwargs):
        nonlocal stage, compiled
        stage = "compile"
        compiled = invoke(*values, **dict(kwargs, warmup=True))
        stage = "module load"
        _ = compiled.run
        stage = "launch submission"
        return invoke(*values, **kwargs)

    try:
        with patch.object(jit, "run", observe):
            candidate.run(*args)
        stage = "explicit synchronization"
        stream.synchronize()
    except Exception as exc:
        raise RuntimeError(f"candidate {stage}") from exc
    assert compiled is not None
    meta = compiled.metadata
    assert compiled.n_regs <= 255 and compiled.n_spills == 0
    assert compiled.n_regs * meta.num_warps * 32 <= 65536
    assert meta.shared <= 48 * 1024 and getattr(meta, "tmem_size", 0) in (None, 0)
    branch = str(config) if expect_aligned else "strided"
    observed.add((branch, compiled.n_regs, meta.shared, compiled.n_spills))
    return jit.__name__, compiled.hash


def control_launch(control, args, stream):
    stage = "compile/module load"
    batch = args[0].shape[0]
    name = "quartile_rows" if batch <= 16 else "streaming_rows"
    try:
        ctx = control._checked(control.driver.cuCtxGetCurrent())
        control._function(torch.cuda.get_device_capability(args[0].device), int(ctx), name)
        stage = "launch submission"
        control.run(*args)
        stage = "explicit synchronization"
        stream.synchronize()
    except Exception as exc:
        raise RuntimeError(f"control {stage}") from exc


def measure(impl, args, device, stream, label):
    stage = "unchanged harness timing"
    try:
        timer, basis = card.choose_timer(card.SUITE_SOL)
        span = card._time_once(
            card.SUITE_SOL, timer, impl, list(args[:3]), list(args[3:]), device,
            warmup=card.SOL_WARMUP, iters=card.SOL_ITERS, seed=card.SOL_SEED,
        )
        assert math.isfinite(span) and span > 0, span
        stream.synchronize()
    except Exception as exc:
        raise RuntimeError(f"{label} {stage}") from exc
    return basis


def awkward_view(t, strided):
    if strided and t.ndim == 2:
        view = t.new_empty(t.shape[0], t.shape[1] * 2 + 1)[:, 1::2]
    else:
        step = 2 if strided else 1
        view = t.new_empty(t.numel() * step + 1)[1::step].view(t.shape)
    return view.copy_(t)


def main(mode):
    import kernel as candidate

    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    cases = card.workload_views(card.load_problem())
    by_name = {case["_wl_name"]: case for case in cases}
    if mode in REPLAY:
        selected = [by_name[mode]]
        try:
            control = load_control()
        except Exception as exc:
            control = None
            print(f"106240 control import failed: {type(exc).__name__}: {exc}", flush=True)
    else:
        selected = [case for case in cases if case["_wl_name"] not in REPLAY]
    observed = set()
    detail = ""
    with torch.cuda.stream(stream):
        for case in selected:
            name = case["_wl_name"]
            torch.manual_seed(card.SOL_SEED)
            args = card.gen_inputs(case, device) + card.allocate_outputs(case, device)
            # Copying the destination in the shifted allocator should use initialized data.
            args[-1].zero_()
            stream.synchronize()
            print(f"{name} batch={args[0].shape[0]} device={device} stream={stream.cuda_stream}", flush=True)
            if name in REPLAY:
                print(f"{name} correctness allocations {tensor_metadata(args)}", flush=True)

            operator_name, cold_hash = candidate_launch(candidate, args, stream, True, observed)
            if name not in REPLAY:
                continue

            pool = card._Shifted(args, card.SOL_WARMUP + card.SOL_ITERS + 1, card.SOL_SEED)
            pool.next()
            shifted = pool.next()
            stream.synchronize()
            print(f"{name} shifted replay allocations {tensor_metadata(shifted)}", flush=True)
            _, warm_hash = candidate_launch(candidate, shifted, stream, True, observed)
            assert cold_hash == warm_hash
            trace = card._profile(lambda: candidate.run(*shifted), include_memory=True)
            assert len(trace) == 1 and operator_name in trace[0][0], trace

            candidate_basis = measure(candidate.run, args, device, stream, "candidate")
            control_status = "import unavailable"
            if control is not None:
                try:
                    control_launch(control, args, stream)
                    control_launch(control, shifted, stream)
                    control_status = measure(control.run, args, device, stream, "control")
                except Exception as exc:
                    control_status = f"{exc}: {exc.__cause__}"
            detail = (f"B200 trial {REPLAY[name]}, one traced kernel, "
                      f"candidate={candidate_basis}, control={control_status}")

        if mode == "coverage":
            case = by_name["wl0"]
            args = card.gen_inputs(case, device) + card.allocate_outputs(case, device)
            args[-1].zero_()
            for strided in (False, True):
                views = [awkward_view(t, strided) for t in args]
                stream.synchronize()
                print(f"fallback strided={strided} allocations {tensor_metadata(views)}", flush=True)
                operator_name, _ = candidate_launch(candidate, views, stream, False, observed)
                trace = card._profile(lambda: candidate.run(*views), include_memory=True)
                assert len(trace) == 1 and operator_name in trace[0][0], trace
            detail = "two fallback layouts traced and synchronized"

    print(f"{mode} synchronized {len(selected)} dense workload(s), {detail}; "
          f"(config, regs, shared bytes, spills)={sorted(observed)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        with tempfile.TemporaryDirectory(dir=ROOT) as cache:
            os.environ["TRITON_CACHE_DIR"] = cache
            main(sys.argv[1])
    else:
        summaries = []
        for mode in (*REPLAY, "coverage"):
            result = subprocess.run([sys.executable, __file__, mode], text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(result.stdout, end="", flush=True)
            result.check_returncode()
            summaries.append(result.stdout.strip().splitlines()[-1])
        print("\n".join(summaries), flush=True)
        print("control=106240; exact failed sources and official allocator addresses unavailable", flush=True)
        print("PROBE PASS max_diff=n/a", flush=True)
