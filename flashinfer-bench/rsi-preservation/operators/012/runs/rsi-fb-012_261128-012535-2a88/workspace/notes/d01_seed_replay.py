"""Replay the seed from B200 submission 106717 against its three failures and controls."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CASES = (9, 10, 13, 18, 19, 20)
SEED_SHA = "ee0dda1218fa6a81dac5e82fad0ef4339efc207ba389540edb9290b175662aa7"


def fact(message):
    print(message, file=sys.stderr, flush=True)


def replay(index):
    from contextlib import ExitStack
    import json
    from unittest.mock import patch

    from cuda.bindings import driver
    import torch
    from triton.compiler.compiler import CompiledKernel

    sys.path[:0] = [str(ROOT / "eval"), str(ROOT)]
    import kernel
    import leaderboard as card

    card._apply_b200_memory_cap()
    device = torch.device("cuda")
    view = card.workload_views(card.load_problem())[index]
    workload = view["workload"]
    label = f"wl{index}"
    fact(f"{label} {workload['uuid']} {workload['axes']}")
    mode = "correctness"
    stage = "initialization"
    launches = {}
    scratch_checked = False
    shifted_calls = 0
    error = None
    max_abs = None

    def describe(args):
        return [(tuple(t.shape), t.stride(), str(t.dtype), hex(t.data_ptr()))
                if isinstance(t, torch.Tensor) else t for t in args]

    def attribute(compiled, name):
        enum = getattr(driver.CUfunction_attribute, f"CU_FUNC_ATTRIBUTE_{name}")
        status, value = driver.cuFuncGetAttribute(enum, driver.CUfunction(compiled.function))
        if status != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuFuncGetAttribute({name}) returned {status}")
        return value

    init_handles = CompiledKernel._init_handles

    def init(compiled):
        nonlocal stage
        stage = f"{mode}/{compiled.name}/module load and shared-memory opt-in"
        init_handles(compiled)
        stage = f"{mode}/{compiled.name}/CUDA launch"

    class CheckedLaunch:
        def __init__(self, name):
            self.name = name
            self.jit = getattr(kernel, name)

        def __getitem__(self, grid):
            def run(*args, **kw):
                nonlocal stage, scratch_checked
                name = self.name
                check_scratch = name == "_split" and not scratch_checked
                if check_scratch:
                    stage = f"{mode}/{name}/scratch setup"
                    offsets = args[3].tolist()
                    scratch, cap, tile = args[5], args[7], args[9]
                    live = []
                    for row, (first, end) in enumerate(zip(offsets, offsets[1:])):
                        start_slot = first // tile + row
                        count = min((end - first + tile - 1) // tile, cap)
                        live.extend(range(start_slot, start_slot + count))
                    if live != sorted(set(live)) or any(s < 0 or s >= scratch.shape[0] for s in live):
                        raise RuntimeError("invalid split slot ownership")
                    scratch.fill_(float("nan"))

                action = "CUDA launch" if name in launches else "compile"
                stage = f"{mode}/{name}/{action}"
                compiled = self.jit[grid](*args, **kw)
                stage = f"{mode}/{name}/synchronize"
                torch.cuda.synchronize(device)
                if name not in launches:
                    stage = f"{mode}/{name}/launch resources"
                    shared = compiled.metadata.shared
                    opt_in = attribute(compiled, "MAX_DYNAMIC_SHARED_SIZE_BYTES")
                    static = attribute(compiled, "SHARED_SIZE_BYTES")
                    tmem = getattr(compiled.metadata, "tmem_size", None) or 0
                    registers = compiled.n_regs
                    warps = compiled.metadata.num_warps
                    if (shared > opt_in or shared + static > 227 * 1024
                            or tmem > 512 or registers > 255 or warps * 32 > 1024):
                        raise RuntimeError("launch is outside the B200 resource envelope")
                    launches[name] = (
                        f"{grid},w{warps},s{kw['num_stages']},smem={shared}+{static},"
                        f"opt={opt_in},r{registers},tm{tmem}"
                    )
                    scalars = {key: val for key, val in zip(self.jit.arg_names, args)
                               if not isinstance(val, torch.Tensor)}
                    fact(f"{label} {name} GPU completion {launches[name]} scalars={scalars}")
                if check_scratch:
                    stage = f"{mode}/{name}/live records"
                    mask = torch.zeros(scratch.shape[0], dtype=torch.bool, device=device)
                    mask[live] = True
                    if not torch.isfinite(scratch[mask, :, :130]).all().item():
                        raise RuntimeError("split left a nonfinite field in a live record")
                    if not torch.isnan(scratch[~mask]).all().item():
                        raise RuntimeError("split wrote an unowned slot")
                    scratch_checked = True
                    fact(f"{label} split records complete, live_slots={len(live)}, cap={cap}")
                stage = f"{mode}/{name}/complete"
                return compiled
            return run

    def checked_run(*args):
        nonlocal stage
        stage = f"{mode}/entry"
        kernel.run(*args)
        stage = f"{mode}/output checks"

    def trace_launches():
        stack = ExitStack()
        stack.enter_context(patch.object(CompiledKernel, "_init_handles", init))
        for name in ("_short", "_single_row", "_split", "_merge"):
            stack.enter_context(patch.object(kernel, name, CheckedLaunch(name)))
        return stack

    try:
        stage = "input setup/page bounds"
        axes = card.resolved_axes(view["definition"], workload["axes"])
        shapes = card.tensor_shapes(view["definition"]["inputs"], axes)
        for name in ("kv_indptr", "kv_indices"):
            spec = workload["inputs"][name]
            tensor = card._safetensor(view, name, spec, shapes[name], torch.int32)
            if name == "kv_indptr":
                off = tensor.tolist()
                if off[0] != 0 or off[-1] != axes["num_kv_indices"] or off != sorted(off):
                    raise RuntimeError("invalid card offsets")
            elif tensor.numel() and not (0 <= tensor.min().item() <= tensor.max().item() < axes["num_pages"]):
                raise RuntimeError("out-of-range card page identifier")

        def build_inputs(*args, **kwargs):
            nonlocal stage
            stage = "correctness/input setup"
            inputs = original_build_inputs(*args, **kwargs)
            stage = "correctness/reference and destination setup"
            return inputs

        original_build_inputs = card.gen_inputs
        with trace_launches(), patch.object(card, "gen_inputs", build_inputs):
            verdict, sets = card.sol_correctness(view, checked_run, True, device)
        max_abs = verdict["max_abs"]
        # The stock judge captures solution exceptions, so keep the stage set by the failed launch.
        if not verdict["pass"]:
            raise RuntimeError(f"{verdict['status']}: {verdict.get('error')}")
        inputs = sets[0]
        outputs = card.allocate_outputs(view, device)
        fact(f"{label} correctness complete max_abs={max_abs:g} "
             f"matched={verdict['matched_ratio']:.6f} args={describe(inputs + outputs)}")

        stage = "shifted replay/pool setup"
        calls = card.SOL_WARMUP + card.SOL_ITERS
        pool = card._Shifted(inputs + outputs, calls + 1, card.SOL_SEED)
        flush_buffer = card._flush_buffer(device)
        with trace_launches():
            for i, shift in enumerate(pool.offsets):
                mode = f"shifted replay/call {i}"
                stage = f"{mode}/setup and cold-cache flush"
                moved = pool.next()
                if i == 0:
                    addresses = [x.data_ptr() for x in moved if isinstance(x, torch.Tensor)]
                delta = [x.data_ptr() - a for x, a in
                         zip((x for x in moved if isinstance(x, torch.Tensor)), addresses)]
                if any(d != shift * card.SOL_POOL_ALIGNMENT for d in delta):
                    raise RuntimeError(f"input or destination pointer shift mismatch at call {i}")
                card._reset_persisting_l2()
                flush_buffer.zero_()
                checked_run(*moved)
                shifted_calls += 1
        fact(f"{label} shifted replay complete calls={shifted_calls} "
             f"bases={[hex(a) for a in addresses]} cumulative_shifts256={pool.offsets}")
        del moved, pool, flush_buffer

        stage = "timing/timer selection"
        timer, _ = card.choose_timer(view["suite"])
        stage = f"timing/{timer}/capture"
        card._time_once(view["suite"], timer, kernel.run, inputs, outputs, device,
                        warmup=card.SOL_WARMUP, iters=card.SOL_ITERS, seed=card.SOL_SEED)
        stage = f"complete {timer}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        fact(f"{label} first error at {stage}: {error}")
    print(json.dumps(dict(case=label, stage=stage, error=error, diff=max_abs,
                          launches=launches, shifted_calls=shifted_calls)), flush=True)


def main():
    import json

    identity = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if identity != SEED_SHA:
        raise RuntimeError(f"unexpected seed SHA-256 {identity}")
    env = dict(os.environ, FK_TARGET_SMS="148", RSI_B200_MEMORY_CAP_BYTES="180000000000",
               PYTHONDONTWRITEBYTECODE="1",
               TRITON_CACHE_DIR=str(ROOT / "notes" / ".seed_triton_cache"))
    failures = 0
    max_abs = 0.0
    facts = []
    for index in CASES:
        child = subprocess.run([sys.executable, __file__, str(index)], cwd=ROOT,
                               env=env, stdout=subprocess.PIPE, text=True)
        try:
            result = json.loads(child.stdout.splitlines()[-1])
        except (IndexError, ValueError):
            fact(f"wl{index} worker exited {child.returncode}: {child.stdout}")
            failures += 1
            continue
        facts.append(result)
        failures += int(child.returncode != 0 or result["error"] is not None)
        if result["diff"] is not None:
            max_abs = max(max_abs, result["diff"])
    for result in facts:
        case, stage, error = result["case"], result["stage"], result["error"]
        fact(f"{case} {stage} shifted_calls={result['shifted_calls']} diff={result['diff']} "
             + (error if error else " ".join(f"{k}:{v}" for k, v in result["launches"].items())))
    print("PROBE FAIL max_diff=n/a" if failures else f"PROBE PASS max_diff={max_abs}")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        replay(int(sys.argv[1]))
    else:
        main()
