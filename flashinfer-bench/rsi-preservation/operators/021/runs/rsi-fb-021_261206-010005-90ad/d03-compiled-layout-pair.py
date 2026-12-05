"""Compare compiled row ownership and time two existing DPS entries in one job."""

import math
import re
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from triton.compiler import CompiledKernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import leaderboard as lb


def contract(name, passed, reading):
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={reading} # {name}", flush=True)


def compile_signature(entry, args):
    launches = []
    original = CompiledKernel.run.fget

    def observe(compiled):
        launch = original(compiled)

        def observed(gx, gy, gz, *launch_args):
            launches.append((compiled, (gx, gy, gz)))
            return launch(gx, gy, gz, *launch_args)

        return observed

    with patch.object(CompiledKernel, "run", property(observe)):
        entry(*args)
        torch.cuda.synchronize()
    if len(launches) != 1:
        raise RuntimeError(f"expected one launch, observed {len(launches)}")
    compiled, grid = launches[0]
    ttgir = compiled.asm["ttgir"]
    ptx = compiled.asm["ptx"]
    layouts = dict(re.findall(r"^(#\w+)\s*=\s*(.*)$", ttgir, re.M))
    operations = [line.strip() for line in ttgir.splitlines()
                  if re.search(r'\btt\.load\b|\btt\.store\b|"tt\.reduce"', line)]
    ptx_ops = re.findall(r"\b(?:(?:ld|st)\.global|shfl\.sync)[.\w]+", ptx)
    try:
        sass = compiled.asm["sass"]
        native_ops = re.findall(r"\b(?:LDG|STG|SHFL)(?:\.[A-Z0-9_]+)*\b", sass)
    except Exception as exc:
        native_ops = [f"unavailable:{type(exc).__name__}"]
    return compiled, grid, layouts, operations, ptx_ops, native_ops


def main():
    problem = lb.load_problem()
    device = "cuda"
    student = lb.load_entry(ROOT / problem["kernel_file"], problem["entry"])
    seed = lb.load_entry(ROOT / "prior" / "kernel.py", "run")
    golden, _ = lb.reference_callables(problem)
    timer, basis = lb.choose_timer(problem["suite"])
    if basis != lb.BASIS_CUPTI:
        raise RuntimeError(f"CUPTI kernel spans required, got {basis}")
    torch.manual_seed(lb.SOL_SEED)
    gain_by_shape = {}
    correct = True
    max_abs = 0.0
    signatures = {}
    ptx_signatures = {}
    for view in lb.workload_views(problem):
        name = view["_wl_name"]
        inputs = lb.first_inputs(view, device)
        outputs = lb.allocate_outputs(view, device)
        args = [*inputs, *outputs]
        reference = golden(*inputs)
        for label, entry in (("student", student), ("seed", seed)):
            outputs[0].fill_(float("nan"))
            entry(*args)
            stats, failed = lb.sol_error_stats(outputs[0], reference, lb.sol_tolerance(view))
            correct &= not failed
            max_abs = max(max_abs, stats["max_abs"])
            if name not in {"wl0", "wl3", "wl8", "wl9", "wl11"}:
                continue
            try:
                compiled, grid, layouts, ops, ptx, sass = compile_signature(entry, args)
                signatures[name, label] = (grid, compiled.metadata.num_warps)
                ptx_signatures[name, label] = ptx
                print(f"{name} {label} grid={grid} warps={compiled.metadata.num_warps} "
                      f"regs={compiled.n_regs} shared={compiled.metadata.shared} "
                      f"spills={compiled.n_spills} layouts={layouts} mem_ir={ops} "
                      f"ptx={ptx} sass={sass}", flush=True)
                ttgir = compiled.asm["ttgir"].splitlines()
                for i, line in enumerate(ttgir):
                    if '"tt.reduce"' in line:
                        print(f"{name} {label} reduce={' '.join(ttgir[i:i + 6])}", flush=True)
            except Exception as exc:
                print(f"{name} {label} signature unavailable: {type(exc).__name__}: {exc}", flush=True)

        def time_entry(entry):
            return lb._time_once(view["suite"], timer, entry, inputs, outputs, device,
                                 warmup=lb.SOL_WARMUP, iters=lb.SOL_ITERS, seed=lb.SOL_SEED)

        order = (student, seed, seed, student) if len(gain_by_shape) % 2 == 0 else (seed, student, student, seed)
        times = [time_entry(entry) for entry in order]
        control = statistics.mean(t for entry, t in zip(order, times) if entry is student)
        variant = statistics.mean(t for entry, t in zip(order, times) if entry is seed)
        gain_by_shape[name] = variant / control
        print(f"{name} seed/student={variant / control:.5f} "
              f"seed_us={variant * 1000:.3f} student_us={control * 1000:.3f}", flush=True)

    contract("control: frozen card tolerance on both entries", correct, f"{max_abs:.6g}")
    scope = ("wl0", "wl3", "wl8", "wl9", "wl11")
    same_geometry = sum(signatures.get((name, "student")) == signatures[(name, "seed")]
                        for name in scope if (name, "seed") in signatures)
    contract("control: sampled entries launch the same grid and CTA geometry", same_geometry == len(scope),
             f"matching={same_geometry}/{len(scope)}")
    small_pairs = [(ptx_signatures.get((name, "student")), ptx_signatures.get((name, "seed")))
                   for name in ("wl0", "wl3")]
    distinct = sum(bool(a and b and a != b) for a, b in small_pairs)
    counts = []
    for name, (student_ops, seed_ops) in zip(("wl0", "wl3"), small_pairs):
        a_count = sum(op.startswith("ld.global") for op in student_ops or [])
        b_count = sum(op.startswith("ld.global") for op in seed_ops or [])
        counts.append(f"{name}_ld_student_seed={a_count}/{b_count}")
    contract("decisive: compiled memory/shuffle issue sequence differs on both untouched small paths",
             distinct == len(small_pairs), f"distinct={distinct}/2,{','.join(counts)}")
    small = math.sqrt(gain_by_shape["wl0"] * gain_by_shape["wl3"])
    contract("decisive: seed is >1.5% faster on wl0/wl3 where D1 leaves the student path unchanged",
             correct and small < 0.985, f"seed_over_student={small:.5f}")
    full = math.exp(statistics.mean(math.log(ratio) for ratio in gain_by_shape.values()))
    contract("control: whole existing seed is >1.5% faster than current HEAD over all card shapes",
             correct and full < 0.985, f"seed_over_head={full:.5f},wl8={gain_by_shape['wl8']:.5f},"
             f"wl9={gain_by_shape['wl9']:.5f},wl11={gain_by_shape['wl11']:.5f}")


if __name__ == "__main__":
    main()
