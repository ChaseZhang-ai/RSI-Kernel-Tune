"""Check the timing-activity failure reported for submission 106236 on wl25."""

import hashlib
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import leaderboard as card


SEED_SHA256 = "3c9a596e72e9efeb7c7d85a08ea4698385fd9f10a3e951443b476ad759865b6b"
WORKLOAD_UUID = "7133808e-23cc-44e1-8ee8-77a53d28829e"


def fact(message):
    print(f"FACT {message}", flush=True)


class WeightFirstSmoke:
    def __init__(self, kernel):
        self.kernel = kernel
        self.launches = 0
        self.stage = "entry dispatch"

    def __getitem__(self, grid):
        def compile_and_launch(*args, **kwargs):
            bm, bn, bk = args[4:]
            self.stage = "compilation"
            fact(f"path={self.kernel.__name__} grid={grid} tile=({bm},{bn},{bk}) "
                 f"warps={kwargs['num_warps']} stages={kwargs['num_stages']} compile=started")
            self.kernel.warmup(*args, grid=grid, **kwargs)
            self.stage = "synchronized launch"
            fact("compile=passed launch=started")
            compiled = self.kernel[grid](*args, **kwargs)
            self.launches += 1
            metadata = compiled.metadata
            fact(f"shared_bytes={metadata.shared} registers_per_thread={compiled.n_regs} "
                 f"spills={compiled.n_spills} tmem_columns={getattr(metadata, 'tmem_size', None)}")

        return compile_and_launch


def main():
    stage = "source"
    try:
        source = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
        fact(f"source_sha256={source} workload=wl25 uuid={WORKLOAD_UUID} M=56")
        if source != SEED_SHA256:
            raise RuntimeError("working source differs from the archived wl25 seed")

        stage = "fixture"
        problem = card.load_problem()
        case = next(v for v in card.workload_views(problem) if v["_wl_name"] == "wl25")
        if case["workload"]["uuid"] != WORKLOAD_UUID or case["workload"]["axes"]["M"] != 56:
            raise RuntimeError("frozen workload identity mismatch")
        clock = card.clock_state()
        fact(f"clock={clock}")
        if not clock.startswith("locked "):
            raise RuntimeError("the locked card runner is required for the timing-activity check")
        card._apply_b200_memory_cap()

        stage = "import"
        run, dps = card._impl(case, "kernel")
        device = "cuda"
        smoke = WeightFirstSmoke(run.__globals__["_weight_first"])
        stage = "smoke inputs"
        inputs = card.first_inputs(case, device)
        outputs = card.allocate_outputs(case, device)
        torch.cuda.synchronize()
        try:
            with patch.dict(run.__globals__, _weight_first=smoke):
                run(*inputs, *outputs)
                torch.cuda.synchronize()
        finally:
            stage = smoke.stage
        if smoke.launches != 1:
            raise RuntimeError(f"expected one weight-first launch, observed {smoke.launches}")
        del inputs, outputs
        fact("synchronized_launch=passed launches=1; CTA-local descriptor pipeline, "
             "FP32 accumulation for the full K loop, direct masked FP16 output store")
        print("PROBE PASS max_diff=n/a", flush=True)

        stage = "card judge"
        verdict, sets = card._correctness(case, run, dps, device)
        fact(f"judge={verdict['status']} matched_ratio={verdict['matched_ratio']} "
             f"detail={verdict.get('error')}")
        error = verdict["max_abs"]
        if not verdict["pass"] or not math.isfinite(error) or error > 1000:
            fact(f"first_failed_stage={stage} judge_reported_max_abs={error}")
            print("PROBE FAIL max_diff=n/a")
            return
        print(f"PROBE PASS max_diff={error}", flush=True)

        stage = "timing activity"
        reading = card.measure(case, sets, run, dps, device=device)
        fact(f"timer={reading['timer']} basis={reading['basis']} "
             f"device_readings_ms={reading['kernel_readings_ms']}")
        spans = [span for pair in reading["kernel_readings_ms"] for span in pair]
        if reading["basis"] != card.BASIS_CUPTI or not spans or any(
            not math.isfinite(span) or span <= 0 for span in spans
        ):
            raise RuntimeError("card timer did not produce a finite positive kernel span")
        print("PROBE PASS max_diff=n/a")
    except Exception as exc:
        fact(f"first_failed_stage={stage} error={type(exc).__name__}: {exc}")
        print("PROBE FAIL max_diff=n/a")


if __name__ == "__main__":
    main()
