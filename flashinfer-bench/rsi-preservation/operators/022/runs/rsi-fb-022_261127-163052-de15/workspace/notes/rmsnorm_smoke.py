"""Check synchronized single-launch execution at every RMSNorm card shape."""

from pathlib import Path
import sys

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


def main():
    passed = True
    for workload, batch in enumerate((7, 1, 32, 18, 539, 14521, 11949, 64)):
        x = torch.ones((batch, 512), dtype=torch.bfloat16, device="cuda")
        weight = torch.ones((512,), dtype=torch.bfloat16, device="cuda")
        output = torch.empty_like(x)
        run(x, weight, output)
        torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CUDA]) as trace:
            run(x, weight, output)
            torch.cuda.synchronize()

        kernels = [
            event.name()
            for event in trace.profiler.kineto_results.events()
            if event.device_type() == torch.autograd.DeviceType.CUDA
            and not event.name().startswith(("Memcpy", "Memset"))
        ]
        print(f"wl{workload} batch_size={batch} kernel_count={len(kernels)} names={kernels}")
        passed &= len(kernels) == 1 and "_rmsnorm" in kernels[0]

    print("PROBE PASS max_diff=n/a" if passed else "PROBE FAIL max_diff=n/a")


if __name__ == "__main__":
    main()
