"""Smoke the checked-in destination-passing GEMM and count warmed launches."""

import hashlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51"
CARD_ROWS = (1, 32, 80, 901, 16, 15, 14, 4, 14104, 11948, 63, 58, 57, 56, 55, 54, 53)
N, K = 256, 7168


def main():
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        raise RuntimeError(f"Unexpected kernel.py SHA-256: {digest}")
    print(f"seed_sha256={digest}", flush=True)
    sys.path.insert(0, str(ROOT))

    import torch
    from torch.profiler import ProfilerActivity, kineto_available, profile

    from kernel import run

    if not kineto_available():
        raise RuntimeError("The launch probe requires Kineto CUDA activity tracing")

    def check_launch(workload, a, b, c):
        print(f"smoke_start workload={workload} M={a.shape[0]} N={N} K={K}", flush=True)
        result = run(a, b, c)
        torch.cuda.synchronize()
        if result is not None:
            raise RuntimeError(f"{workload} returned a value from the destination-passing entry")
        print(f"smoke_complete workload={workload}", flush=True)

        # Only the warmed run and its synchronization are in the activity scope.
        with profile(activities=[ProfilerActivity.CUDA]) as capture:
            run(a, b, c)
            torch.cuda.synchronize()
        kernels = [
            event.name
            for event in capture.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
            and not event.name.startswith(("Memcpy", "Memset"))
        ]
        print(f"launch_trace workload={workload} calls=1 kernels={len(kernels)} names={kernels}", flush=True)
        return len(kernels) == 1

    options = {"device": "cuda", "dtype": torch.float16}
    launch_checks = []
    for index, m in enumerate(CARD_ROWS):
        a = torch.randn((m, K), **options)
        b = torch.randn((N, K), **options)
        c = torch.empty((m, N), **options)
        launch_checks.append(check_launch(f"wl{index}", a, b, c))
        del a, b, c

    m = 4
    a = torch.randn((m, 2 * K), **options)[:, 1::2]
    b = torch.randn((N, 2 * K), **options)[:, 1::2]
    c = torch.empty((m, 2 * N), **options)[:, 1::2]
    launch_checks.append(check_launch("wl7_strided_unaligned", a, b, c))
    verdict = "PASS" if all(launch_checks) else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
