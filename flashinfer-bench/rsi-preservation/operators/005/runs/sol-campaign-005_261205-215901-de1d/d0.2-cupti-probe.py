"""Smoke the checked-in destination-passing GEMM and count warmed launches."""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51"
CARD_ROWS = (1, 32, 80, 901, 16, 15, 14, 4, 14104, 11948, 63, 58, 57, 56, 55, 54, 53)
N, K = 256, 7168


@contextmanager
def capture_kernels(cupti):
    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    records = []

    def request_buffer():
        return 8 * 1024 * 1024, 0

    def collect(activities):
        records.extend((act.start, act.end, act.name) for act in activities if act.kind == kind)

    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(request_buffer, collect)
        yield records
    finally:
        try:
            cupti.activity_flush_all(0)
        finally:
            cupti.activity_disable(kind)
            cupti.finalize()


def check_launch_counts(windows, records):
    failures = []
    assigned = 0
    for workload, start, end in windows:
        names = [name for first, last, name in records if start <= first <= last <= end]
        assigned += len(names)
        print(f"launch_trace workload={workload} calls=1 kernels={len(names)} names={names}", flush=True)
        if len(names) != 1:
            failures.append(workload)
    unassigned = len(records) - assigned
    print(f"launch_summary failed_workloads={failures} unassigned_kernels={unassigned}", flush=True)
    return not failures and unassigned == 0


def main():
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        raise RuntimeError(f"Unexpected kernel.py SHA-256: {digest}")
    print(f"seed_sha256={digest}", flush=True)
    sys.path.insert(0, str(ROOT))

    import torch
    from cupti import cupti

    from kernel import run

    def smoke(workload, a, b, c):
        print(f"smoke_start workload={workload} M={a.shape[0]} N={N} K={K}", flush=True)
        result = run(a, b, c)
        torch.cuda.synchronize()
        if result is not None:
            raise RuntimeError(f"{workload} returned a value from the destination-passing entry")
        print(f"smoke_complete workload={workload}", flush=True)

    options = {"device": "cuda", "dtype": torch.float16}
    workloads = []
    for index, m in enumerate(CARD_ROWS):
        a = torch.randn((m, K), **options)
        b = torch.randn((N, K), **options)
        c = torch.empty((m, N), **options)
        workloads.append((f"wl{index}", a, b, c))

    m = 4
    a = torch.randn((m, 2 * K), **options)[:, 1::2]
    b = torch.randn((N, 2 * K), **options)[:, 1::2]
    c = torch.empty((m, 2 * N), **options)[:, 1::2]
    workloads.append(("wl7_strided_unaligned", a, b, c))

    for workload in workloads:
        smoke(*workload)

    # One CUPTI session, with a synchronized timestamp window per warmed call.
    windows = []
    with capture_kernels(cupti) as records:
        for workload, a, b, c in workloads:
            start = cupti.get_timestamp()
            run(a, b, c)
            torch.cuda.synchronize()
            windows.append((workload, start, cupti.get_timestamp()))

    verdict = "PASS" if check_launch_counts(windows, sorted(records)) else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
