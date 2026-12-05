"""Count the checked-in seed's device kernel activities for each warmed call."""

from hashlib import sha256
import sys

from d01_smoke import ROOT, ROWS, SEED_SHA256


CALLS_PER_WORKLOAD = 8


def main():
    digest = sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        print(f"seed_sha256={digest} expected={SEED_SHA256}")
        print("PROBE FAIL max_diff=n/a")
        return

    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    import torch
    from cupti import cupti
    from kernel import run
    from leaderboard import _cupti_collect

    device = torch.device("cuda")
    options = {"device": device, "dtype": torch.float16}
    print(f"seed_sha256={digest} device={torch.cuda.get_device_name(device)}", flush=True)
    cases = [
        (f"wl{i}", (torch.randn((m, 7168), **options),
                     torch.randn((256, 7168), **options),
                     torch.empty((m, 256), **options)))
        for i, m in enumerate(ROWS)
    ]
    m = ROWS[7]
    cases.append(("wl7_strided_unaligned", (
        torch.randn((m, 2 * 7168 + 1), **options)[:, 1::2],
        torch.randn((256, 2 * 7168 + 1), **options)[:, 1::2],
        torch.empty((m, 2 * 256 + 1), **options)[:, 1::2],
    )))

    for _, args in cases:
        run(*args)
        torch.cuda.synchronize(device)

    windows = {}
    with _cupti_collect(cupti, [cupti.ActivityKind.CONCURRENT_KERNEL]) as activities:
        for name, args in cases:
            windows[name] = []
            for _ in range(CALLS_PER_WORKLOAD):
                start = cupti.get_timestamp()
                run(*args)
                torch.cuda.synchronize(device)
                windows[name].append((start, cupti.get_timestamp()))

    passed = True
    matched = 0
    for name, calls in windows.items():
        kernels = [
            [key[2:] for key, kernel_start, _ in activities if start <= kernel_start < end]
            for start, end in calls
        ]
        counts = [len(call) for call in kernels]
        count = sum(counts)
        matched += count
        passed &= all(n == 1 for n in counts)
        symbols = sorted({symbol for call in kernels for symbol in call})
        print(f"workload={name} calls={len(calls)} device_kernels={count} "
              f"per_call={counts} symbols={symbols}", flush=True)

    print(f"captured_device_kernels={len(activities)} matched_device_kernels={matched}")
    passed &= matched == len(activities)
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
