"""Check that the delivered GEMM launches for all M0 smoke shapes."""

from pathlib import Path
import subprocess
import sys
import sysconfig


SMOKE_CASES = (("wl34", 1), ("wl36", 35), ("wl0", 256), ("wl40", 8192))
TIMEOUT_SECONDS = 120


def smoke():
    include = Path(sysconfig.get_path("include"))
    print(f"M0 smoke Python {sys.version.split()[0]}, Python.h at {include}: "
          f"{(include / 'Python.h').is_file()}", flush=True)
    print("M0 smoke importing torch and kernel", flush=True)
    import torch
    from kernel import run

    device = torch.device("cuda")
    n, k = 28672, 4096
    print("M0 smoke initializing CUDA and allocating B", flush=True)
    b = torch.randn((n, k), device=device, dtype=torch.float16)
    for case, m in SMOKE_CASES:
        print(f"M0 smoke {case} M={m}: allocating A and C", flush=True)
        a = torch.randn((m, k), device=device, dtype=torch.float16)
        c = torch.empty((m, n), device=device, dtype=torch.float16)
        print(f"M0 smoke {case} M={m}: calling run", flush=True)
        run(a, b, c)
        print(f"M0 smoke {case} M={m}: synchronizing", flush=True)
        torch.cuda.synchronize(device)
        print(f"M0 smoke {case} M={m}: completed", flush=True)
        del c


def main():
    print("M0 smoke supervisor started", flush=True)
    try:
        worker = subprocess.run(
            [sys.executable, "-u", __file__, "--worker"], timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        print(f"M0 smoke worker exceeded {TIMEOUT_SECONDS} seconds", flush=True)
        passed = False
    else:
        passed = worker.returncode == 0
        if not passed:
            print(f"M0 smoke worker exited with status {worker.returncode}", flush=True)
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        smoke()
    else:
        main()
