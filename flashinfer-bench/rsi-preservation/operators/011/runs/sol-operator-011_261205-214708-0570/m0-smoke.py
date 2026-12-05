"""Check that the delivered GEMM launches for all M0 smoke shapes."""

from pathlib import Path
import subprocess
import sysconfig

import torch

from kernel import run


def main():
    device = torch.device("cuda")
    n, k = 28672, 4096
    b = torch.randn((n, k), device=device, dtype=torch.float16)
    for case, m in (("wl34", 1), ("wl36", 35), ("wl0", 256), ("wl40", 8192)):
        a = torch.randn((m, k), device=device, dtype=torch.float16)
        c = torch.empty((m, n), device=device, dtype=torch.float16)
        try:
            run(a, b, c)
            torch.cuda.synchronize(device)
        except subprocess.CalledProcessError as error:
            header = Path(sysconfig.get_path("include")) / "Python.h"
            error.add_note(f"{case} (M={m}): {header} exists={header.is_file()}")
            raise
        del c
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
