import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
LAUNCH_COMPLETE = "SEED LAUNCH COMPLETE"


def launch(case):
    import torch

    sys.path.insert(0, str(ROOT))
    from kernel import _launch_gluon, run

    if case == "one_key":
        offsets = [0, 1]
    else:
        # Match the 27-request, 128-key-tile specialization from the B200
        # failure. The 257-key request reuses a slot in the two-stage ring.
        offsets = [0] * 24 + [1, 129, 386, 387]
    tokens = offsets[-1]
    q = torch.zeros((tokens, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((tokens, 4, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    qo = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    ko = qo.clone()
    out = torch.empty_like(q)
    lse = torch.empty((tokens, 32), device="cuda", dtype=torch.float32)
    if case == "one_key":
        run(q, k, v, qo, ko, 128 ** -0.5, out, lse)
    else:
        log2_scale = 128 ** -0.5 * 1.4426950408889634
        _launch_gluon(q, k, v, qo, ko, out, lse, log2_scale,
                      len(offsets) - 1, 16, 128, 2, False, 8.0)
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETE, flush=True)


def check(case):
    env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0",
               TRITON_CACHE_DIR=str(ROOT / "notes" / ".sanitizer-cache"))
    command = ["compute-sanitizer", "--tool", "memcheck", "--print-limit", "1",
               "--error-exitcode", "86", sys.executable, str(Path(__file__).resolve()), case]
    result = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, check=False)
    print(case, flush=True)
    lines = result.stdout.splitlines()
    for i, line in enumerate(lines):
        if "========= Invalid " in line or "========= Misaligned " in line:
            for detail in lines[i:]:
                if detail.strip() == "=========" or not detail.startswith("========="):
                    break
                print(detail)
            break
    summary = re.search(r"^.*ERROR SUMMARY:\s*(\d+) errors?.*$", result.stdout, re.MULTILINE)
    if summary:
        print(summary.group(0), flush=True)
    if result.returncode == 86 and summary and int(summary[1]):
        return False
    if result.returncode or not summary or LAUNCH_COMPLETE not in lines:
        print("\n".join(lines[-16:]), flush=True)
        return None
    return int(summary[1]) == 0


if __name__ == "__main__":
    if len(sys.argv) == 2:
        launch(sys.argv[1])
    else:
        results = [check(case) for case in ("one_key", "gluon_ring")]
        if False in results:
            print("PROBE FAIL max_diff=n/a", flush=True)
        elif all(result is True for result in results):
            print("PROBE PASS max_diff=n/a", flush=True)
