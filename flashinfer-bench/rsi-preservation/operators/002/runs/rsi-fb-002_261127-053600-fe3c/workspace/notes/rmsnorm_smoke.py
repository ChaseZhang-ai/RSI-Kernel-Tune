"""Exercise the destination-passing entry and check its launch footprints."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import run


CARD_BATCHES = (7, 1, 34, 170, 14418, 11832, 64, 16, 10827, 8804, 63, 79, 14509, 15)
ALIGNED_FOOTPRINTS = {7: (28, 256), 34: (68, 256), 14509: (14509, 128)}
HIDDEN_SIZE = 4096


def make_tensors(batch, layout):
    def tensor(shape):
        if layout == "strided":
            return torch.zeros((*shape[:-1], 2 * shape[-1]), device="cuda",
                               dtype=torch.bfloat16)[..., ::2]
        if layout == "misaligned":
            count = shape[-1] if len(shape) == 1 else shape[0] * shape[1]
            return torch.zeros(count + 1, device="cuda", dtype=torch.bfloat16)[1:].view(shape)
        return torch.zeros(shape, device="cuda", dtype=torch.bfloat16)

    shape = (batch, HIDDEN_SIZE)
    return tensor(shape), tensor(shape), tensor((HIDDEN_SIZE,)), tensor(shape)


def trace_call(tensors, trace_path):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run(*tensors)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    events = json.loads(trace_path.read_text())["traceEvents"]
    return [event["args"] for event in events if event.get("cat") == "kernel"]


def main():
    cases = [("aligned", batch, ALIGNED_FOOTPRINTS.get(batch)) for batch in CARD_BATCHES]
    cases.extend([("strided", 34, (34, 128)), ("misaligned", 7, (7, 128))])
    passed = True
    with TemporaryDirectory(dir=ROOT) as directory:
        trace_path = Path(directory) / "launch.json"
        for layout, batch, expected in cases:
            tensors = make_tensors(batch, layout)
            run(*tensors)
            torch.cuda.synchronize()
            if expected is not None:
                records = trace_call(tensors, trace_path)
                grid, block = expected
                actual = [(r.get("grid"), r.get("block")) for r in records]
                passed &= actual == [([grid, 1, 1], [block, 1, 1])]
                resources = [(r.get("registers per thread"), r.get("shared memory")) for r in records]
                print(f"{layout} B={batch} launches={actual} resources={resources}", flush=True)
            del tensors
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
