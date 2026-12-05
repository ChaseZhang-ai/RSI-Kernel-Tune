"""Exercise the live RMSNorm routes and their ownership contracts."""

import re
import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


HIDDEN = 2048
DTYPE = torch.bfloat16
DEVICE = "cuda"
CANARY = -16.0


class LaunchTrace:
    def __init__(self, fn, launches):
        self.fn = fn
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.fn[grid](*args, **kwargs)
            self.launches.append((self.fn.__name__, grid, kwargs, compiled))
            return compiled

        return launch


def check_launch(x, w, y, name, grid, warps, even=None):
    launches = []
    rows = LaunchTrace(kernel._rms_rows, launches)
    stream = LaunchTrace(kernel._rms_stream, launches)
    with patch.multiple(kernel, _rms_rows=rows, _rms_stream=stream):
        kernel.run(x, w, y)
        torch.cuda.synchronize()

    assert len(launches) == 1, launches
    actual_name, actual_grid, kwargs, compiled = launches[0]
    assert (actual_name, actual_grid, compiled.metadata.num_warps) == (name, grid, warps)
    assert compiled.metadata.num_stages == 1
    assert not kwargs["enable_fp_fusion"]
    if even is not None:
        assert kwargs["EVEN_TILE"] == even
    print(
        f"smoke batch={x.shape[0]} kernel={name} grid={grid} warps={warps} "
        f"shared={compiled.metadata.shared} regs={compiled.n_regs} "
        f"spills={compiled.n_spills}", flush=True,
    )
    return compiled


def smoke():
    cases = (
        (6, "_rms_rows", (6, 4), 8, None),
        (1, "_rms_rows", (1, 4), 8, None),
        (34, "_rms_rows", (34, 4), 4, None),
        (79, "_rms_rows", (79, 2), 4, None),
        (16254, "_rms_stream", (8127,), 8, True),
        (12383, "_rms_stream", (6192,), 8, False),
        (64, "_rms_rows", (64, 2), 4, None),
    )
    packed_artifacts = []
    for batch, name, grid, warps, even in cases:
        x = torch.ones((batch, HIDDEN), device=DEVICE, dtype=DTYPE)
        w = torch.ones(HIDDEN, device=DEVICE, dtype=DTYPE)
        y = torch.empty_like(x)
        compiled = check_launch(x, w, y, name, grid, warps, even)
        if batch == 1:
            clones = (x.clone(), w.clone(), torch.empty_like(y))
            assert all(a.data_ptr() != b.data_ptr() for a, b in zip((x, w, y), clones))
            check_launch(*clones, name, grid, warps)
        if even is not None:
            packed_artifacts.append((compiled.asm["ptx"], even))

    x = torch.ones((3, 2 * HIDDEN), device=DEVICE, dtype=DTYPE)[:, ::2]
    w = torch.ones(3 * HIDDEN, device=DEVICE, dtype=DTYPE)[::3]
    y = torch.empty((3, 4 * HIDDEN), device=DEVICE, dtype=DTYPE)[:, ::4]
    check_launch(x, w, y, "_rms_rows", (3, 1), 4)
    for batch, shards, warps in ((6, 4, 8), (80, 1, 4)):
        x = torch.ones(batch * HIDDEN + 1, device=DEVICE, dtype=DTYPE)[1:].view(batch, HIDDEN)
        y = torch.empty_like(x)
        assert x.is_contiguous() and x.data_ptr() % 32 != 0
        check_launch(x, w.contiguous(), y, "_rms_rows", (batch, shards), warps)
    return packed_artifacts


def check_packed_ptx(artifacts):
    for ptx, even in artifacts:
        activation = "ld.global.L1::no_allocate.v8.u32"
        weight = "ld.global.nc.L1::evict_last.v8.u32"
        store = "st.global.L1::no_allocate.v8.u32"
        instructions = (activation, weight, store, "fma.rn.f32x2", "add.rn.f32x2", "mul.rn.f32x2")
        assert all(instruction in ptx for instruction in instructions), instructions
        store_lines = [line.strip() for line in ptx.splitlines() if store in line]
        assert all(bool(re.match(r"@\S+\s", line)) == (not even) for line in store_lines)
        print(f"packed even={even} instructions={','.join(instructions)}", flush=True)


def reference(x, w):
    values = x.double()
    scale = (values.square().mean(dim=1, keepdim=True) + 1e-6).rsqrt()
    return (values * scale * w.double()).to(DTYPE)


def measure_error(contract, actual, expected):
    error = (actual.float() - expected.float()).abs().amax().item()
    print(f"contract={contract}", flush=True)
    return error


def check_shard():
    width = HIDDEN // 4
    x = torch.ones((1, HIDDEN), device=DEVICE, dtype=DTYPE)
    w = torch.ones(HIDDEN, device=DEVICE, dtype=DTYPE)
    y = torch.empty_like(x)
    expected = torch.full_like(y, CANARY)
    errors = []
    for rest in (1.0, -2.0):
        x[:, width:] = rest
        y.fill_(CANARY)
        kernel._rms_rows[(1, 1)](
            x, w, y, None, None, X_COL=1, W_COL=1, Y_COL=1, DENSE_ROW_STRIDE=0,
            SHARDS=4, HIDDEN=HIDDEN, num_warps=8, num_stages=1, enable_fp_fusion=False,
        )
        torch.cuda.synchronize()
        expected[:, :width] = reference(x, w)[:, :width]
        errors.append(measure_error(f"owned shard with unowned activation {rest}", y, expected))
    return errors


def check_packed_pair_and_tail():
    batch = 81
    cols = torch.arange(HIDDEN, device=DEVICE)
    w = torch.where(cols % 2 == 0, 1, -1) * ((cols % 7 + 1) * 0.125)
    w = w.to(DTYPE)
    x = torch.zeros((batch, HIDDEN), device=DEVICE, dtype=DTYPE)
    x[-2] = torch.where(cols % 2 == 0, -1.0, 0.25)
    x[-1] = torch.where(cols % 2 == 0, 0.5, 2.0)
    storage = torch.full((batch + 1, HIDDEN), CANARY, device=DEVICE, dtype=DTYPE)
    check_launch(x, w, storage[:batch], "_rms_stream", (41,), 8, False)
    return (
        measure_error("packed pair ordering and independent tail rows", storage[:batch], reference(x, w)),
        measure_error("odd-tile destination canary", storage[batch], torch.full_like(w, CANARY)),
    )


if __name__ == "__main__":
    try:
        check_packed_ptx(smoke())
        errors = (*check_shard(), *check_packed_pair_and_tail())
    except AssertionError:
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
    print("PROBE PASS max_diff=n/a", flush=True)  # Synchronized launch and dispatch.
    print("PROBE PASS max_diff=n/a", flush=True)  # Live packed instruction forms.
    for error in errors:
        print(f"PROBE {'PASS' if error == 0.0 else 'FAIL'} max_diff={error}", flush=True)
