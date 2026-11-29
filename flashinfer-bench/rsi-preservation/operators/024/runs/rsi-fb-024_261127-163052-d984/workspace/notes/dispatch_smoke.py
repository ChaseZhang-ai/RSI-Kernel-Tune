"""Trace the public RMSNorm entry on the card and on layout boundary cases."""

from contextlib import contextmanager
from pathlib import Path
import sys

import torch
from cupti import cupti

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
import leaderboard as card


@contextmanager
def cuda_kernel_trace():
    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    launches = []

    def request():
        return 8 * 1024 * 1024, 0

    def complete(activities):
        for activity in activities:
            if activity.kind == kind:
                launches.append((
                    activity.name,
                    (activity.grid_x, activity.grid_y, activity.grid_z),
                    (activity.block_x, activity.block_y, activity.block_z),
                    activity.registers_per_thread,
                    activity.static_shared_memory,
                    activity.dynamic_shared_memory,
                    activity.local_memory_per_thread,
                ))

    cupti.activity_enable(kind)
    cupti.activity_register_callbacks(request, complete)
    try:
        yield launches
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()


def verify_launch(launches, args, expected):
    torch.cuda.synchronize()
    cupti.activity_flush_all(0)
    launches.clear()
    kernel.run(*args)
    torch.cuda.synchronize()
    cupti.activity_flush_all(0)
    if expected is None:
        assert not launches, launches
        return "no kernel"

    assert len(launches) == 1, launches
    name, grid, block, registers, static, dynamic, local = launches[0]
    specialization, expected_grid, threads = expected
    assert name == specialization and grid == expected_grid, launches
    assert block == (threads, 1, 1), launches
    assert 0 < registers <= 255 and threads <= 1024, launches
    registers_per_warp = ((registers * 32 + 255) // 256) * 256
    assert registers_per_warp * (threads // 32) <= 65_536, launches
    assert static <= 48 * 1024 and static + dynamic <= 227 * 1024, launches
    return f"{name} {grid}x{threads} reg={registers} smem={static}+{dynamic} local={local}"


def smoke_card(launches, device):
    expected = {
        "wl1": ("_rms_rows", (1, 4, 1), 256),
        "wl0": ("_rms_rows", (6, 4, 1), 256),
        "wl2": ("_rms_rows", (34, 4, 1), 128),
        "wl3": ("_rms_rows", (79, 2, 1), 128),
        "wl4": ("_rms_stream", (8127, 1, 1), 256),
        "wl5": ("_rms_stream", (6192, 1, 1), 256),
        "wl6": ("_rms_rows", (64, 2, 1), 128),
    }
    views = {view["_wl_name"]: view for view in card.workload_views(card.load_problem())}
    assert views.keys() == expected.keys()
    for name, geometry in expected.items():
        view = views[name]
        torch.manual_seed(card.SOL_SEED)
        inputs = card.gen_inputs(view, device)
        outputs = card.allocate_outputs(view, device)
        args = inputs + outputs
        result = verify_launch(launches, args, geometry)
        shifted = card._Shifted(args, 2, card.SOL_SEED)
        first, second = shifted.next(), shifted.next()
        assert all(a.data_ptr() != b.data_ptr() for a, b in zip(first, second))
        verify_launch(launches, second, geometry)
        tag = f"{name} {view['workload']['uuid']}" if name == "wl1" else name
        print(f"{tag} {result} shifted=ok")


def smoke_layouts(launches, device):
    batch, width = 81, 2048
    fallback = ("_rms_rows", (batch, 1, 1), 128)
    x = torch.ones((batch, width), device=device, dtype=torch.bfloat16)
    weight = torch.ones((width,), device=device, dtype=torch.bfloat16)
    storage = torch.full((batch + 1, width), float("nan"), device=device, dtype=x.dtype)
    output = storage[:batch]
    odd_stream = ("_rms_stream", (41, 1, 1), 256)
    result = verify_launch(launches, (x, weight, output), odd_stream)
    assert not torch.isnan(output).any().item(), "odd tile left output unwritten"
    assert torch.isnan(storage[batch]).all().item(), "odd tile wrote past the destination"
    print(f"odd aligned {result} tail=ok")

    for index, label in enumerate(("input", "weight", "output")):
        output.fill_(float("nan"))
        args = [x, weight, output]
        base = torch.empty(args[index].numel() + 1, device=device, dtype=x.dtype)
        view = base[1:].view_as(args[index])
        view.copy_(args[index])
        args[index] = view
        assert [i for i, arg in enumerate(args) if arg.data_ptr() % 32] == [index]
        result = verify_launch(launches, args, fallback)
        assert not torch.isnan(args[2]).any().item(), label
        print(f"unaligned {label} {result} writes=ok")

    x_aligned16 = torch.ones(batch * width + 8, device=device, dtype=x.dtype)[8:].view_as(x)
    assert x_aligned16.data_ptr() % 32 == 16
    result = verify_launch(launches, (x_aligned16, weight, output), fallback)
    print(f"16-byte input {result}")

    x = torch.ones((batch, width * 2), device=device, dtype=torch.bfloat16)[:, ::2]
    weight = torch.ones((width * 2,), device=device, dtype=torch.bfloat16)[::2]
    storage = torch.full((batch, width * 2), float("nan"), device=device, dtype=x.dtype)
    output = storage[:, ::2]
    result = verify_launch(launches, (x, weight, output), fallback)
    assert not torch.isnan(output).any().item(), "strided output left elements unwritten"
    assert torch.isnan(storage[:, 1::2]).all().item(), "strided output wrote padding"
    print(f"strided {result} writes=ok")
    print(f"empty {verify_launch(launches, (x[:0], weight, output[:0]), None)}")


if __name__ == "__main__":
    device = torch.device("cuda")
    print("priority wl1 batch=1 uuid=b8b3dda7-8959-4a11-bd6a-59863bc6fffc")
    with cuda_kernel_trace() as launches:
        smoke_card(launches, device)
        smoke_layouts(launches, device)
    print("PROBE PASS max_diff=n/a")
