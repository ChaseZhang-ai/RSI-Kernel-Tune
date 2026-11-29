"""Synchronized launch and split-slot checks for B200 submissions 107813 and 107429."""

import inspect
import linecache
from contextlib import ExitStack
from unittest.mock import patch

import torch

import kernel
from eval.leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


FIXTURES = {
    "wl37": ("f4367b30-b3e2-4e11-8554-e10602245b1d", 439, 24, 438),
    "wl46": ("1c3743b9-d48e-453a-a023-9b52b1b73989", 601, 72, 599),
}
REPRESENTATIVES = ("wl0", "wl1", "wl2", "wl3", "wl6", "wl9", "wl13", "wl15", "wl22")


class CaptureLaunch:
    def __init__(self, fn, calls):
        self.fn = fn
        self.calls = calls

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.fn[grid](*args, **kwargs)
            self.calls.append((self.fn.__name__, grid, args, kwargs, compiled))
            return compiled

        return launch


def smoke(inputs, outputs, seed=False):
    calls = []
    with ExitStack() as stack:
        for name in ("_small", "_decode", "_merge"):
            stack.enter_context(patch.object(kernel, name, CaptureLaunch(getattr(kernel, name), calls)))
        if seed:
            stack.enter_context(patch.object(kernel, "_wide_merge_eligible", return_value=False))
        kernel.run(*inputs, *outputs)
        torch.cuda.synchronize()
    return calls


def replace_once(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after, 1)


def traced_kernels():
    # Insert diagnostic stores at the live producer store and merge load sites.
    # Launch the unmodified kernels separately to certify their actual lowering.
    decode = inspect.getsource(kernel._decode.fn)
    decode = replace_once(decode, "def _decode(", "def trace_decode(WriteOwner, WriteCount, ")
    decode = replace_once(
        decode,
        "            tl.store(Partial",
        "            tl.atomic_add(WriteCount + slot, 1, sem='relaxed')\n"
        "            tl.store(WriteOwner + slot, row)\n"
        "            tl.store(Partial",
    )
    merge = inspect.getsource(kernel._merge.fn)
    merge = replace_once(merge, "def _merge(", "def trace_merge(ReadSlot, CAP: tl.constexpr, ")
    merge = replace_once(
        merge,
        "        maxima = tl.load",
        "        trace_offset = ((row * 16 + h) * (512 // D) + part) * CAP + offset + i\n"
        "        tl.store(ReadSlot + trace_offset, slot, live & (offset + i < CAP))\n"
        "        maxima = tl.load",
    )
    source = decode + "\n\n" + merge
    filename = "<split_dispatch_trace>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    scope = vars(kernel).copy()
    exec(compile(source, filename, "exec"), scope)
    return scope["trace_decode"], scope["trace_merge"]


def check_resources(compiled):
    meta = compiled.metadata
    shared = meta.shared
    tmem = getattr(meta, "tmem_size", 0)
    warps = meta.num_warps
    registers = compiled.n_regs
    # Round the register allocation per warp and shared allocation per CTA.
    registers_per_cta = ((registers + 7) // 8) * 8 * 32 * warps
    shared_per_cta = ((shared + 255) // 256) * 256
    residents = min(
        32, 64 // warps, 2048 // (32 * warps),
        65536 // max(1, registers_per_cta),
        (228 * 1024) // max(1, shared_per_cta),
        512 // max(1, tmem),
    )
    assert meta.num_ctas == 1 and warps * 32 <= 1024
    assert registers <= 255 and shared <= 227 * 1024 and tmem <= 512 and residents > 0
    return (registers, shared, tmem, compiled.n_spills, residents)


def check_slots(calls, offsets, fixture, trace_decode, trace_merge, seed):
    (_, pgrid, pargs, pkw, pbin), (_, mgrid, margs, mkw, mbin) = calls
    assert [call[0] for call in calls] == ["_decode", "_merge"]
    batch, chunk, tile = pargs[-3:]
    _, mchunk, msize, width, single_pass = margs[-5:]
    _, cap, longest, highest = FIXTURES[fixture]
    route = (8, 512, 4, 3) if seed else (32, 128, 4, 1)
    assert pgrid == (cap,) and (batch, chunk, tile) == (64, 128, 32)
    assert pkw == {"num_warps": 4, "num_stages": 3}
    assert (msize, width, mkw["num_warps"], mkw["num_stages"]) == route
    assert mgrid == (batch, 16, 512 // width) and mchunk == chunk and not single_pass
    assert pbin.metadata.shared <= kernel._WIDE_SHARED_LIMIT
    assert mbin.metadata.shared <= 48 * 1024
    assert pargs[6] is margs[1] and pargs[7] is margs[2]
    assert pargs[6].shape == (cap, 16, 512) and pargs[6].dtype == torch.bfloat16
    assert pargs[7].shape == (cap, 32) and pargs[7].dtype == torch.float32

    owner = torch.full((cap,), -1, dtype=torch.int32)
    writes = torch.zeros_like(owner)
    reads = torch.full((*mgrid, cap), -1, dtype=torch.int32)
    counts = []
    for row, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        # Advance through the frozen CSR interval and assign the row's live slots.
        slots = [row + begin // chunk + i for i, _ in enumerate(range(begin, end, chunk))]
        counts.append(len(slots))
        if slots:
            assert 0 <= slots[0] <= slots[-1] < cap
            assert (owner[slots] == -1).all()
            owner[slots] = row
            writes[slots] = 1
            reads[row, :, :, :len(slots)] = torch.tensor(slots, dtype=torch.int32)
    assert max(counts) == longest and int(writes.nonzero()[-1].item()) == highest

    observed_owner = torch.full_like(owner, -1, device="cuda")
    observed_writes = torch.zeros_like(observed_owner)
    observed_reads = torch.full_like(reads, -1, device="cuda")
    trace_decode[pgrid](observed_owner, observed_writes, *pargs, **pkw)
    trace_merge[mgrid](observed_reads, cap, *margs, **mkw)
    torch.cuda.synchronize()
    assert torch.equal(observed_owner.cpu(), owner)
    assert torch.equal(observed_writes.cpu(), writes)
    assert torch.equal(observed_reads.cpu(), reads)
    print(f"{fixture} {'seed' if seed else 'candidate'} "
          f"producer={pgrid}/{(tile, chunk, 4, 3)} merge={mgrid}/{route} "
          f"slot_capacity={cap} longest_row_splits={longest} highest_live_slot={highest} "
          f"producer_resources={check_resources(pbin)} merge_resources={check_resources(mbin)}")


def main():
    views = {v["_wl_name"]: v for v in workload_views(load_problem())}
    traces = traced_kernels()
    torch.manual_seed(200)
    for name in REPRESENTATIVES:
        view = views[name]
        inputs = gen_inputs(view, "cuda")
        outputs = allocate_outputs(view, "cuda")
        calls = smoke(inputs, outputs)
        for fn, grid, _, _, compiled in calls:
            print(f"{name} {fn} grid={grid} resources={check_resources(compiled)}")
        del calls, inputs, outputs

    for name, (uuid, _, _, _) in FIXTURES.items():
        view = views[name]
        assert view["workload"]["uuid"] == uuid
        inputs = gen_inputs(view, "cuda")
        outputs = allocate_outputs(view, "cuda")
        offsets = inputs[4].tolist()
        for tensor in [*inputs[:6], *outputs]:
            print(f"{name} dtype={tensor.dtype} shape={tuple(tensor.shape)} "
                  f"stride={tensor.stride()} address_mod_16={tensor.data_ptr() % 16}")
        for seed in (True, False):
            check_slots(smoke(inputs, outputs, seed=seed), offsets, name, *traces, seed)
            print("PROBE PASS max_diff=n/a")
        # Exercise the natural fallback with the same contents at a valid
        # int32 address that lacks the candidate's 16-byte alignment.
        misaligned = torch.empty(inputs[5].numel() + 1, device="cuda", dtype=torch.int32)[1:]
        misaligned.copy_(inputs[5])
        assert misaligned.data_ptr() % 16
        calls = smoke([*inputs[:5], misaligned, inputs[6]], outputs)
        assert calls[-1][2][-3:] == (8, 512, False)
        print(f"{name} alignment fallback merge={calls[-1][1]}/(8, 512, 4, 3)")
        print("PROBE PASS max_diff=n/a")
        del calls, misaligned, inputs, outputs


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("PROBE FAIL max_diff=n/a")
        raise
