"""Exercise actual Python kernel bodies with CPU tensor semantics and mock launches."""
import ast
from pathlib import Path
import os
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

import baseline
import kernel
from verify_lowering import STRIDES


class Pointer:
    def __init__(self, data, offset=0):
        self.data = data
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.data, self.offset + offset)


class CpuGluon:
    constexpr = int
    bfloat16 = torch.bfloat16
    float32 = torch.float32
    exp2 = staticmethod(torch.exp2)
    log2 = staticmethod(torch.log2)
    where = staticmethod(torch.where)
    broadcast = staticmethod(torch.broadcast_tensors)
    sum = staticmethod(torch.sum)

    def __init__(self):
        self.tile = 0
        self.head = 0

    def program_id(self, axis):
        return (self.tile, self.head)[axis]

    @staticmethod
    def minimum(a, b):
        return min(a, b)

    @staticmethod
    def arange(start, stop, layout):
        return torch.arange(start, stop)

    @staticmethod
    def max(x, axis):
        return torch.amax(x, axis)

    @staticmethod
    def full(shape, value, dtype, layout):
        return torch.full(shape, value, dtype=dtype)

    @staticmethod
    def load(pointer, mask, other):
        indices, mask = torch.broadcast_tensors(pointer.offset, mask)
        result = torch.full(indices.shape, other, dtype=pointer.data.dtype)
        result[mask] = pointer.data[indices[mask]]
        return result

    @staticmethod
    def store(pointer, value, mask):
        indices, mask = torch.broadcast_tensors(pointer.offset, mask)
        pointer.data[indices[mask]] = value[mask]

    @staticmethod
    def convert_layout(x, layout):
        return x

    @staticmethod
    def layout(*args, **kwargs):
        return None

    NVMMADistributedLayout = DotOperandLayout = BlockedLayout = SliceLayout = layout


def run_widths(cpu):
    def watch(*args):
        seen.append(args[-1])

    counts = dict.fromkeys((16, 32, 64), 0)
    with patch.multiple(kernel, gl=cpu, _short_warp_tile=watch):
        for nq in range(1, 65):
            for nk in range(9, 65):
                seen = []
                padded = next(n for n in counts if nk <= n)
                for cpu.tile in range((nq + 15) // 16):
                    largest = min((cpu.tile + 1) * 16, nq) + nk - nq
                    expected = (next(n for n in counts if largest <= n)
                                if padded == 64 else padded)
                    kernel._short_warp.fn(None, None, None, None, None,
                                          1.0, (), nq, nk, 16, padded)
                    assert seen[-1] == expected, (nq, nk, cpu.tile, seen[-1], expected)
                    counts[expected] += 1
    return counts


def make_view(shape, strides, dtype, offset):
    span = 1 + sum((size - 1) * stride for size, stride in zip(shape, strides, strict=True))
    storage = torch.full((span + offset + 5,), -77, dtype=dtype)
    return Pointer(storage, offset), storage.as_strided(shape, strides, offset)


def run_numeric(cpu, nq, nk, variant, special=False):
    strides = STRIDES[variant]
    shapes = ((nq, 32, 128), (nk, 4, 128), (nk, 4, 128), (nq, 32, 128), (nq, 32))
    layouts = (strides[:3], strides[3:6], strides[6:9], strides[9:12], strides[12:])
    dtypes = (torch.bfloat16,) * 4 + (torch.float32,)
    offset = 0 if variant == "contiguous" else 3
    tensors = [make_view(shape, layout, dtype, offset)
               for shape, layout, dtype in zip(shapes, layouts, dtypes, strict=True)]
    (qp, q), (kp, k), (vp, v), (op, output), (lp, lse) = tensors
    rng = torch.Generator().manual_seed(6016)
    for tensor in (q, k, v):
        tensor.copy_(torch.randn(tensor.shape, generator=rng) * 0.375)
    if special:
        k[:, 0, :] = 1
        q[0, 0, 0] = float("inf")
        q[1, 0, 0] = float("-inf")
        q[2, 0, 0] = float("nan")
        v[1, 1, 0] = float("inf")
        v[0, 2, 2] = float("-inf")
        v[0, 3, 1] = float("nan")
    scale = 0.125
    padded = next(n for n in (16, 32, 64) if nk <= n)

    def mma(lhs, rhs, acc):
        return acc + lhs.float() @ rhs.float()

    with patch.multiple(kernel, gl=cpu, _short_warp_tile=kernel._short_warp_tile.fn, mma_v2=mma):
        for cpu.tile in range((nq + 15) // 16):
            for cpu.head in range(32):
                kernel._short_warp.fn(qp, kp, vp, op, lp, scale, strides, nq, nk, 16, padded)

    # Independent per-row reference slices visible keys for the reductions.
    for row in range(nq):
        limit = max(0, nk - nq + row + 1)
        for head in range(32):
            if limit == 0:
                assert torch.isnan(output[row, head]).all()
                assert torch.isneginf(lse[row, head])
                continue
            group = head // 8
            logits = (k[:limit, group].float() @ q[row, head].float()) * scale
            peak = logits.max()
            probability = torch.exp2(logits - peak)
            normalization = probability.sum()
            expected_lse = peak + normalization.log2()
            padded_probability = torch.zeros(nk, dtype=torch.bfloat16)
            padded_probability[:limit] = probability.to(torch.bfloat16)
            # The seed PV includes masked zero weights in its IEEE multiplication.
            expected_o = (padded_probability.float()[:, None] * v[:, group].float()).sum(0) / normalization
            torch.testing.assert_close(lse[row, head], expected_lse, equal_nan=True, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(output[row, head], expected_o.bfloat16(),
                                       equal_nan=True, atol=1e-5, rtol=0.008)

    for pointer, tensor in ((op, output), (lp, lse)):
        covered = torch.zeros_like(pointer.data, dtype=torch.bool)
        covered.as_strided(tensor.shape, tensor.stride(), pointer.offset).fill_(True)
        assert torch.all(pointer.data[~covered] == -77)


class LaunchSpy:
    def __init__(self, calls, name):
        self.calls = calls
        self.name = name

    def __getitem__(self, grid):
        def capture(*args, **options):
            self.calls.append((self.name, grid, args, options))
        return capture


def check_seed_dispatch():
    calls = []
    names = ("_one_key", "_tiny", "_single_sequence", "_packed")
    spies = {name: LaunchSpy(calls, name) for name in names}
    spies["_descriptor_eligible"] = lambda *_: False
    cases = ((0, 34, 1, None), (1, 1, 1, "_one_key"), (6, 6, 1, "_tiny"),
             (34, 34, 1, "_single_sequence"), (34, 0, 1, "_packed"),
             (34, 34, 2, "_packed"), (80, 80, 1, "_packed"), (512, 512, 1, "_packed"))
    for nq, nk, batch, expected in cases:
        q = torch.empty((nq, 32, 128), dtype=torch.bfloat16)
        k = torch.empty((nk, 4, 128), dtype=torch.bfloat16)
        v = torch.empty_like(k)
        qo = torch.empty((batch + 1) * 2, dtype=torch.int32)[::2]
        ko = torch.empty_like(qo)
        output = torch.empty_like(q)
        lse = torch.empty((nq, 32), dtype=torch.float32)
        args = q, k, v, qo, ko, 0.125, output, lse
        with patch.multiple(baseline, **spies), patch.multiple(kernel, **spies):
            calls.clear()
            baseline.run(*args)
            original = calls[:]
            calls.clear()
            assert kernel.run(*args) is None
            assert calls == original
            assert [call[0] for call in calls] == ([expected] if expected else [])


def check_seed_bodies():
    root = Path(__file__).resolve().parent

    def definitions(filename):
        return {node.name: ast.dump(node) for node in ast.parse((root / filename).read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name != "run"}

    reused = definitions("baseline.py")
    candidate = definitions("kernel.py")
    assert all(candidate[name] == body for name, body in reused.items())
    return len(reused)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cpu = CpuGluon()
    print("PASS causal width for all 3,584 legal short length pairs:", run_widths(cpu))
    cases = ((16, 13, "contiguous"), (23, 23, "strided"), (34, 34, "contiguous"),
             (64, 34, "strided"), (16, 64, "strided"), (33, 19, "strided"))
    for case in cases:
        run_numeric(cpu, *case)
    run_numeric(cpu, 34, 34, "strided", special=True)
    print("PASS 6 finite cases and 1 NaN/Inf case across all 32 heads, with output padding checks")
    check_seed_dispatch()
    print("PASS 8 seed dispatch cases including empty Q, empty KV, tiny, short and packed")
    print(f"PASS {check_seed_bodies()} inherited function bodies match the seed AST")
    print("LIMIT CPU emulation ignores lane layout and CUDA floating-point instruction behavior")
