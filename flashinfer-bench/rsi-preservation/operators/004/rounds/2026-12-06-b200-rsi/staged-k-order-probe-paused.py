"""Trace the K coordinates at both TMA call sites of the staged producer."""

import hashlib
import linecache
from pathlib import Path
import sys
from types import ModuleType

import torch


KERNEL_PATH = Path(__file__).resolve().parents[1] / "kernel.py"
ROTATED = ("# Spread simultaneous TMA requests across K sectors.\n"
           "            k_step = (step + tile * 5) % (2048 // BK)")
ASCENDING = "k_step = step"


def replace(source, old, new, count=1):
    assert source.count(old) == count, old
    return source.replace(old, new)


def instrument(source):
    state = "a, b, c, sa, sb, filled, freed, acc, done, released, M"
    source = replace(source, state + " = state", state + ", trace = state", count=3)
    source = replace(source, "_barriers(2), _barriers(2), M),)",
                     "_barriers(2), _barriers(2), M, trace),)")
    source = replace(source, "M, STAGES: gl.constexpr):", "M, STAGES: gl.constexpr, trace):")
    source = replace(source, "def _staged_launch(A, B, C):", "def _staged_launch(A, B, C, trace):")
    source = replace(source, "    _staged[(min(sm_count, tiles),)](",
                     "    return _staged[(min(sm_count, tiles),)](")
    source = replace(source, "C, m, stages, num_warps=warps)",
                     "C, m, stages, trace, num_warps=warps)")
    source = replace(source, "            bar = filled.index(slot)",
                     "            trace_index = (tile * (2048 // BK) + step) * 2\n"
                     "            bar = filled.index(slot)")
    for operand, row, index in (("a", "tile * BM", 0), ("b", "0", 1)):
        call = (f"tma.async_copy_global_to_shared({operand}, [{row}, k_step * BK], "
                f"bar, s{operand}.index(slot))")
        source = replace(source, call,
                         f"{operand}_k_coord = k_step * BK\n"
                         f"            gl.store(trace + trace_index + {index}, {operand}_k_coord)\n"
                         f"            tma.async_copy_global_to_shared({operand}, [{row}, {operand}_k_coord], "
                         f"bar, s{operand}.index(slot))")
    return source


def load_probe(source, label):
    # Give inspect.getsource access to the generated JIT functions without writing files.
    module = ModuleType(f"staged_k_order_{label}")
    module.__file__ = f"{KERNEL_PATH}.{label}.probe"
    sys.modules[module.__name__] = module
    traced = instrument(source)
    linecache.cache[module.__file__] = (len(traced), None, traced.splitlines(keepends=True), module.__file__)
    exec(compile(traced, module.__file__, "exec"), module.__dict__)
    return module


def main():
    seed = KERNEL_PATH.read_text()
    sources = (("rotated", seed), ("ascending", replace(seed, ROTATED, ASCENDING)))
    weights = torch.zeros((128, 2048), dtype=torch.float16, device="cuda")
    max_diff = 0.0

    for label, source in sources:
        module = load_probe(source, label)
        source_hash = hashlib.sha256(source.encode()).hexdigest()
        for rows, bm, bk, stages in ((8828, 64, 128, 4), (16294, 128, 64, 6)):
            assert module._STAGED_CONFIGS[rows > 9216][:3] == (bm, bk, stages)
            tiles, beats = (rows + bm - 1) // bm, 2048 // bk
            assert rows % bm and ((tiles - 1) * 5) % beats
            activations = torch.zeros((rows, 2048), dtype=torch.float16, device="cuda")
            output = torch.empty((rows, 128), dtype=torch.float16, device="cuda")
            trace = torch.full((tiles, beats, 2), -1, dtype=torch.int32, device="cuda")
            compiled = module._staged_launch(activations, weights, output, trace)
            actual = trace.cpu()
            step = torch.arange(beats)[None, :]
            offset = torch.arange(tiles)[:, None] * 5 if label == "rotated" else 0
            expected = ((step + offset) % beats)[:, :, None] * bk
            max_diff = max(max_diff, (actual - expected).abs().max().item())

            ptx = compiled.asm["ptx"]
            assert ptx.count("cp.async.bulk.tensor.2d.") >= 2
            for tile in (1, tiles - 1):
                sectors = actual[tile].div(bk, rounding_mode="floor")
                print(f"{label} source_sha256={source_hash} M={rows} BM={bm} BK={bk} stages={stages} "
                      f"shared_bytes={compiled.metadata.shared} tile={tile} "
                      f"api=tma.async_copy_global_to_shared "
                      f"A={sectors[:, 0].tolist()} B={sectors[:, 1].tolist()}", file=sys.stderr)

    verdict = "PASS" if max_diff == 0.0 else "FAIL"
    print(f"PROBE {verdict} max_diff={float(max_diff)}", flush=True)


if __name__ == "__main__":
    main()
