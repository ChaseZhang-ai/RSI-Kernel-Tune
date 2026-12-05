"""Verify packed-stream lowering, vector mapping, and the odd-tail store."""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _load_16_bf16, _rms_stream, run


@triton.jit
def _check_vector_load(X, Y):
    vector = tl.arange(0, 256)
    words = _load_16_bf16(X + vector * 8, ".L1::no_allocate")
    for word in tl.static_range(8):
        tl.store(Y + vector * 8 + word, words[word])


def _report(passed, max_diff="n/a"):
    verdict = "PASS" if passed else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}", flush=True)


def _smoke():
    for batch in (6, 1, 34, 79, 16254, 12383, 64, 0):
        x = torch.zeros((batch, 2048), device="cuda", dtype=torch.bfloat16)
        w = torch.ones(2048, device=x.device, dtype=x.dtype)
        run(x, w, torch.empty_like(x))
        torch.cuda.synchronize()
    x = torch.zeros((80, 4096), device="cuda", dtype=torch.bfloat16)
    w = torch.ones(4096, device=x.device, dtype=x.dtype)
    run(x[:, ::2], w[::2], torch.empty_like(x)[:, ::2])
    torch.cuda.synchronize()
    _report(True)


def _verify_load():
    source = torch.arange(2048, device="cuda", dtype=torch.int32)
    actual = torch.empty_like(source)
    compiled = _check_vector_load[(1,)](source, actual, num_warps=8, num_stages=1)
    torch.cuda.synchronize()
    error = (source.to(torch.int64) - actual.to(torch.int64)).abs().max().item()
    has_vector_load = "ld.global.L1::no_allocate.v8.u32" in compiled.asm["ptx"]
    _report(error == 0 and has_vector_load, error)


def _verify_stream(batch):
    hidden = 2048
    canary = 32.0
    columns = torch.arange(hidden, device="cuda")
    rows = torch.arange(batch, device=columns.device)[:, None]
    x = (((rows * 3 + columns * 7) % 37 - 18) * 0.0625).to(torch.bfloat16)
    weight = (((columns * 11) % 41 - 20) * 0.0625).to(torch.bfloat16)
    storage = torch.full((batch + 1, hidden), canary, device=x.device, dtype=x.dtype)
    output = storage[:batch]
    grid = (triton.cdiv(batch, 2),)
    compiled = _rms_stream[grid](
        x, weight, output, batch, ROWS=2, HIDDEN=hidden, EVEN_TILE=batch % 2 == 0,
        num_warps=8, num_stages=1, enable_fp_fusion=False,
    )
    torch.cuda.synchronize()

    ptx = compiled.asm["ptx"]
    opcodes = (
        "ld.global.L1::no_allocate.v8.u32",
        "ld.global.nc.L1::evict_last.v8.u32",
        "st.global.L1::no_allocate.v8.u32",
        "fma.rn.f32x2",
        "add.rn.f32x2",
        "mul.rn.f32x2",
        "cvt.rn.bf16x2.f32",
    )
    present = tuple(opcode for opcode in opcodes if opcode in ptx)
    print(
        f"batch={batch} grid={grid} warps={compiled.metadata.num_warps} "
        f"regs={compiled.n_regs} spills={compiled.n_spills} opcodes={present}",
        flush=True,
    )
    _report(
        present == opcodes and compiled.metadata.num_warps == 8
        and 0 < compiled.n_regs <= 255 and compiled.n_spills == 0
    )

    xf = x.float()
    scale = torch.rsqrt(xf.square().mean(dim=1, keepdim=True) + 1e-6)
    expected = ((xf * scale) * weight.float()).to(output.dtype).float()
    error = (output.float() - expected).abs()
    in_tolerance = (error <= 0.01 + 0.01 * expected.abs()).all().item()
    _report(in_tolerance, error.nan_to_num(nan=float("inf")).max().item())

    canary_error = (storage[batch].float() - canary).abs()
    _report((canary_error == 0).all().item(), canary_error.max().item())


if __name__ == "__main__":
    _verify_load()
    _smoke()
    _verify_stream(16254)
    _verify_stream(12383)
