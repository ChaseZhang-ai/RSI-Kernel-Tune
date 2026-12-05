"""Run the DPS entry point in the Triton CPU interpreter and trace dot shapes."""
import json

import numpy as np
import torch
import triton
import triton.language as tl
from triton.runtime import interpreter
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

import baseline
import kernel


original_dot = InterpreterBuilder.create_dot
original_patch_tensor = interpreter._patch_lang_tensor
tile_dots = []
trace = False


def bfloat_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
    if a.dtype != tl.bfloat16 or b.dtype != tl.bfloat16:
        return original_dot(self, a, b, d, input_precision, max_num_imprecise_acc)
    if trace:
        tile_dots.append((self.grid_idx, a.data.shape, b.data.shape))
    # Decode the interpreter's BF16 storage bits before NumPy matmul.
    af = (a.data.astype(np.uint32) << 16).view(np.float32)
    bf = (b.data.astype(np.uint32) << 16).view(np.float32)
    return TensorHandle(np.matmul(af, bf, dtype=d.data.dtype) + d.data, d.dtype.scalar)


InterpreterBuilder.create_dot = bfloat_dot


def patch_tensor(tensor, *scope):
    original_patch_tensor(tensor, *scope)
    # Recent NumPy requires explicit scalar extraction from single-element arrays.
    tensor.__index__ = lambda self: int(self.handle.data.item())


interpreter._patch_lang_tensor = patch_tensor
torch.manual_seed(123)
torch.set_num_threads(1)
checks = []
for q_offsets, k_offsets, strided, expected_widths in [
    ([0, 34], [0, 34], False, [16, 32, 64]),
    ([0, 34], [0, 34], True, [16, 32, 64]),
    ([0, 34], [0, 33], True, [16, 32, 64]),
    ([0, 34], [0, 35], True, [32, 64, 64]),
    ([0, 64], [0, 33], True, [16, 16, 32, 64]),
    ([0, 35], [0, 57], True, [64, 64, 64]),
    ([0, 15], [0, 33], True, [64]),
    ([0, 23], [0, 16], True, [16, 16]),
    ([0, 37], [0, 32], True, [32, 32, 32]),
    ([0, 9], [0, 0], True, []),
    ([0, 0, 3, 5], [0, 0, 2, 2], True, []),
    ([0, 0], [0, 9], True, []),
]:
    nq, nk = q_offsets[-1], k_offsets[-1]
    bf16 = torch.bfloat16
    q = torch.randn(nq, 32, 256 if strided else 128, dtype=bf16)[..., ::2 if strided else 1]
    k = torch.randn(nk, 4, 384 if strided else 128, dtype=bf16)[..., ::3 if strided else 1]
    v = (torch.randn(4, nk, 128, dtype=bf16).transpose(0, 1) if strided
         else torch.randn_like(k))
    qo = torch.tensor(q_offsets, dtype=torch.int32).repeat_interleave(2)[::2]
    ko = torch.tensor(k_offsets, dtype=torch.int32).repeat_interleave(3)[::3]

    def run(module):
        out = (torch.empty(nq, 128, 32, dtype=bf16).transpose(1, 2) if strided
               else torch.empty_like(q))
        lse = torch.empty(32, nq).T if strided else torch.empty(nq, 32)
        module.run(q, k, v, qo, ko, 0.0883883461356163, out, lse)
        return out, lse

    control_out, control_lse = run(baseline)
    tile_dots.clear()
    trace = bool(expected_widths)
    out, lse = run(kernel)
    trace = False
    expected_dots = []
    for tile, width in enumerate(expected_widths):
        for head in range(32):
            expected_dots.extend([
                ((tile, head, 0), (16, 128), (128, width)),
                ((tile, head, 0), (16, width), (width, 128)),
            ])
    assert tile_dots == expected_dots, (nq, nk, tile_dots[:2])
    torch.testing.assert_close(out, control_out, equal_nan=True)
    torch.testing.assert_close(lse, control_lse)
    for qs, qe, ks, ke in zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:]):
        if ks == ke:
            assert torch.all(out[qs:qe] == 0) and torch.all(torch.isneginf(lse[qs:qe]))
        else:
            masked_end = qs + max(0, qe - qs - (ke - ks))
            assert torch.all(torch.isnan(out[qs:masked_end]))
            assert torch.all(torch.isneginf(lse[qs:masked_end]))
            assert torch.all(torch.isfinite(out[masked_end:qe]))
            assert torch.all(torch.isfinite(lse[masked_end:qe]))
    checks.append(dict(q_offsets=q_offsets, k_offsets=k_offsets, strided=strided,
                       tile_widths=expected_widths, short_ctas=len(expected_widths) * 32,
                       max_output_delta=float((out - control_out).abs().nan_to_num().max()) if nq else 0,
                       max_lse_delta=float((lse - control_lse).abs().nan_to_num().max()) if nq else 0))
print(json.dumps(dict(triton=triton.__version__, checks=checks), indent=2))
