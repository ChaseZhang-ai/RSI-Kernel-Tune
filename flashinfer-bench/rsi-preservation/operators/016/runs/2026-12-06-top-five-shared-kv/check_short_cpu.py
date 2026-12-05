"""Supplemental CPU interpreter comparison for the single-sequence HMMA route."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import triton.language as tl
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle


# Stock Triton 3.5 stores BF16 as uint16 in the interpreter. Its generic dot
# passes those bits to NumPy as integer values. Decode them for this CPU check.
original_dot = InterpreterBuilder.create_dot


def bfloat_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
    if a.dtype != tl.bfloat16 or b.dtype != tl.bfloat16:
        return original_dot(self, a, b, d, input_precision, max_num_imprecise_acc)
    af = (a.data.astype(np.uint32) << 16).view(np.float32)
    bf = (b.data.astype(np.uint32) << 16).view(np.float32)
    return TensorHandle(np.matmul(af, bf, dtype=d.data.dtype) + d.data, d.dtype.scalar)


InterpreterBuilder.create_dot = bfloat_dot

source, card = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location('candidate', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
problem = json.loads(card.read_text())
definition = {}
exec(problem['definition']['reference'], definition)
reference = definition['run']
torch.manual_seed(123)
checks = []
for nq, nk, strided in [(23, 9, True), (21, 17, False), (35, 57, True), (34, 34, False)]:
    stride = 2 if strided else 1
    q = torch.randn(nq, 32, 128 * stride, dtype=torch.bfloat16)[..., ::stride]
    k = torch.randn(nk, 4, 128 * stride, dtype=torch.bfloat16)[..., ::stride]
    v = torch.randn(4, nk, 128, dtype=torch.bfloat16).transpose(0, 1)
    qo, ko = (torch.tensor([0, n], dtype=torch.int32) for n in (nq, nk))
    out = torch.empty(nq, 128, 32, dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.empty(32, nq, dtype=torch.float32).transpose(0, 1)
    module.run(q, k, v, qo, ko, 0.0883883461356163, out, lse)
    expected, expected_lse = reference(q, k, v, qo, ko, 0.0883883461356163)
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.01, equal_nan=True)
    torch.testing.assert_close(lse, expected_lse, rtol=0.01, atol=0.01)
    checks.append(dict(nq=nq, nk=nk, strided_q_and_k=strided, status='passed'))
print(json.dumps({'mode': 'Triton CPU interpreter with explicit BF16 dot decoding', 'checks':checks}, indent=2))
