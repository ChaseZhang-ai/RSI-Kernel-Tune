"""Small CPU diagnostics for the archived student candidate; no timing is measured."""

import argparse
from pathlib import Path
import importlib.util
import json
import numpy as np
import torch
import triton.language as tl
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

# Upstream Triton 3.5's CPU interpreter interprets BF16 dot operands as raw uint16.
# Decode the BF16 input bits for CPU NumPy matmul. Candidate bytes are untouched.
original_dot = InterpreterBuilder.create_dot

def decode_bf16(handle):
    if handle.dtype != tl.bfloat16:
        return handle
    data = (handle.data.astype(np.uint32) << 16).view(np.float32)
    return TensorHandle(data, tl.float32)

def cpu_bf16_dot(self, a, b, *args):
    return original_dot(self, decode_bf16(a), decode_bf16(b), *args)

InterpreterBuilder.create_dot = cpu_bf16_dot
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('candidate', type=Path)
parser.add_argument('problem_json', type=Path)
args = parser.parse_args()
spec = importlib.util.spec_from_file_location('student_candidate', args.candidate)
student = importlib.util.module_from_spec(spec)
spec.loader.exec_module(student)
reference = {}
exec(json.loads(args.problem_json.read_text())['definition']['reference'], reference)
torch.manual_seed(95123)
q = torch.randn(7, 16, 512, dtype=torch.bfloat16)
r = torch.randn(7, 16, 64, dtype=torch.bfloat16)
c = torch.randn(41, 1, 512, dtype=torch.bfloat16)
e = torch.randn(41, 1, 64, dtype=torch.bfloat16)
qo = torch.tensor([0, 0, 3, 7], dtype=torch.int32)
ko = torch.tensor([0, 0, 37, 41], dtype=torch.int32)
page = torch.randint(0, 41, (41,), dtype=torch.int32)
out, lse = torch.empty_like(q), torch.empty((7, 16))
for i, scale in enumerate((0.04, -0.02, 0.0, 0.04)):
    if i == 3:
        ko.copy_(torch.tensor([0, 0, 1, 41], dtype=torch.int32))
    args = (q, r, c, e, qo, ko, page, scale)
    student.run(*args, out, lse)
    expected = reference['run'](*args)
    for actual, want in zip((out, lse), expected):
        torch.testing.assert_close(actual, want, atol=0.01, rtol=0.01, equal_nan=True)
    print(f'CPU diagnostic case {i + 1}: passed both outputs', flush=True)
    page.copy_(torch.randint(0, 41, (41,), dtype=torch.int32))
    if i == 0:
        qo.copy_(torch.tensor([0, 1, 3, 7], dtype=torch.int32))
        ko.copy_(torch.tensor([0, 1, 3, 41], dtype=torch.int32))
