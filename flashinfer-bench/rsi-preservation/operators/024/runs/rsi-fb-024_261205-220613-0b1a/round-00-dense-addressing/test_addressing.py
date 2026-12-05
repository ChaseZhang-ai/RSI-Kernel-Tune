"""Run the archived row specializations through the Triton CPU interpreter."""

import os

os.environ["TRITON_INTERPRET"] = "1"

import torch

from submission import run


torch.manual_seed(200)

for batch in (1, 6, 34, 64, 79):
    x = torch.randn(batch, 2048, dtype=torch.bfloat16)
    weight = torch.randn(2048, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    run(x, weight, output)
    xf = x.float()
    expected = (xf * (xf.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
                * weight.float()).bfloat16()
    torch.testing.assert_close(output, expected, atol=0.01, rtol=0.01)

x = torch.randn(3, 4096, dtype=torch.bfloat16)[:, ::2]
weight = torch.randn(4096, dtype=torch.bfloat16)[::2]
storage = torch.full((3, 4096), -123, dtype=torch.bfloat16)
output = storage[:, ::2]
run(x, weight, output)
xf = x.float()
expected = (xf * (xf.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
            * weight.float()).bfloat16()
torch.testing.assert_close(output, expected, atol=0.01, rtol=0.01)
assert torch.all(storage[:, 1::2] == -123)
print("PASS: five dense batches, strided input/weight/output, padding untouched")
