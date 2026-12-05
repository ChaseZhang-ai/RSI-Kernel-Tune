import torch
import triton
import triton.language as tl

@triton.jit
def probe(A, B, C, CONVERT: tl.constexpr):
    i = tl.arange(0, 16)
    ix = i[:, None] * 16 + i[None, :]
    a = tl.load(A + ix)
    b = tl.load(B + ix)
    if CONVERT:
        a = a.to(tl.float32).to(tl.bfloat16)
    tl.store(C + ix, tl.dot(a, b))

a = torch.ones((16, 16), dtype=torch.bfloat16)
b = torch.ones_like(a)
c = torch.empty(a.shape, dtype=torch.float32)
for convert in [False, True]:
    probe[(1,)](a, b, c, convert)
    print(convert, c.min().item(), c.max().item(), "expected", (a.float() @ b.float())[0, 0].item())
