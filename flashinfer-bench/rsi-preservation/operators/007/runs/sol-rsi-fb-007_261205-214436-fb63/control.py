"""Independent PyTorch destination-passing control for RSI 007 diagnostics."""

import torch


def run(A, B, C):
    torch.mm(A, B.T, out=C)
