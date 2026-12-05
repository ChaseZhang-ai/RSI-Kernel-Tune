"""Verify the lane-local QK BF16 register handoff into PV."""

import torch
import triton
import triton.language as tl


@triton.jit
def _warp_mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    return tl.inline_asm_elementwise(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        [a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True, pack=1,
    )


@triton.jit
def _bf16_pair(lo, hi):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [lo, hi],
        dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def _handoff(A, B, V, O):
    lane = tl.arange(0, 32)
    group = lane // 4
    pair = lane % 4 * 2
    # A is the QK identity. B contains sixteen independent key vectors.
    aq = A.to(tl.pointer_type(tl.uint32)) + group * 8 + pair // 2
    bk = B.to(tl.pointer_type(tl.uint32)) + group * 8 + pair // 2
    a0, a1 = tl.load(aq), tl.load(aq + 8 * 8)
    a2, a3 = tl.load(aq + 4), tl.load(aq + 8 * 8 + 4)
    zero = tl.full((32,), 0.0, tl.float32)
    x0, x1, x2, x3 = _warp_mma(a0, a1, a2, a3, tl.load(bk), tl.load(bk + 4),
                                zero, zero, zero, zero)
    y0, y1, y2, y3 = _warp_mma(a0, a1, a2, a3,
                                tl.load(bk + 8 * 8), tl.load(bk + 8 * 8 + 4),
                                zero, zero, zero, zero)
    # V picks one key per output channel, alternating lower and upper halves.
    v = V.to(tl.pointer_type(tl.uint32)) + group * 8 + pair // 2
    o0, o1, o2, o3 = _warp_mma(
        _bf16_pair(x0, x1), _bf16_pair(x2, x3),
        _bf16_pair(y0, y1), _bf16_pair(y2, y3),
        tl.load(v), tl.load(v + 4), zero, zero, zero, zero,
    )
    tl.store(O + group * 8 + pair, o0)
    tl.store(O + group * 8 + pair + 1, o1)
    tl.store(O + (group + 8) * 8 + pair, o2)
    tl.store(O + (group + 8) * 8 + pair + 1, o3)


def main():
    data = torch.arange(256, dtype=torch.float32).reshape(16, 16)
    selected_keys = torch.tensor([0, 9, 2, 11, 4, 13, 6, 15])
    a = torch.eye(16, dtype=torch.bfloat16, device="cuda")
    b = data.T.contiguous().to(device="cuda", dtype=torch.bfloat16)
    v = torch.eye(16, dtype=torch.bfloat16)[selected_keys].to("cuda")
    out = torch.empty((16, 8), dtype=torch.float32, device="cuda")
    _handoff[(1,)](a, b, v, out, num_warps=1, num_stages=1)
    diff = (out.cpu() - data[:, selected_keys]).abs().max().item()
    print(f"PROBE {'PASS' if diff == 0 else 'FAIL'} max_diff={diff}")


if __name__ == "__main__":
    main()
